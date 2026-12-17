// Included inside nemo after q8_plane.hpp. Same Q8 planes, no activation packing.
namespace batch_detail {
using plane_detail::Inputs;
using plane_detail::Octet;
using Quad = float __attribute__((ext_vector_type(4)));

const bool use_dpp = [] {
    const char* mode = std::getenv("NEMO_Q8_DPP");
    return mode && std::string(mode) == "1";
}();

// Four wave64s share a 512-column X panel. In the 8x8 tile each wave
// reuses two weight octets across eight tokens, and each X octet feeds
// eight rows. Separate float4 planes keep adjacent LDS accesses contiguous.
template<bool Dpp, int Rows, int Tokens, bool Full>
__global__ void __launch_bounds__(256) project(const Octet* __restrict__ q,
        const __half* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int cols, int out, int n) {
    __shared__ Quad panel[Tokens][2][64];
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int row = (blockIdx.x * 4 + wave) * Rows;
    const int first = blockIdx.y * Tokens;
    float acc[Tokens][Rows] = {};

    for (int base = 0; base < cols; base += 64) {
        const int k = base + lane;
        Octet weights[Rows];
        float scales[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (Full || (k < cols && row+r < out)) {
                int i = (row+r)*cols + k;
                weights[r] = q[i];
                scales[r] = __half2float(d[i/4]);
            }
        }
        // Issue X loads before waiting for readers of the old panel.
        Inputs a[Tokens/4];
#pragma unroll
        for (int j = 0; j < Tokens/4; ++j) {
            int t = first + wave + 4*j;
            a[j] = (Full || (t < n && k < cols)) ? x[t*cols+k] : Inputs{};
        }
        if (base) __syncthreads();
#pragma unroll
        for (int j = 0; j < Tokens/4; ++j) {
            panel[wave+4*j][0][lane] = a[j].lo;
            panel[wave+4*j][1][lane] = a[j].hi;
        }
        __syncthreads();
        if (!Full && (k >= cols || row >= out)) continue;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            Inputs v;
            v.lo = panel[t][0][lane];
            v.hi = panel[t][1][lane];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (!Full && row+r >= out) continue;
                float dot = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    dot = fmaf(float(weights[r][j]), v[j], dot);
                acc[t][r] = fmaf(scales[r], dot, acc[t][r]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (!Full && first+t >= n) continue;
            if (!Full && row+r >= out) continue;
            float sum = acc[t][r];
            if constexpr (Dpp) {
                sum = plane_detail::reduce_first(sum);
            } else {
                for (int delta = 32; delta; delta >>= 1)
                    sum += __shfl_down(sum, delta, 64);
            }
            if (!lane) y[(first+t)*out + row+r] = sum;
        }
    }
}

const bool exact40 = [] {
    const char* p = std::getenv("NEMO_EXACT40");
    return p && p[0] == '1' && !p[1];
}();

// 32 rows x 8 tokens per block. Each wave owns four rows and brings
// one token; only X crosses waves. A single 16 KiB panel keeps the
// original 64 independent partial sums per output until K is exhausted.
__global__ void __launch_bounds__(512) project40(const Octet* __restrict__ q,
        const __half* __restrict__ d, const Quad* __restrict__ x,
        float* __restrict__ y, int cols, int out) {
    __shared__ Quad panel[8][2][64];
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int row = blockIdx.x * 32 + wave * 4, first = blockIdx.y * 8;
    float acc[8][4] = {};
#pragma unroll 1
    for (int base = 0; base < cols; base += 64) {
        // Two contiguous VMEM runs. Neighbouring lanes supply lo/hi
        // of one octet; offset hi by four quads (16 banks) on write.
        const Quad* src = x + 2*((first+wave)*cols + base);
        Quad lo = src[lane], hi = src[lane+64];
        Octet w[4];
        __half scale[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = (row+r)*cols + base + lane;
            w[r] = q[i];
            scale[r] = d[i/4];
        }
        if (base) __syncthreads();
        const int half_id = lane & 1, slot = (lane >> 1) ^ (half_id << 2);
        panel[wave][half_id][slot] = lo;
        panel[wave][half_id][slot+32] = hi;
        Inputs decoded[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
            decoded[r] = __builtin_convertvector(w[r], Inputs);
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            // Limit LDS read-ahead to four tokens, not a wave barrier.
            if (t == 4) __builtin_amdgcn_sched_barrier(0);
            Inputs v;
            v.lo = panel[t][0][lane];
            v.hi = panel[t][1][lane ^ 4];
            float dot[4] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    dot[r] = fmaf(decoded[r][j], v[j], dot[r]);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[t][r] = fmaf(__half2float(scale[r]), dot[r], acc[t][r]);
        }
    }
    // Only the low half survives each level: XOR and down select the
    // same right operand there.
    // Bound control allows DPP folding without using any wrapped sum.
    // Interleave four trees, then store a quad.
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        Quad z;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = acc[t][r];
            v += __shfl_xor(v,32,64);
            v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 31));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x128,15,15,true));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x104,15,15,true));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x4e,15,15,true));
            v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0xb1,15,15,true));
            z[r] = v;
        }
        if (!lane) *reinterpret_cast<Quad*>(y + (first+t)*out + row) = z;
    }
}

template<bool Dpp>
void launch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    const int cols = in/8;
    auto* q = static_cast<const Octet*>(w);
    auto* d = reinterpret_cast<const __half*>(q + size_t(out)*cols);
    auto* a = reinterpret_cast<const Inputs*>(x);
    if (exact40 && n >= 64 && n%8 == 0 && in >= 1024 && in%512 == 0 &&
            out >= 1024 && out%32 == 0 && (in == 3072 || out == 3072) &&
            reinterpret_cast<uintptr_t>(y)%alignof(Quad) == 0) {
        project40<<<dim3(out/32,n/8),512,0,s>>>(q,d,reinterpret_cast<const Quad*>(x),y,cols,out);
    } else if (out >= 128 && cols%64 == 0 && out%8 == 0 && n%8 == 0) {
        project<Dpp,2,8,true><<<dim3(out/8,n/8),256,0,s>>>(q,d,a,y,cols,out,n);
    } else {
        project<Dpp,1,4,false><<<dim3((out+3)/4,(n+3)/4),256,0,s>>>(q,d,a,y,cols,out,n);
    }
}
} // namespace batch_detail

void q8_batch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    if (n == 1) return q8_plane(w,x,y,in,out,s);
    if (batch_detail::use_dpp) batch_detail::launch<true>(w,x,y,in,out,n,s);
    else batch_detail::launch<false>(w,x,y,in,out,n,s);
}
