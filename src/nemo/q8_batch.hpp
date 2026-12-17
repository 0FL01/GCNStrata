// Included inside nemo after q8_plane.hpp. Same Q8 planes, no activation packing.
namespace batch_detail {
using plane_detail::Inputs;
using plane_detail::Octet;
using Quad = float __attribute__((ext_vector_type(4)));

// Four wave64s share a 512-column X panel. In the 8x8 tile each wave
// reuses two weight octets across eight tokens, and each X octet feeds
// eight rows. Separate float4 planes keep adjacent LDS accesses contiguous.
// NEMO_MM: eight waves, one X token per wave, 16 or 32 output rows.
// Keep the small tile available to trade reuse for VGPR occupancy.
const int mm_rows = [] {
    const char* mode = std::getenv("NEMO_MM");
    if (!planes || !mode) return 0;
    const std::string tile(mode);
    if (tile == "16") return 2;
    return tile == "1" || tile == "32" ? 4 : 0;
}();

// Bulk prefill: 16 tokens x 16 rows, 32 KiB LDS, 32 accumulators/lane.
const bool use_reg = [] {
    const char* mode = std::getenv("NEMO_REG");
    return planes && mode && std::string(mode) == "1";
}();

const bool use_dpp = [] {
    const char* mode = std::getenv("NEMO_Q8_DPP");
    return mode && std::string(mode) == "1";
}();

template<bool Dpp, int Rows, int Tokens, bool Full, int Waves = 4>
__global__ void __launch_bounds__(64 * Waves) project(const Octet* __restrict__ q,
        const __half* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int cols, int out, int n) {
    __shared__ Quad panel[Tokens][2][64];
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int row = (blockIdx.x * Waves + wave) * Rows;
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
        if constexpr (Waves == 8) {
            static_assert(Full && (Tokens == 8 || Tokens == 16));
            // Duplicate the last valid token only for discarded outputs.
            // Two contiguous 1 KiB reads instead of stride-32 float4s.
            // Each pair of loader lanes supplies one compute lane. Swap
            // banks 0..15 with 16..31 for hi to separate paired writes.
            Quad left[Tokens/8], right[Tokens/8];
#pragma unroll
            for (int j = 0; j < Tokens/8; ++j) {
                int t = first + wave + 8*j;
                const Quad* src = reinterpret_cast<const Quad*>(x + (t < n ? t : n-1)*cols + base);
                left[j] = src[lane];
                right[j] = src[lane+64];
            }
            const int half_id = lane & 1;
            const int slot = (lane >> 1) ^ (half_id << 2);
            if (base) __syncthreads();
#pragma unroll
            for (int j = 0; j < Tokens/8; ++j) {
                panel[wave+8*j][half_id][slot] = left[j];
                panel[wave+8*j][half_id][slot+32] = right[j];
            }
        } else {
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
        }
        // Decode both signed octets once while the panel is being published.
        Inputs decoded[Rows];
        if constexpr (Tokens == 16) {
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                decoded[r] = __builtin_convertvector(weights[r], Inputs);
        }
        __syncthreads();
        if (!Full && (k >= cols || row >= out)) continue;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            Inputs v;
            v.lo = panel[t][0][lane];
            v.hi = panel[t][1][Waves == 8 ? (lane ^ 4) : lane];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (!Full && row+r >= out) continue;
                float dot = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    dot = fmaf(Tokens == 16 ? decoded[r][j] : float(weights[r][j]), v[j], dot);
                acc[t][r] = fmaf(scales[r], dot, acc[t][r]);
            }
        }
    }
    if constexpr (Tokens == 16) {
        // Keep the entire wave active through all reductions; mask stores once.
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                acc[t][r] = plane_detail::reduce_first(acc[t][r]);
        }
        if (!lane) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (first+t >= n) continue;
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    y[(first+t)*out + row+r] = acc[t][r];
            }
        }
        return;
    }
    // Preserve q8_plane's lane ownership, FMA order and reduction tree.
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if ((!Full || Waves == 8) && first+t >= n) continue;
            if (!Full && row+r >= out) continue;
            float sum = acc[t][r];
            if constexpr (Dpp) {
                // Fold across DPP rows first. Only lanes 0..15 feed lane zero
                // through the remaining 8,4,2,1 stages of the same tree.
                sum += __shfl_down(sum, 32, 64);
                sum += __shfl_down(sum, 16, 64);
                sum = dot_detail::reduce_first(sum);
            } else {
                for (int delta = 32; delta; delta >>= 1)
                    sum += __shfl_down(sum, delta, 64);
            }
            if (!lane) y[(first+t)*out + row+r] = sum;
        }
    }
}

template<bool Dpp>
void launch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    const int cols = in/8;
    auto* q = static_cast<const Octet*>(w);
    auto* d = reinterpret_cast<const __half*>(q + size_t(out)*cols);
    auto* a = reinterpret_cast<const Inputs*>(x);
    if (use_reg && n >= 16 && out >= 128 && cols%64 == 0 && out%16 == 0) {
        project<true,2,16,true,8><<<dim3(out/16,(n+15)/16),512,0,s>>>(q,d,a,y,cols,out,n);
    } else if (mm_rows && n >= 5 && out >= 128 && cols%64 == 0 && out%32 == 0) {
        if (mm_rows == 4)
            project<Dpp,4,8,true,8><<<dim3(out/32,(n+7)/8),512,0,s>>>(q,d,a,y,cols,out,n);
        else
            project<Dpp,2,8,true,8><<<dim3(out/16,(n+7)/8),512,0,s>>>(q,d,a,y,cols,out,n);
    } else if (out >= 128 && cols%64 == 0 && out%8 == 0 && n%8 == 0) {
        project<Dpp,2,8,true><<<dim3(out/8,n/8),256,0,s>>>(q,d,a,y,cols,out,n);
    } else {
        project<Dpp,1,4,false><<<dim3((out+3)/4,(n+3)/4),256,0,s>>>(q,d,a,y,cols,out,n);
    }
}
} // namespace batch_detail

void q8_batch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    if (use_dot) return q8_dot(w,x,y,in,out,n,s,dot_tmp);
    if (n == 1) return q8_plane(w,x,y,in,out,s);
    if (batch_detail::use_dpp) batch_detail::launch<true>(w,x,y,in,out,n,s);
    else batch_detail::launch<false>(w,x,y,in,out,n,s);
}
