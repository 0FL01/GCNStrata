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
template<bool Dpp, int Rows, int Tokens, bool Full, bool Striped=false>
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
                weights[r] = q[plane_detail::slot<32,Striped>(i)];
                scales[r] = __half2float(d[plane_detail::slot<8,Striped>(i/4)]);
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

// One wave, two independent groups of four output rows. Each lane keeps
// *both* original lane accumulators through the last stripe. No LDS, no
// block barriers, no partial sums materialized between K iterations.
template<bool Dpp>
__global__ void __launch_bounds__(64) half_project(
        const plane_detail::Pair* __restrict__ pairs, const __half2* __restrict__ scales,
        const Inputs* __restrict__ x, float* __restrict__ y, int cols, int out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5) * 4;
    const int first = blockIdx.y * 4;
    float acc[2][4][4] = {};
#pragma unroll 1
    for (int base = 0; base < cols; base += 64) {
        plane_detail::Pair w[4];
        float2 scale[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = ((row+r)*cols + base)/2 + lane;
            w[r] = pairs[i];
            scale[r] = __half22float2(scales[i/4]);
        }
#pragma unroll
        for (int side = 0; side < 2; ++side) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                Inputs a = x[(first+t)*cols + base + lane + 32*side];
                float dot[4] = {};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        dot[r] = fmaf(float(w[r][8*side+j]), a[j], dot[r]);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float d = side ? scale[r].y : scale[r].x;
                    acc[side][t][r] = fmaf(d, dot[r], acc[side][t][r]);
                }
            }
        }
    }
    // The local add is exactly delta=32, not a fold inside the K loop.
    // Width 32 keeps each of the remaining five steps within its own row.
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = acc[0][t][r] + acc[1][t][r];
            if constexpr (Dpp) {
                v = plane_detail::reduce_half(v);
            } else {
#pragma unroll
                for (int delta = 16; delta; delta >>= 1)
                    v += __shfl_down(v, delta, 32);
            }
            acc[0][t][r] = v;
        }
    }
    if (!lane) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int r = 0; r < 4; ++r) y[(first+t)*out + row+r] = acc[0][t][r];
        }
    }
}

template<bool Dpp>
void launch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    const int cols = in/8;
    auto* q = static_cast<const Octet*>(w);
    auto* d = reinterpret_cast<const __half*>(q + size_t(out)*cols);
    auto* a = reinterpret_cast<const Inputs*>(x);
    if (striped_matrix(in,out)) {
        if (n >= 16 && n%4 == 0 && out >= 128 && out%8 == 0) {
            half_project<Dpp><<<dim3(out/8,n/4),64,0,s>>>(
                reinterpret_cast<const plane_detail::Pair*>(q),
                reinterpret_cast<const __half2*>(d),a,y,cols,out);
        } else if (out >= 128 && out%8 == 0 && n%8 == 0) {
            project<Dpp,2,8,true,true><<<dim3(out/8,n/8),256,0,s>>>(q,d,a,y,cols,out,n);
        } else {
            project<Dpp,1,4,false,true><<<dim3((out+3)/4,(n+3)/4),256,0,s>>>(q,d,a,y,cols,out,n);
        }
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
