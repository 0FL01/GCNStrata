// Benchmark-only, Qwen4 Lite T2. Each lane consumes two *successive*
// native 16-block steps, never two adjacent chunks of the same block.
#include "strata/kernels/dp4a.hpp"
#include <cuda_fp16.h>

namespace {
struct Activation { half2 ds; int qs[8]; };
static_assert(sizeof(Activation) == 36);

template<int K, int R, bool LDS, int Unroll>
__global__ __launch_bounds__(256) void gdn_split_wave(const int4* __restrict__ codes,
        const half2* __restrict__ scales, const Activation* __restrict__ input, float* __restrict__ y) {
    constexpr int NB = K / 32;
    constexpr bool front = K == 2048;
    constexpr int M = front ? 12288 : 2048;
    const int lane = threadIdx.x & 63;
    const int wave = blockIdx.x * 4 + threadIdx.x / 64;
    const Activation* x = input;
    if constexpr (LDS) {
        __shared__ int4 cache[2 * NB * sizeof(Activation) / 16];
        for (int i = threadIdx.x; i < int(sizeof(cache) / 16); i += 256)
            cache[i] = reinterpret_cast<const int4*>(input)[i];
        __syncthreads();
        x = reinterpret_cast<const Activation*>(cache);
    }
    float acc[R][2] = {};
    int rows[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        rows[r] = R == 3 ? (r == 2 ? 8192 + wave : 2 * wave + r) : wave * R + r;
#pragma unroll Unroll
    for (int p = 0; p < NB / 32; ++p) {
        int4 w[R];
        half2 d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int pair = rows[r] * (NB / 32) + p;
            w[r] = codes[pair * 64 + lane];
            d[r] = scales[pair * 16 + lane / 4];
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const auto& a = x[t * NB + 32 * p + 16 * h + lane / 4];
                const int q = 2 * (lane & 3);
                const int u = a.qs[q], v = a.qs[q + 1];
                const float dx = __low2float(a.ds);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int dot = STRATA_DP4A(h ? w[r].w : w[r].y, v,
                                    STRATA_DP4A(h ? w[r].z : w[r].x, u, 0));
                    const float dw = h ? __high2float(d[r]) : __low2float(d[r]);
                    acc[r][t] += dw * dx * float(dot);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int d = 32; d; d >>= 1) v += __shfl_xor(v, d, 64);
            if (!lane) {
                const int row = rows[r];
                if (front && row >= 8192) y[8192 + row + 4096 * t] = v;
                else y[row + (front ? 8192 : M) * t] = v;
            }
        }
    }
}
} // namespace

void gdn_split_t2(bool front, int mode, const void* weights, const void* xq, float* y, cudaStream_t s) {
    const auto* w = static_cast<const int4*>(weights);
    const auto* d = reinterpret_cast<const half2*>(w + (front ? 12288 * 2048 : 2048 * 4096) / 16);
    const auto* x = static_cast<const Activation*>(xq);
    if (front) {
        if (mode == 3) gdn_split_wave<2048, 3, false, 1><<<1024, 256, 0, s>>>(w, d, x, y);
        else if (mode == 2) gdn_split_wave<2048, 1, false, 2><<<3072, 256, 0, s>>>(w, d, x, y);
        else gdn_split_wave<2048, 3, false, 2><<<1024, 256, 0, s>>>(w, d, x, y);
    } else {
        if (mode == 3) gdn_split_wave<4096, 1, false, 1><<<512, 256, 0, s>>>(w, d, x, y);
        else if (mode == 2) gdn_split_wave<4096, 1, true, 1><<<512, 256, 0, s>>>(w, d, x, y);
        else gdn_split_wave<4096, 1, false, 4><<<512, 256, 0, s>>>(w, d, x, y);
    }
}
