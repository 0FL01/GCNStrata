#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels::detail {

// One column vector of native_moe's K=10 weighted reduction. The first product is rounded;
// the remaining experts use one FMA each in order. Add the shared row separately.
__device__ __forceinline__ float4 moe_k10_vec4(const float4* parts, const float* weights,
                                             const float4* shared, int64_t n4, int64_t col) {
    const float w0 = __ldg(weights);
    const float4 p0 = parts[col];
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < 10; ++expert) {
        const float w = __ldg(weights + expert);
        const float4 p = parts[int64_t(expert) * n4 + col];
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared[col];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    return sum;
}

}  // namespace strata::kernels::detail
