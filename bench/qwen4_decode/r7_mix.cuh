// Probe only. AMD clang folds the weight-only widening into v_fma_mix_f32
// (op_sel_hi:[1,0,0]); activation and accumulator remain FP32. Keep each
// pair as a vector to select both halves directly from one packed VGPR.
__device__ __forceinline__ float mix2(unsigned w, float x, float y, float s) {
    using pair = _Float16 __attribute__((ext_vector_type(2)));
    pair h = __builtin_bit_cast(pair, w);
    s = fmaf(float(h[0]), x, s);
    s = fmaf(float(h[1]), y, s);
    return s;
}
__device__ __forceinline__ float mix8u(uint4 w, float4 x, float4 y) {
    float s = mix2(w.x, x.x, x.y, 0.0f);
    s = mix2(w.y, x.z, x.w, s);
    s = mix2(w.z, y.x, y.y, s);
    return mix2(w.w, y.z, y.w, s);
}
__device__ __forceinline__ float mix8(uint4 w, const float *x) {
    auto v = reinterpret_cast<const float4 *>(x);
    return mix8u(w, v[0], v[1]);
}
#include <mix7_generated.cuh>
