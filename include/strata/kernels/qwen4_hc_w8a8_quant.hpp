#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_HC_W8_HD __host__ __device__
#else
#define STRATA_HC_W8_HD
#endif

namespace strata::kernels::hc_w8a8 {
inline constexpr int Group=32, N=2048, Hc=4, D=N*Hc, Lr=256;
// Separate aligned code/scale planes, never native Q8_1 or the old HC Q8_0.
STRATA_HC_W8_HD constexpr std::size_t bytes(std::size_t elements) {
    return elements+elements/Group*sizeof(float);
}
inline constexpr std::size_t ScratchRow=bytes(D)+bytes(Lr);
STRATA_HC_W8_HD inline bool finite(float x) {
    union { float f; uint32_t u; } b{x};
    return (b.u&0x7f800000u)!=0x7f800000u;
}
STRATA_HC_W8_HD inline float invalid_scale() {
    union { uint32_t u; float f; } b{0x7fc00000u}; return b.f;
}
// Explicit ties-to-even, independent of conversion instruction rounding mode.
// Finite inputs are normalized by their group maximum to [-127,127]. Invalid
// activations leave a NaN scale (so the operator cannot silently turn them zero).
STRATA_HC_W8_HD inline int8_t code(float x,float scale) {
    if(scale==0.0f || !finite(scale) || !finite(x))return 0;
    const float v=x/scale, a=v<0.0f?-v:v;
    if(!finite(a))return 0;
    if(a>=127.0f)return static_cast<int8_t>(v<0.0f?-127:127);
    const int lo=static_cast<int>(a);
    const float frac=a-float(lo);
    const int rounded=lo+int(frac>0.5f || (frac==0.5f && (lo&1)));
    // A finite max/127 division can round just above127, never to128. This
    // bound is defensive; host packing also checks its reconstructed extent.
    const int bounded=rounded>127?127:rounded;
    return static_cast<int8_t>(v<0.0f?-bounded:bounded);
}
STRATA_HC_W8_HD inline float scale(float amax) {
    if(!finite(amax))return invalid_scale();
    const float d=amax/127.0f;
    // An FP32 subnormal activation below the representable scale floor must
    // retain a representable nonzero scale; this is declared arithmetic.
    if(amax!=0.0f && d==0.0f) {
        union { uint32_t u; float f; } b{1u}; return b.f;
    }
    return d;
}
} // namespace strata::kernels::hc_w8a8
#undef STRATA_HC_W8_HD
