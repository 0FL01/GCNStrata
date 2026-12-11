#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace hc_dot2_reference {
// CPU-only independent conversion. A product of two finite binary32 values
// has at most48 significant bits, so binary64 represents it exactly. Do not
// introduce a binary32 rounding before the final binary16 rounding.
inline uint16_t half_from_double_rne(double value) {
    uint64_t bits;std::memcpy(&bits,&value,sizeof bits);
    const uint16_t sign=uint16_t((bits>>48)&0x8000);
    const unsigned raw=unsigned((bits>>52)&0x7ff);
    uint64_t fraction=bits&0xfffffffffffffull;
    const int exponent=int(raw)-1023+15;
    if(raw==0x7ff)return uint16_t(sign|0x7c00|(fraction?0x0200:0));
    if(exponent>=31)return uint16_t(sign|0x7c00);
    if(exponent < -10)return sign;
    const unsigned shift=exponent<=0?unsigned(43-exponent):42;
    if(exponent<=0)fraction|=uint64_t(1)<<52;
    uint64_t result=fraction>>shift;
    const uint64_t remainder=fraction&((uint64_t(1)<<shift)-1);
    const uint64_t midpoint=uint64_t(1)<<(shift-1);
    if(remainder>midpoint||(remainder==midpoint&&(result&1)))++result;
    if(exponent>0)result+=uint64_t(exponent)<<10;
    return uint16_t(sign|result);
}
inline uint16_t normalized_half(float residual,float norm,float rms) {
    const float first=residual*norm;
    // Measured gfx906 ISA: v_mul_f32 then v_fma_mixlo_f16(first,rms,+0).
    // The +0 also canonicalizes an exact negative-zero product under RNE.
    return half_from_double_rne(std::fma(double(first),double(rms),0.0));
}
} // namespace hc_dot2_reference
