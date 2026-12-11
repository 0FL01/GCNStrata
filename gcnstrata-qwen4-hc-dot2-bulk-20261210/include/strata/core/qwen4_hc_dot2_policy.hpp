#pragma once
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::core::qwen4_hc_dot2 {
inline constexpr const char* kMathIdentity = "qwen4-hc-w16a16-dot2-f32-v1";
struct Config { bool requested=false; const char* error=nullptr; };
inline Config parse(const char* v) {
    if (!v || !std::strcmp(v,"0")) return {};
    if (!std::strcmp(v,"1")) return {true,nullptr};
    return {false,"STRATA_Q4_HC_DOT2 must be exactly 0 or 1"};
}
// Immutable per process; all session/cache consumers see one arithmetic kind.
inline const Config& config() {
    static const Config value=parse(std::getenv("STRATA_Q4_HC_DOT2")); return value;
}
inline bool requested() { return config().requested; }
// 1=down, 2=up, 3=injection; main40 only, not output HC or MTP weights.
inline int matrix(const std::string& name) {
    if (name.compare(0,4,"blk.")) return 0;
    const size_t dot=name.find('.',4);
    if (dot==std::string::npos || dot==4 || dot>6 || (dot>5 && name[4]=='0')) return 0;
    int layer=0;
    for(size_t i=4;i<dot;++i) {
        if(name[i]<'0'||name[i]>'9')return 0;
        layer=10*layer+name[i]-'0';
    }
    if(layer>=40)return 0;
    const std::string suffix=name.substr(dot+1);
    for(const char* half:{"hc_attn_","hc_ffn_"}) {
        if(suffix==std::string(half)+"down.weight")return 1;
        if(suffix==std::string(half)+"up.weight")return 2;
        if(suffix==std::string(half)+"inject.weight")return 3;
    }
    return 0;
}
inline bool shape(int kind,int64_t k,int64_t n) {
    return (kind==1&&k==8192&&n==256)||(kind==2&&k==256&&n==8192)||(kind==3&&k==8192&&n==4);
}
// No saturation/NaN waiver. Underflow is recorded as a numerical difference.
inline bool convert(uint16_t bf16,uint16_t& fp16,bool& changed) {
    const float original=strata::kernels::f32_from_bf16(bf16);
    fp16=strata::kernels::f16_from_f32(original);
    const float converted=strata::kernels::f32_from_f16(fp16);
    changed=original!=converted;
    return std::isfinite(original)&&std::isfinite(converted);
}
} // namespace strata::core::qwen4_hc_dot2
