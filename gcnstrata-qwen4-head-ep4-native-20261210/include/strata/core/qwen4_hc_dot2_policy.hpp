#pragma once
#include "strata/core/weights.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::core::qwen4_hc_dot2 {
inline constexpr const char* kMathIdentity = "qwen4-hc-w16a16-dot2-f32-v1";
inline constexpr const char* kMixedMathIdentity = "qwen4-hc-bf16-prefill-dot2-decode-v1";
struct Config { bool requested=false; const char* error=nullptr; bool narrow_only=false; };
inline Config parse(const char* v) {
    if (!v || !std::strcmp(v,"0")) return {};
    if (!std::strcmp(v,"1")) return {true,nullptr};
    if (!std::strcmp(v,"2")) return {true,nullptr,true};
    return {false,"STRATA_Q4_HC_DOT2 must be exactly 0 (off), 1 (all DOT2), or 2 (BF16 prefill / DOT2 decode)"};
}
// Immutable per process; all session/cache consumers see one arithmetic kind.
inline const Config& config() {
    static const Config value=parse(std::getenv("STRATA_Q4_HC_DOT2")); return value;
}
inline bool requested() { return config().requested; }
inline bool narrow_only() { return config().narrow_only; }
inline const char* math_identity(const Config& c) { return c.narrow_only?kMixedMathIdentity:kMathIdentity; }
inline const char* math_identity() { return math_identity(config()); }
inline bool decode_weight_valid(const WeightRef& w,const Config& cfg=config()) {
    if(!cfg.requested || cfg.error || !w.resident || !w.data || w.code_bits || w.q8_scale || w.hc_q8) return false;
    if(cfg.narrow_only) {
        const auto primary=reinterpret_cast<uintptr_t>(w.data),copy=reinterpret_cast<uintptr_t>(w.hc_dot2);
        return w.kind==WeightKind::Bf16InF32 && w.hc_dot2 && !(copy&15u) &&
            w.ne0>0 && w.ne1>0 && w.hc_dot2_bytes==w.bytes &&
            w.bytes==uint64_t(w.ne0)*w.ne1*2 && w.bytes<=UINTPTR_MAX-primary &&
            w.bytes<=UINTPTR_MAX-copy && copy>=primary+w.bytes;
    }
    return w.kind==WeightKind::Qwen4HcF16 && !w.hc_dot2 && !w.hc_dot2_bytes;
}
inline const uint16_t* decode_weight(const WeightRef& w,const Config& cfg=config()) {
    return cfg.narrow_only?w.hc_dot2:static_cast<const uint16_t*>(w.data);
}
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
