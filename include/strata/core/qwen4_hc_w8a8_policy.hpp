#pragma once
#include "strata/core/weights.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/qwen4_hc_w8a8_quant.hpp"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::core::qwen4_hc_w8a8 {
// v2 delegates the following Q8_1 image to its original native quantizer.
// Do not accept snapshots from the archived standalone epilogue arithmetic.
inline constexpr const char* kMathIdentity="qwen4-hc-w8a8-dot4-g32-f32-v2";
inline constexpr const char* kLayoutIdentity="qwen4-hc-i8-planar-f32scale-g32-v1";
struct Config { bool requested=false; const char* error=nullptr; };
inline Config parse(const char* value) {
    if(!value || !std::strcmp(value,"0"))return {};
    if(!std::strcmp(value,"1"))return {true,nullptr};
    return {false,"STRATA_Q4_HC_W8A8 expects 0 or 1"};
}
inline const Config& config() {static const Config c=parse(std::getenv("STRATA_Q4_HC_W8A8"));return c;}
inline bool requested() {return config().requested;}
// 1=down, 2=up, 3=injection; main40 only, not the output HC or drafter.
inline int matrix(const std::string& name) {
    if(name.compare(0,4,"blk."))return 0;
    const size_t dot=name.find('.',4);
    if(dot==std::string::npos || dot==4 || dot>6 || (dot>5 && name[4]=='0'))return 0;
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
inline bool shape(int role,int64_t k,int64_t m) {
    using namespace strata::kernels::hc_w8a8;
    return (role==1&&k==D&&m==Lr)||(role==2&&k==Lr&&m==D)||(role==3&&k==D&&m==Hc);
}
enum class Consumer {Prefill,VerifierRecord,Scalar};
// Bounded launch/graph-record evidence; not a claim that a graph completed.
inline void note(Consumer path,int layer,int half) noexcept {
    if(!requested()||layer<0||layer>=40||half<0||half>=2)return;
    static std::atomic<uint64_t> seen[3][2]{};
    const uint64_t bit=uint64_t(1)<<layer;
    if(!(seen[int(path)][half].fetch_or(bit,std::memory_order_relaxed)&bit))
        std::fprintf(stderr,"QWEN4_HC_W8A8_ACTIVE path=%s layer=%d half=%d\n",
            path==Consumer::Prefill?"prefill":path==Consumer::VerifierRecord?"verifier-record":"scalar",layer,half);
}
inline bool weight_valid(const WeightRef& w) {
    using namespace strata::kernels::hc_w8a8;
    if(w.kind!=WeightKind::Qwen4HcW8A8 || !w.resident || !w.data ||
       w.code_bits || w.q8_scale || w.hc_q8 || w.native_data || w.dense_w4 ||
       w.ne0<=0 || w.ne1<=0 || w.ne0%Group || uint64_t(w.ne0)>uint64_t(INT64_MAX)/uint64_t(w.ne1))return false;
    const auto n=uint64_t(w.ne0)*uint64_t(w.ne1);
    return !(reinterpret_cast<uintptr_t>(w.data)&15u) &&
        n<=SIZE_MAX/9*8 && w.bytes==bytes(n) && w.elements==int64_t(n) &&
        w.codes_bytes==n && w.scales_bytes==n/Group*sizeof(float) && !w.offset_bytes;
}
struct PackReport {uint64_t elements=0,groups=0,zero_groups=0,changed=0; double squared_error=0; float max_abs_error=0;};
// Validate the full source, prepare an owned temporary, then swap. Failure
// leaves the source, output and report unchanged.
bool pack(const uint16_t* bf16,std::size_t source_words,int64_t k,int64_t m,
          std::vector<uint8_t>& output,PackReport& report,std::string& error);
} // namespace strata::core::qwen4_hc_w8a8
