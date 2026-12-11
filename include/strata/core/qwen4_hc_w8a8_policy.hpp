#pragma once
#include "strata/core/qwen4_hc_dot2_policy.hpp"
#include "strata/kernels/qwen4_hc_w8a8_quant.hpp"
#include <vector>
#include <atomic>
#include <cstdio>

namespace strata::core::qwen4_hc_w8a8 {
inline constexpr const char* kMathIdentity="qwen4-hc-w8a8-dot4-g32-f32-v1";
inline constexpr const char* kPhaseMathIdentity="qwen4-phase-g16-g32pp-hc-w8a8-dot4-f32-v1";
inline constexpr const char* kLayoutIdentity="qwen4-hc-i8-planar-f32scale-g32-v1";
struct Config { bool requested=false; bool phase=false; const char* error=nullptr; };
inline Config parse(const char* value) {
    if(!value || !std::strcmp(value,"0"))return {};
    if(!std::strcmp(value,"1"))return {true,false,nullptr};
    if(!std::strcmp(value,"phase"))return {true,true,nullptr};
    return {false,false,"STRATA_Q4_HC_W8A8 expects 0, 1 (HC only), or phase (exact ordinary Phase + HC)"};
}
inline const Config& config() {static const Config c=parse(std::getenv("STRATA_Q4_HC_W8A8"));return c;}
inline bool requested() {return config().requested;}
inline const char* math_identity(const Config& c=config()) {return c.phase?kPhaseMathIdentity:kMathIdentity;}
// Reuse only the canonical main40 name/shape census, not DOT2 arithmetic.
using qwen4_hc_dot2::matrix;
using qwen4_hc_dot2::shape;
inline bool admitted(const Config& c,bool affine_on,bool ordinary_phase,bool image_original,
                     bool dense_on,bool router_on,bool body_composition,bool dot2_on) {
    return !c.error && (!c.requested || (!dense_on&&!router_on&&!body_composition&&!dot2_on &&
        (c.phase ? affine_on&&ordinary_phase&&!image_original : !affine_on)));
}
enum class Consumer {Prefill,VerifierRecord,Scalar};
// Same bounded host launch/graph-record evidence as selective dense. This is
// not an execution counter; completed requests and own state remain required.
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
       w.code_bits || w.q8_scale || w.hc_q8 || w.hc_dot2 || w.hc_dot2_bytes ||
       w.ne0<=0 || w.ne1<=0 || w.ne0%Group || uint64_t(w.ne0)>UINT64_MAX/uint64_t(w.ne1))return false;
    const auto n=uint64_t(w.ne0)*uint64_t(w.ne1);
    return !(reinterpret_cast<uintptr_t>(w.data)&15u) &&
        n<=UINT64_MAX/9*8 && w.bytes==bytes(n) && w.elements==int64_t(n) &&
        w.codes_bytes==n && w.scales_bytes==n/Group*sizeof(float) && !w.offset_bytes;
}
struct PackReport {uint64_t elements=0,groups=0,zero_groups=0,changed=0; double squared_error=0; float max_abs_error=0;};
// Complete transaction: validate all source words, produce an owned temporary,
// then swap output/report. Failure never alters source, output or report.
bool pack(const uint16_t* bf16,std::size_t source_words,int64_t k,int64_t m,
          std::vector<uint8_t>& output,PackReport& report,std::string& error);
} // namespace strata::core::qwen4_hc_w8a8
