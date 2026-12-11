#pragma once
#include "strata/core/weights.hpp"
#include "strata/kernels/qwen4_native_dense.hpp"
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace strata::core::qwen4_dense_w4 {
inline constexpr const char* kMathIdentity="qwen4-dense-w4a8-decode-w4f16-prefill-v1";
inline constexpr const char* kLayoutIdentity="qwen4-dense-sym-w4-per32-f32scale-s16sum-v1";
inline constexpr const char* kQsaOutputIdentity="qwen4-phase-dense-qsa-output-w4a8-w4f16-v1";
inline constexpr const char* kQsaOutputControl="qsa-output";
inline constexpr const char* kGdnQkvIdentity="qwen4-phase-dense-gdn-qkv-w4a8-w4f16-v1";
inline constexpr const char* kGdnQkvControl="gdn-qkv";
struct Config {bool requested=false;const char* error=nullptr;bool qsa_output_only=false;bool gdn_qkv_only=false;};
inline Config parse(const char* value) noexcept {
    if(!value || !*value || !std::strcmp(value,"0"))return {};
    if(!std::strcmp(value,"1"))return {true,nullptr};
    if(!std::strcmp(value,kQsaOutputControl))return {true,nullptr,true};
    if(!std::strcmp(value,kGdnQkvControl))return {true,nullptr,false,true};
    return {true,"STRATA_Q4_DENSE_W4 accepts only 0, 1, qsa-output or gdn-qkv"};
}
inline const Config& config() noexcept {
    static const Config c=parse(std::getenv("STRATA_Q4_DENSE_W4"));return c;
}
inline bool requested() noexcept {return config().requested;}
inline bool selective(const Config& c) noexcept {return c.qsa_output_only || c.gdn_qkv_only;}
inline const char* math_identity(const Config& c) noexcept {
    return c.qsa_output_only?kQsaOutputIdentity:c.gdn_qkv_only?kGdnQkvIdentity:kMathIdentity;
}
inline bool selective_admitted(const Config& c,bool phase,bool modality,bool composition,bool hc,bool router) noexcept {
    return c.requested && !c.error && (c.qsa_output_only!=c.gdn_qkv_only) &&
        phase && !modality && !composition && !hc && !router;
}
inline bool qsa_output_admitted(const Config& c,bool phase,bool modality,bool composition,bool hc,bool router) noexcept {
    return c.qsa_output_only && selective_admitted(c,phase,modality,composition,hc,router);
}
struct Shape {bool selected=false;int layer=-1,k=0,m=0;};
inline constexpr const char* kSuffixes[]={"attn_qkv.weight","attn_gate.weight","ssm_out.weight",
    "attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight"};
inline Shape shape(std::string_view name) noexcept {
    if(!name.starts_with("blk."))return {};
    const size_t dot=name.find('.',4);if(dot==std::string_view::npos || dot==4)return {};
    const auto number=name.substr(4,dot-4);if(number.size()>1 && number.front()=='0')return {};
    int layer=-1;const auto parsed=std::from_chars(number.data(),number.data()+number.size(),layer);
    if(parsed.ec!=std::errc{} || parsed.ptr!=number.data()+number.size() || layer<0 || layer>=40)return {};
    const auto suffix=name.substr(dot+1);bool selected=false;
    for(const auto* s:kSuffixes)selected|=suffix==s;
    if(!selected)return {};
    const bool qsa=layer%4==3;Shape result{true,layer,0,0};
    if((!qsa&&suffix=="attn_qkv.weight") || (qsa&&suffix=="attn_q.weight"))return {true,layer,2048,8192};
    if(!qsa&&suffix=="attn_gate.weight")return {true,layer,2048,4096};
    if(qsa&&(suffix=="attn_k.weight" || suffix=="attn_v.weight"))return {true,layer,2048,512};
    if((!qsa&&suffix=="ssm_out.weight") || (qsa&&suffix=="attn_output.weight"))return {true,layer,4096,2048};
    return result; // A selected suffix on the wrong family is a hard shape error.
}
inline Shape shape(std::string_view name,const Config& c) noexcept {
    if(!c.requested)return {};
    if(c.qsa_output_only && !name.ends_with(".attn_output.weight"))return {};
    if(c.gdn_qkv_only && !name.ends_with(".attn_qkv.weight"))return {};
    return shape(name);
}
inline Shape selected_shape(std::string_view name) noexcept {return shape(name,config());}
// Only the full legacy profile selects a whole mixer. Selective GDN QKV has
// its own A8 scratch and call site, so the original gate keeps its Q8_1 input.
inline bool verifier_w4(const Config& c,bool qsa_output) noexcept {
    return c.requested && !c.error && !c.gdn_qkv_only && (!c.qsa_output_only || qsa_output);
}
inline constexpr uint64_t kQsaOutputBankBytes=5767168;
inline constexpr uint64_t kQsaOutputBanks=10;
inline constexpr uint64_t kQsaOutputBytes=kQsaOutputBanks*kQsaOutputBankBytes;
inline constexpr uint64_t qsa_output_count(int64_t first,int64_t last) noexcept {
    return first>=0 && last>=first && last<=40 ? uint64_t(last/4-first/4) : 0;
}
inline constexpr uint64_t kGdnQkvBankBytes=11534336;
inline constexpr uint64_t kGdnQkvBanks=30;
inline constexpr uint64_t kGdnQkvBytes=kGdnQkvBanks*kGdnQkvBankBytes;
inline constexpr uint64_t gdn_qkv_count(int64_t first,int64_t last) noexcept {
    return first>=0 && last>=first && last<=40 ? uint64_t(last-first)-qsa_output_count(first,last) : 0;
}
inline uint64_t selective_count(const Config& c,int64_t first,int64_t last) noexcept {
    return c.qsa_output_only?qsa_output_count(first,last):c.gdn_qkv_only?gdn_qkv_count(first,last):0;
}
inline uint64_t selective_bank_bytes(const Config& c) noexcept {
    return c.qsa_output_only?kQsaOutputBankBytes:c.gdn_qkv_only?kGdnQkvBankBytes:0;
}

// Host-side launch/recording evidence. A graph marker is not a GPU execution
// counter: qualification still needs completed native requests and state.
enum class Consumer {Prefill,VerifierRecord,Scalar};
inline void note_selected(const Config& c,Consumer path,int layer) noexcept {
    if(!selective(c) || layer<0 || layer>=40 || (c.qsa_output_only!=(layer%4==3)))return;
    static std::atomic<uint64_t> seen[2][3]{};
    const uint64_t bit=uint64_t(1)<<layer;
    if(!(seen[c.gdn_qkv_only?1:0][static_cast<int>(path)].fetch_or(bit,std::memory_order_relaxed)&bit))
        std::fprintf(stderr,"%s path=%s layer=%d\n",c.gdn_qkv_only?"DENSE_W4_GDN_QKV":"DENSE_W4_QSA_OUTPUT",
            path==Consumer::Prefill?"prefill":path==Consumer::VerifierRecord?"verifier-record":"scalar",layer);
}
inline bool weight_valid(const WeightRef& w,const Shape& s) noexcept {
    const auto l=kernels::qwen4_dense_w4_layout(s.k,s.m);
    return s.selected && l.bytes && w.ne0==s.k && w.ne1==s.m && w.native_type==8 &&
        w.native_data && w.native_q8_1 && w.dense_w4 && w.dense_w4!=w.native_data &&
        !(reinterpret_cast<uintptr_t>(w.dense_w4)&15u) && w.dense_w4_bytes==l.bytes;
}
} // namespace strata::core::qwen4_dense_w4
