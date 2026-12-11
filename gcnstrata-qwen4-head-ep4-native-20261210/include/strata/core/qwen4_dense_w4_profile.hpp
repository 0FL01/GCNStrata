#pragma once
#include "strata/core/weights.hpp"
#include "strata/kernels/qwen4_native_dense.hpp"
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace strata::core::qwen4_dense_w4 {
inline constexpr const char* kMathIdentity="qwen4-dense-w4a8-decode-w4f16-prefill-v1";
inline constexpr const char* kLayoutIdentity="qwen4-dense-sym-w4-per32-f32scale-s16sum-v1";
struct Config {bool requested=false;const char* error=nullptr;};
inline Config parse(const char* value) noexcept {
    if(!value || !*value || !std::strcmp(value,"0"))return {};
    if(!std::strcmp(value,"1"))return {true,nullptr};
    return {true,"STRATA_Q4_DENSE_W4 accepts only 0 or 1"};
}
inline const Config& config() noexcept {
    static const Config c=parse(std::getenv("STRATA_Q4_DENSE_W4"));return c;
}
inline bool requested() noexcept {return config().requested;}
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
inline bool weight_valid(const WeightRef& w,const Shape& s) noexcept {
    const auto l=kernels::qwen4_dense_w4_layout(s.k,s.m);
    return s.selected && l.bytes && w.ne0==s.k && w.ne1==s.m && w.native_type==8 &&
        w.native_data && w.native_q8_1 && w.dense_w4 && w.dense_w4!=w.native_data &&
        !(reinterpret_cast<uintptr_t>(w.dense_w4)&15u) && w.dense_w4_bytes==l.bytes;
}
} // namespace strata::core::qwen4_dense_w4
