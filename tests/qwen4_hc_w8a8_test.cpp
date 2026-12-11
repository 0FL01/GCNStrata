#include "strata/core/qwen4_hc_w8a8_policy.hpp"
#include <algorithm>
#include <cfenv>
#include <limits>
#include <stdexcept>

namespace H=strata::core::qwen4_hc_w8a8;
namespace Q=strata::kernels::hc_w8a8;
using strata::core::WeightRef;
using strata::core::WeightKind;
void need(bool q,const char* why) {if(!q)throw std::runtime_error(why);}
template<class T>T load(const uint8_t* p) {T x;std::memcpy(&x,p,sizeof x);return x;}

int main() {
    need(!H::parse(nullptr).requested && !H::parse("0").error && H::parse("1").requested,"profile parse");
    for(const char* x:{"","2","phase","true","1 "})need(H::parse(x).error,"reject ambiguous profile");
    int census=0;
    for(int l=0;l<40;++l)for(const char* half:{"attn","ffn"})for(const char* role:{"down","up","inject"}) {
        const auto n="blk."+std::to_string(l)+".hc_"+half+"_"+role+".weight";
        need(H::matrix(n)>0,"main40 census");++census;
    }
    for(const char* n:{"blk.40.hc_attn_down.weight","blk.01.hc_attn_up.weight","blk.-1.hc_attn_down.weight",
                       "blk.1.hc_attn_norm.weight","output_hc_down.weight","mtp.0.hc_attn_down.weight"})
        need(!H::matrix(n),"exclude non-target matrices");
    need(census==240 && H::shape(1,8192,256) && H::shape(2,256,8192) && H::shape(3,8192,4),"typed shapes");
    need(!H::shape(1,256,8192) && !H::shape(3,8192,256),"reject transposed or wrong roles");
    need(Q::code(0.5f,1)==0 && Q::code(1.5f,1)==2 && Q::code(2.5f,1)==2 &&
         Q::code(-1.5f,1)==-2 && Q::code(-2.5f,1)==-2,"ties to even");
    need(Q::code(1e20f,1)==127 && Q::code(-1e20f,1)==-127,"bounded integer conversion");
    need(Q::scale(std::numeric_limits<float>::denorm_min())>0 && !Q::finite(Q::invalid_scale()),"scale floor and invalid propagation");

    // Every finite BF16 bit pattern, including both signs, subnormals and maxima.
    // The error bound is independent of the quantizer's integer decision code.
    std::vector<uint16_t> source;
    for(unsigned b=0;b<65536;++b)if((b&0x7f80u)!=0x7f80u)source.push_back(uint16_t(b));
    const auto original=source;
    std::vector<uint8_t> packed{4,5,6};H::PackReport report;std::string error;
    need(H::pack(source.data(),source.size(),32,source.size()/32,packed,report,error),"finite pack");
    need(source==original && error.empty() && report.elements==source.size() &&
         packed.size()==Q::bytes(source.size()),"source and extent contract");
    for(size_t i=0;i<source.size();++i) {
        const float d=load<float>(packed.data()+source.size()+(i/32)*4);
        const int q=load<int8_t>(packed.data()+i);
        const double x=strata::kernels::f32_from_bf16(source[i]);
        need(Q::finite(d) && d>=0 && q>=-127 && q<=127,"finite representable code and scale");
        const double e=std::abs(double(float(q)*d)-x);
        need(e<=double(d)*0.5001+std::abs(x)*1e-7+2*std::numeric_limits<float>::denorm_min(),"maxabs reconstruction bound");
    }
    std::vector<uint8_t> repeated;H::PackReport report2;
    need(H::pack(source.data(),source.size(),32,source.size()/32,repeated,report2,error) &&
         repeated==packed && report2.squared_error==report.squared_error,"deterministic pack");
    const auto saved=packed;const auto saved_error=report.squared_error;
    source.back()=0x7f80;
    need(!H::pack(source.data(),source.size(),32,source.size()/32,packed,report,error) &&
         packed==saved && report.squared_error==saved_error,"nonfinite failure is transactional");
    source=original;
    need(!H::pack(source.data(),source.size()-1,32,source.size()/32,packed,report,error),"refuse extent mismatch");
    need(!H::pack(source.data(),source.size(),31,source.size()/32,packed,report,error),"refuse unaligned K");
    const int rounding=std::fegetround();need(std::fesetround(FE_DOWNWARD)==0,"set test rounding");
    const bool refused=!H::pack(source.data(),source.size(),32,source.size()/32,packed,report,error);
    need(std::fesetround(rounding)==0 && refused && packed==saved,"refuse non-RNE host packing");
    std::vector<uint8_t> alias(128,0);H::PackReport aliased;
    need(!H::pack(reinterpret_cast<const uint16_t*>(alias.data()),64,32,2,alias,aliased,error) &&
         alias==std::vector<uint8_t>(128,0),"refuse overlapping source/output");

    WeightRef w;w.kind=WeightKind::Qwen4HcW8A8;w.data=reinterpret_cast<const void*>(0x10000);
    w.ne0=8192;w.ne1=256;w.elements=w.ne0*w.ne1;w.codes_bytes=w.elements;
    w.scales_bytes=w.elements/32*4;w.bytes=Q::bytes(w.elements);
    need(H::weight_valid(w),"typed resident weight");
    auto bad=w;bad.kind=WeightKind::Bf16InF32;need(!H::weight_valid(bad),"reject original bytes");
    bad=w;bad.bytes-=4;need(!H::weight_valid(bad),"reject truncated bank");
    bad=w;bad.resident=false;need(!H::weight_valid(bad),"reject absent owner");
    bad=w;bad.ne1=INT64_MAX;need(!H::weight_valid(bad),"reject shape overflow");
    bad=w;bad.native_data=w.data;need(!H::weight_valid(bad),"reject alternate typed consumer");
    std::printf("{\"status\":\"PASS_CPU_HC_W8A8\",\"matrices\":%d,\"finite_bf16_words\":%zu,\"gpu_execution\":false}\n",census,source.size());
}
