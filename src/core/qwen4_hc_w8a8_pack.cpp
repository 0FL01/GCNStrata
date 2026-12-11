#include "strata/core/qwen4_hc_w8a8_policy.hpp"
#include <algorithm>
#include <cfenv>
#include <limits>

namespace strata::core::qwen4_hc_w8a8 {
bool pack(const uint16_t* source,std::size_t words,int64_t k,int64_t m,
          std::vector<uint8_t>& output,PackReport& report,std::string& error) {
    using namespace strata::kernels::hc_w8a8;
    if(!source || k<=0 || m<=0 || k%Group || uint64_t(k)>SIZE_MAX/uint64_t(m) ||
       words!=uint64_t(k)*uint64_t(m) || words>SIZE_MAX/9*8 ||
       std::fegetround()!=FE_TONEAREST) {error="HC W8A8: invalid shape/extent or non-RNE host mode";return false;}
    const uintptr_t src=reinterpret_cast<uintptr_t>(source), dst=reinterpret_cast<uintptr_t>(output.data());
    if(words>SIZE_MAX/sizeof(uint16_t) || words*sizeof(uint16_t)>UINTPTR_MAX-src ||
       output.size()>UINTPTR_MAX-dst || (!output.empty() && src<dst+output.size() && dst<src+words*sizeof(uint16_t))) {
        error="HC W8A8: source overlaps output or address extent overflow";return false;
    }
    for(std::size_t i=0;i<words;++i)if((source[i]&0x7f80u)==0x7f80u) {
        error="HC W8A8: nonfinite original BF16 weight";return false;
    }
    std::vector<uint8_t> packed(bytes(words));PackReport r;r.elements=words;r.groups=words/Group;
    for(std::size_t g=0;g<r.groups;++g) {
        float x[Group],amax=0;
        for(int j=0;j<Group;++j) {x[j]=strata::kernels::f32_from_bf16(source[g*Group+j]);amax=std::max(amax,std::abs(x[j]));}
        const float d=scale(amax);
        if(!finite(d) || (amax!=0.0f && d<=0.0f)) {error="HC W8A8: unrepresentable finite scale";return false;}
        r.zero_groups+=amax==0.0f;
        std::memcpy(packed.data()+words+g*sizeof(float),&d,sizeof(d));
        for(int j=0;j<Group;++j) {
            const int8_t q=code(x[j],d);
            std::memcpy(packed.data()+g*Group+j,&q,1);
            const float reconstructed=float(q)*d;
            if(!finite(reconstructed)) {error="HC W8A8: quantized reconstruction overflow";return false;}
            const double e=double(reconstructed)-double(x[j]);
            r.changed+=reconstructed!=x[j];r.squared_error+=e*e;
            r.max_abs_error=std::max(r.max_abs_error,float(std::abs(e)));
        }
    }
    output.swap(packed);report=r;error.clear();return true;
}
} // namespace strata::core::qwen4_hc_w8a8
