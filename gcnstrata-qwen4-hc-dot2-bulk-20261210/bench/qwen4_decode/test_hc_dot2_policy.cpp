#include "strata/core/qwen4_hc_dot2_policy.hpp"
#include "strata/core/conversation_file.hpp"
#include <bit>
#include <cstdio>
#include <stdexcept>
namespace HC2=strata::core::qwen4_hc_dot2;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
int main()try {
    need(!HC2::parse(nullptr).requested&&!HC2::parse("0").error,"default OFF");
    need(HC2::parse("1").requested&&!HC2::parse("1").error,"exact ON");
    for(const char* x:{"","true","01"," 1","1 ","2","-1"})need(HC2::parse(x).error,"strict policy");
    size_t accepted=0,changed_count=0,underflow=0;
    for(unsigned b=0;b<65536;++b) {
        uint16_t converted=0;bool changed=false;
        const float original=strata::kernels::f32_from_bf16(uint16_t(b));
        const _Float16 oracle=static_cast<_Float16>(original);
        const bool ok=HC2::convert(uint16_t(b),converted,changed);
        need(ok==(std::isfinite(original)&&std::isfinite(float(oracle))),"finite/overflow admission differs");
        if(!ok)continue;
        need(converted==std::bit_cast<uint16_t>(oracle),"BF16 to FP16 differs independent compiler conversion");
        need(changed==(original!=float(oracle)),"rounded word counter");
        ++accepted;changed_count+=changed;underflow+=((b&0x7fff)!=0&&(converted&0x7fff)==0);
    }
    size_t matrices=0;
    for(int layer=0;layer<40;++layer)for(const char* half:{"attn","ffn"})for(int kind=1;kind<=3;++kind){
        const char* role=kind==1?"down":kind==2?"up":"inject";
        const std::string name="blk."+std::to_string(layer)+".hc_"+half+"_"+role+".weight";
        need(HC2::matrix(name)==kind,"main40 exact tensor name");++matrices;
    }
    for(const char* name:{"output_hc_down.weight","blk.40.hc_attn_down.weight","blk.00.hc_attn_down.weight","blk.-1.hc_attn_down.weight","blk.0.hc_attn_norm.weight","blk.0.hc_attn_down.weight.extra","blk.0.hc_ffn_up.weight/","blk.x.hc_ffn_up.weight"})need(HC2::matrix(name)==0,"unrelated tensor admitted");
    need(HC2::shape(1,8192,256)&&HC2::shape(2,256,8192)&&HC2::shape(3,8192,4),"HC shape contract");
    for(int kind=0;kind<5;++kind)for(int k:{0,4,256,8192})for(int n:{0,4,256,8192})
        need(HC2::shape(kind,k,n)==((kind==1&&k==8192&&n==256)||(kind==2&&k==256&&n==8192)||(kind==3&&k==8192&&n==4)),"shape rejects unrelated extent");
    strata::core::SessionConfig old;old.engine_version="0.1.45";old.backend="hip";old.kv="int8";old.max_context=350000;
    old.switches={{"STRATA_FAST_GDN",0}};
    const auto legacy=strata::core::session_config_fingerprint(old);
    auto off=old;const bool requested=HC2::parse("0").requested;
    if(requested)off.switches.emplace_back(HC2::kMathIdentity,1);
    need(strata::core::session_config_fingerprint(off)==legacy,"OFF session identity changed");
    auto on=old;on.switches.emplace_back(HC2::kMathIdentity,1);
    need(strata::core::session_config_fingerprint(on)!=legacy,"SAVE/config math identity not separated");
    auto other=on;other.switches.back().first="qwen4-hc-w16a16-dot2-f32-v2";
    need(strata::core::session_config_fingerprint(on)!=strata::core::session_config_fingerprint(other),"arithmetic version not separated");
    std::printf("{\"status\":\"PASS_HC_DOT2_CPU_POLICY\",\"source_encodings\":65536,\"accepted\":%zu,\"rounded\":%zu,\"underflow_to_zero\":%zu,\"main40_matrices\":%zu,\"OFF_identity_unchanged\":true,\"ON_version_identity_distinct\":true,\"actual_SAVE_restore_GPU_claim\":false}\n",accepted,changed_count,underflow,matrices);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"test_hc_dot2_policy: %s\n",e.what());return 1;}
