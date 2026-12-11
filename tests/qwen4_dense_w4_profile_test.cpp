#include "strata/core/qwen4_dense_w4_profile.hpp"
#include "strata/core/qwen4_affine_gu_profile.hpp"
#include <cstdio>
#include <stdexcept>
#include <string>
namespace D=strata::core::qwen4_dense_w4;
void need(bool v){if(!v)throw std::runtime_error("dense W4 profile contract");}
int main(){
    const char* off[]={nullptr,"","0"};
    for(const char* v:off)need(!D::parse(v).requested && !D::parse(v).error);
    need(D::parse("1").requested && !D::parse("1").error);
    for(const char* v:{"01","1 ","true","-1","g16","dot8"})need(D::parse(v).requested && D::parse(v).error);
    uint64_t payload=0;size_t banks=0;size_t owners[4]={};uint64_t owner_bytes[4]={};
    for(int layer=0;layer<40;++layer)for(const char* suffix:D::kSuffixes){
        const std::string name="blk."+std::to_string(layer)+"."+suffix;const auto shape=D::shape(name);
        need(shape.selected && shape.layer==layer);if(!shape.k){need(shape.m==0);continue;}
        const auto layout=strata::kernels::qwen4_dense_w4_layout(shape.k,shape.m);need(layout.bytes>0);
        ++banks;++owners[layer/10];payload+=layout.bytes;owner_bytes[layer/10]+=layout.bytes;
        strata::core::WeightRef w;w.ne0=shape.k;w.ne1=shape.m;w.native_type=8;
        w.native_data=reinterpret_cast<void*>(0x1000);w.native_q8_1=reinterpret_cast<void*>(0x2000);
        w.dense_w4=reinterpret_cast<void*>(0x3000);w.dense_w4_bytes=layout.bytes;need(D::weight_valid(w,shape));
        auto bad=w;bad.dense_w4=nullptr;need(!D::weight_valid(bad,shape));
        bad=w;bad.dense_w4=w.native_data;need(!D::weight_valid(bad,shape));
        bad=w;bad.dense_w4=reinterpret_cast<void*>(0x3001);need(!D::weight_valid(bad,shape));
        bad=w;--bad.dense_w4_bytes;need(!D::weight_valid(bad,shape));
        bad=w;bad.native_type=12;need(!D::weight_valid(bad,shape));
        bad=w;bad.native_q8_1=nullptr;need(!D::weight_valid(bad,shape));
        bad=w;++bad.ne0;need(!D::weight_valid(bad,shape));
    }
    need(banks==130 && payload==879493120 && owners[0]==32 && owners[1]==33 && owners[2]==32 && owners[3]==33);
    need(owner_bytes[0]==222035968 && owner_bytes[1]==217710592 && owner_bytes[0]==owner_bytes[2] && owner_bytes[1]==owner_bytes[3]);
    for(const char* name:{"blk.40.attn_qkv.weight","blk.-1.attn_qkv.weight","blk.00.attn_qkv.weight",
          "blk.3x.attn_q.weight","output.weight","blk.1.ffn_gate_shexp.weight","blk.1.hc_attn_down.weight"})need(!D::shape(name).selected);
    need(D::shape("blk.3.attn_gate.weight").selected && !D::shape("blk.3.attn_gate.weight").k);
    const auto selective=D::parse("qsa-output");
    const auto full=D::parse("1");
    const auto disabled=D::parse("0");
    need(selective.requested && selective.qsa_output_only && !selective.error);
    need(D::parse("QSA-output").error && D::parse("qsa-output ").error);
    need(std::string(D::math_identity(selective))=="qwen4-phase-dense-qsa-output-w4a8-w4f16-v1");
    need(std::string(D::math_identity(selective))!=D::math_identity(full));
    for(int flags=0;flags<32;++flags){
        const bool phase=flags&1, modality=flags&2, composition=flags&4, hc=flags&8, router=flags&16;
        need(D::qsa_output_admitted(selective,phase,modality,composition,hc,router)==(flags==1));
    }
    need(!D::qsa_output_admitted(full,true,false,false,false,false));
    need(!D::verifier_w4(disabled,false) && !D::verifier_w4(disabled,true));
    need(D::verifier_w4(full,false) && D::verifier_w4(full,true));
    need(!D::verifier_w4(selective,false) && D::verifier_w4(selective,true));
    uint64_t selective_bytes=0;
    size_t per_owner[4]={};
    for(int layer=0;layer<40;++layer)for(const auto* suffix:D::kSuffixes){
        const auto name="blk."+std::to_string(layer)+"."+suffix;
        const auto selected=D::shape(name,selective);
        need(!D::shape(name,disabled).selected);
        if(std::string_view(suffix)!="attn_output.weight"){need(!selected.selected);continue;}
        need(selected.selected && selected.layer==layer);
        if(layer%4!=3){need(!selected.k && !selected.m);continue;} // malformed family cannot silently fall back
        need(selected.k==4096 && selected.m==2048);
        const auto layout=strata::kernels::qwen4_dense_w4_layout(selected.k,selected.m);
        need(layout.bytes==D::kQsaOutputBankBytes);
        selective_bytes+=layout.bytes;++per_owner[layer/10];
    }
    need(selective_bytes==57671680 && selective_bytes==D::kQsaOutputBytes);
    for(int owner=0;owner<4;++owner){
        need(per_owner[owner]==size_t(2+owner%2));
        need(per_owner[owner]==D::qsa_output_count(owner*10,owner*10+10));
    }
    const auto gdn=D::parse("gdn-qkv");
    need(gdn.requested && gdn.gdn_qkv_only && !gdn.qsa_output_only && !gdn.error);
    need(D::parse("GDN-qkv").error && D::parse("gdn-qkv ").error && D::parse("gdn-qkv+qsa-output").error);
    need(std::string(D::math_identity(gdn))=="qwen4-phase-dense-gdn-qkv-w4a8-w4f16-v1");
    need(std::string(D::math_identity(gdn))!=D::math_identity(selective) &&
         std::string(D::math_identity(gdn))!=D::math_identity(full));
    need(!D::verifier_w4(gdn,false) && !D::verifier_w4(gdn,true)); // original gate, output and QSA scratch/dispatch
    for(int flags=0;flags<32;++flags)
        need(D::selective_admitted(gdn,flags&1,flags&2,flags&4,flags&8,flags&16)==(flags==1));
    for(const char* expert:{"g16-g32pp","g16-g32pp-coeff16","g16-g32pp-front32","g16-g32pp-front32-coeff16","g16","1"}){
        const auto phase=strata::core::qwen4_affine_gu::parse(nullptr,expert);
        need(D::selective_admitted(gdn,strata::core::qwen4_affine_gu::ordinary_phase(phase),false,false,false,false)==
             (std::string_view(expert)=="g16-g32pp"));
    }
    uint64_t qkv_bytes=0;size_t qkv_owners[4]={};
    for(int layer=0;layer<40;++layer)for(const auto* suffix:D::kSuffixes){
        const auto s=D::shape("blk."+std::to_string(layer)+"."+suffix,gdn);
        if(std::string_view(suffix)!="attn_qkv.weight"){need(!s.selected);continue;}
        need(s.selected && s.layer==layer);
        if(layer%4==3){need(!s.k && !s.m);continue;}
        need(s.k==2048 && s.m==8192);
        const auto bytes=strata::kernels::qwen4_dense_w4_layout(s.k,s.m).bytes;
        need(bytes==D::kGdnQkvBankBytes);qkv_bytes+=bytes;++qkv_owners[layer/10];
    }
    need(qkv_bytes==346030080 && qkv_bytes==D::kGdnQkvBytes);
    for(int owner=0;owner<4;++owner)
        need(qkv_owners[owner]==size_t(8-owner%2) && qkv_owners[owner]==D::selective_count(gdn,owner*10,owner*10+10));
    for(int first=0;first<=40;++first)for(int last=first;last<=40;++last){
        uint64_t actual=0;for(int layer=first;layer<last;++layer)actual+=layer%4!=3;
        need(D::gdn_qkv_count(first,last)==actual);
    }
    need(!D::gdn_qkv_count(-1,4) && !D::gdn_qkv_count(5,4) && !D::gdn_qkv_count(0,41));
    need(strata::kernels::qwen4_dense_activation_bytes(2048,8,8)==18432);
    std::printf("{\"status\":\"PASS_CPU_DENSE_W4_PROFILE\",\"banks\":%zu,\"payload_bytes\":%llu,\"owners\":4,\"qsa_output_banks\":10,\"qsa_output_payload_bytes\":%llu,\"gdn_qkv_banks\":30,\"gdn_qkv_payload_bytes\":%llu,\"gpu_execution\":false}\n",banks,(unsigned long long)payload,(unsigned long long)selective_bytes,(unsigned long long)qkv_bytes);
}
