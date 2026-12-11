#include "strata/core/qwen4_dense_w4_profile.hpp"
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
    std::printf("{\"status\":\"PASS_CPU_DENSE_W4_PROFILE\",\"banks\":%zu,\"payload_bytes\":%llu,\"owners\":4,\"gpu_execution\":false}\n",banks,(unsigned long long)payload);
}
