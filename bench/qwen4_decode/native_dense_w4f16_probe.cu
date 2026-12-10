// Early actual-bulk gate for the SAME W4 bank used by narrow W4A8 decode.
// This component does not implement the intervening mixer or qualify quality.
#define HIPBLAS_V2
#include <hipblas/hipblas.h>
#include <cuda_runtime.h>
#include "strata/kernels/qwen4_native_dense.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace K=strata::kernels;
namespace {
[[noreturn]]void fail(const std::string& s){throw std::runtime_error(s);}
void need(bool b,const char* s){if(!b)fail(s);}
void ck(cudaError_t e,const char* s){if(e!=cudaSuccess)fail(std::string(s)+": "+cudaGetErrorString(e));}
void bc(hipblasStatus_t s){if(s!=HIPBLAS_STATUS_SUCCESS)fail("hipBLAS "+std::to_string(s));}
template<class T>T get(const uint8_t* p){T x;std::memcpy(&x,p,sizeof x);return x;}
float fp16(uint16_t h){
    const uint32_t sign=(uint32_t(h)&0x8000u)<<16;uint32_t e=(h>>10)&31,m=h&1023,b;
    if(!e){if(!m)b=sign;else{int shift=0;while(!(m&1024)){m<<=1;++shift;}b=sign|(uint32_t(113-shift)<<23)|((m&1023)<<13);}}
    else if(e==31)b=sign|0x7f800000u|(m<<13);else b=sign|((e+112)<<23)|(m<<13);
    return std::bit_cast<float>(b);
}
float half_round(float f){const _Float16 h=static_cast<_Float16>(f);return static_cast<float>(h);}
float add(float a,float b){volatile float r=a+b;return r;}
float mul(float a,float b){volatile float r=a*b;return r;}
float div(float a,float b){volatile float r=a/b;return r;}
template<class T>std::vector<T> load(const std::string& path,size_t n){
    std::ifstream f(path,std::ios::binary|std::ios::ate);need(bool(f)&&f.tellg()==std::streampos(n*sizeof(T)),"fixture extent");
    std::vector<T> v(n);f.seekg(0);need(bool(f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T))),"fixture read");return v;
}
uint64_t hash(const void* v,size_t bytes){const auto* p=static_cast<const uint8_t*>(v);uint64_t h=1469598103934665603ull;for(size_t i=0;i<bytes;++i){h^=p[i];h*=1099511628211ull;}return h;}
struct Buffer {
    uint8_t* allocation=nullptr;uint8_t* data=nullptr;size_t bytes;
    explicit Buffer(size_t n):bytes(n){ck(cudaMalloc(reinterpret_cast<void**>(&allocation),n+512),"allocate");data=allocation+256;ck(cudaMemset(allocation,0xa7,n+512),"guard fill");}
    ~Buffer(){if(allocation)(void)cudaFree(allocation);}
    Buffer(const Buffer&)=delete;
    template<class T>T* as()const{return reinterpret_cast<T*>(data);}
    void put(const void* p){ck(cudaMemcpy(data,p,bytes,cudaMemcpyHostToDevice),"upload");}
    std::vector<uint8_t> read()const{std::vector<uint8_t> r(bytes);ck(cudaMemcpy(r.data(),data,bytes,cudaMemcpyDeviceToHost),"download");return r;}
    void guards()const{std::array<uint8_t,512> g{};ck(cudaMemcpy(g.data(),allocation,256,cudaMemcpyDeviceToHost),"front guard");ck(cudaMemcpy(g.data()+256,data+bytes,256,cudaMemcpyDeviceToHost),"back guard");for(auto v:g)need(v==0xa7,"allocation guard changed");}
};
struct Stream{
    cudaStream_t s=nullptr;cudaEvent_t a=nullptr,b=nullptr;hipblasHandle_t blas=nullptr;
    Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");ck(cudaEventCreate(&a),"event A");ck(cudaEventCreate(&b),"event B");bc(hipblasCreate(&blas));bc(hipblasSetStream(blas,s));}
    ~Stream(){if(s)(void)cudaStreamSynchronize(s);if(blas)(void)hipblasDestroy(blas);if(a)(void)cudaEventDestroy(a);if(b)(void)cudaEventDestroy(b);if(s)(void)cudaStreamDestroy(s);}
    void sync(){ck(cudaGetLastError(),"launch status");ck(cudaStreamSynchronize(s),"stream completion");}
};
struct Graph{
    cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;cudaStream_t stream;int nodes;
    Graph(cudaStream_t s,int n,const std::function<void()>& f):stream(s),nodes(n){ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal),"capture begin");for(int i=0;i<n;++i)f();ck(cudaStreamEndCapture(s,&graph),"capture end");ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate");}
    ~Graph(){if(exec)(void)cudaGraphExecDestroy(exec);if(graph)(void)cudaGraphDestroy(graph);}
    void run(){ck(cudaGraphLaunch(exec,stream),"graph launch");}
    double time(Stream& s){ck(cudaEventRecord(s.a,stream),"time begin");run();ck(cudaEventRecord(s.b,stream),"time end");ck(cudaEventSynchronize(s.b),"time sync");float ms=0;ck(cudaEventElapsedTime(&ms,s.a,s.b),"elapsed");return 1000.*ms/nodes;}
};
double median(std::vector<double> x){std::sort(x.begin(),x.end());return (x[1]+x[2])*0.5;}

uint16_t half_bits(float value){const _Float16 h=static_cast<_Float16>(value);return std::bit_cast<uint16_t>(h);}
std::vector<uint16_t> expand_cpu(const std::vector<uint8_t>& packed,int k,int m){
    const auto layout=K::qwen4_dense_w4_layout(k,m);need(packed.size()==layout.bytes,"host expansion bank extent");
    std::vector<uint16_t> result(size_t(k)*m);
    for(size_t i=0;i<result.size();++i){
        const int u=(packed[i/2]>>(4*(i&1)))&15,code=u>=8?u-16:u;
        const float scale=get<float>(packed.data()+layout.scale_offset+(i/32)*4);
        result[i]=half_bits(mul(scale,float(code)));
        need(std::isfinite(fp16(result[i])),"weight cannot be represented as finite prompt FP16");
    }
    return result;
}
std::vector<uint8_t> bytes(const std::vector<uint16_t>& v){
    const auto* p=reinterpret_cast<const uint8_t*>(v.data());return {p,p+v.size()*2};
}
struct Matrix{
    std::string name;int k,m;std::vector<uint8_t> raw,packed;std::vector<uint16_t> expanded;Buffer w8,w4,oracle;
    Matrix(const std::string& dir,const std::string& name_,int k_,int m_):name(name_),k(k_),m(m_),
      raw(load<uint8_t>(dir+"/"+name+".q8_0",size_t(k/32)*m*34)),packed(K::qwen4_dense_w4_layout(k,m).bytes),
      w8(raw.size()),w4(packed.size()),oracle(size_t(k)*m*2){
        std::string error;need(K::qwen4_dense_pack_w4(raw.data(),raw.size(),k,m,packed.data(),packed.size(),error),error.c_str());
        expanded=expand_cpu(packed,k,m);w8.put(raw.data());w4.put(packed.data());oracle.put(expanded.data());
        std::printf("{\"kind\":\"matrix\",\"name\":\"%s\",\"K\":%d,\"M\":%d,\"original_bytes\":%zu,\"resident_W4_bytes\":%zu,\"expanded_f16_bytes\":%zu,\"original_fnv64\":\"%016llx\",\"W4_fnv64\":\"%016llx\"}\n",name.c_str(),k,m,raw.size(),packed.size(),expanded.size()*2,(unsigned long long)hash(raw.data(),raw.size()),(unsigned long long)hash(packed.data(),packed.size()));
    }
};
void gemm(Stream& s,const Matrix& w,const void* weight,const void* input,float* output,int T,int ldy){
    const float one=1,zero=0;
    bc(hipblasGemmEx(s.blas,HIPBLAS_OP_T,HIPBLAS_OP_N,w.m,T,w.k,&one,weight,HIP_R_16F,w.k,
                    input,HIP_R_16F,w.k,&zero,output,HIP_R_32F,ldy,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));
}
void output_checks(const Matrix& w,const std::vector<uint8_t>& v,int T){
    need(v.size()==size_t(T+2)*w.m*4,"output extent");
    for(int t=0;t<T+2;++t)for(int r=0;r<w.m;++r){const auto bits=get<uint32_t>(v.data()+(size_t(t)*w.m+r)*4);
        if(t>=T)need(bits==0xffffffffu,"inactive output row changed");
        else need(std::isfinite(std::bit_cast<float>(bits)),"nonfinite/incomplete output");}
}
void diagnostic(const Matrix& w,const std::vector<uint8_t>& baseline,const std::vector<uint8_t>& actual,int T){
    long double error=0,signal=0;double maximum=0;uint64_t different=0;
    for(size_t i=0;i<size_t(T)*w.m;++i){const float a=get<float>(baseline.data()+i*4),b=get<float>(actual.data()+i*4);
        need(std::isfinite(a)&&std::isfinite(b),"nonfinite diagnostic");const double d=double(a)-b;error+=d*d;signal+=double(a)*a;maximum=std::max(maximum,std::abs(d));different+=a!=b;}
    std::printf("{\"kind\":\"numerical_diagnostic\",\"name\":\"%s\",\"T\":%d,\"NRMSE\":%.9g,\"max_abs\":%.9g,\"different_values\":%llu,\"quality_gate\":false}\n",w.name.c_str(),T,std::sqrt(double(error/(signal?signal:1))),maximum,(unsigned long long)different);
}
void partial_checks(Stream& s,const Matrix& source){
    for(int m:{1,7,9}){
        const auto layout=K::qwen4_dense_w4_layout(source.k,m);std::vector<uint8_t> packed(layout.bytes);
        std::string error;need(K::qwen4_dense_pack_w4(source.raw.data(),size_t(source.k/32)*m*34,source.k,m,packed.data(),packed.size(),error),error.c_str());
        const auto expected=expand_cpu(packed,source.k,m);Buffer bank(packed.size()),out(expected.size()*2+32);bank.put(packed.data());
        ck(cudaStreamSynchronize(nullptr),"partial allocation default-stream handoff");
        ck(cudaMemsetAsync(out.data,0xff,out.bytes,s.s),"partial output poison");
        need(K::qwen4_dense_w4_dequant_f16(bank.data,out.as<uint16_t>(),source.k,m,s.s),"partial expansion");s.sync();const auto got=out.read();
        need(!std::memcmp(got.data(),expected.data(),expected.size()*2),"partial CPU expansion mismatch");
        for(size_t i=expected.size()*2;i<got.size();++i)need(got[i]==0xff,"partial output tail changed");
        need(!K::qwen4_dense_w4_dequant_f16(bank.data,out.as<uint16_t>(),source.k,0,s.s),"zero M admitted");
        need(!K::qwen4_dense_w4_dequant_f16(bank.data,out.as<uint16_t>(),1024,m,s.s),"unsupported K admitted");
        need(!K::qwen4_dense_w4_dequant_f16(bank.data,bank.as<uint16_t>(),source.k,m,s.s),"exact alias admitted");
        need(!K::qwen4_dense_w4_dequant_f16(bank.data,reinterpret_cast<uint16_t*>(bank.data+16),source.k,m,s.s),"overlap admitted");
        need(!K::qwen4_dense_w4_dequant_f16(bank.data+1,out.as<uint16_t>(),source.k,m,s.s),"unaligned bank admitted");
        need(!K::qwen4_dense_w4_dequant_f16(bank.data,reinterpret_cast<uint16_t*>(out.data+2),source.k,m,s.s),"unaligned output admitted");
        bank.guards();out.guards();need(bank.read()==packed,"partial bank mutation");
    }
}
}
int main(int argc,char** argv){
    std::setvbuf(stdout,nullptr,_IONBF,0);
    try{
        need(argc==4,"usage: native_dense_w4f16_probe weights_dir activations_dir device");const int device=std::stoi(argv[3]);need(device>=0&&device<4,"device range");
        ck(cudaSetDevice(device),"select device");cudaDeviceProp props{};ck(cudaGetDeviceProperties(&props,device),"properties");need(props.warpSize==64&&!std::strncmp(props.gcnArchName,"gfx906",6),"gfx906 wave64 required");
        Stream s;uint64_t expansion_values=0,oracle_values=0,replay_values=0,refresh_values=0;
        std::printf("{\"kind\":\"identity\",\"device\":%d,\"target\":\"qwen4-dense-w4a8-decode-w4f16-prefill-v1\",\"scope\":\"Actual retained prefill projection inputs, independent front/output fixtures; no intervening recurrence/attention or AgentOps quality\",\"baseline\":\"Selected Q8_0 dequant each call and FP16-input FP32-output hipBLAS\",\"candidate\":\"Same decode W4 bank, RN16(RN32(scale*code)) expansion every call and same hipBLAS\",\"oracle\":\"Independent full host W4 expansion; identical pinned vendor GEMM reduction, not an independent CPU GEMM oracle\"}\n",device);
        for(int layer:{0,3}){
            const bool qsa=layer==3;const std::string prefix="blk."+std::to_string(layer)+".";std::vector<std::unique_ptr<Matrix>> matrices;
            if(qsa){matrices.emplace_back(new Matrix(argv[1],prefix+"attn_q.weight",2048,8192));matrices.emplace_back(new Matrix(argv[1],prefix+"attn_k.weight",2048,512));matrices.emplace_back(new Matrix(argv[1],prefix+"attn_v.weight",2048,512));}
            else{matrices.emplace_back(new Matrix(argv[1],prefix+"attn_qkv.weight",2048,8192));matrices.emplace_back(new Matrix(argv[1],prefix+"attn_gate.weight",2048,4096));}
            matrices.emplace_back(new Matrix(argv[1],prefix+(qsa?"attn_output.weight":"ssm_out.weight"),4096,2048));
            const std::string stem=std::string(argv[2])+"/dense_l"+std::to_string(layer);
            const auto hf=load<uint16_t>(stem+"_mixed_t4096_k2048.f16",size_t(4096)*2048),ho=load<uint16_t>(stem+"_out_t4096_k4096.f16",size_t(4096)*4096);
            for(auto v:hf)need(std::isfinite(fp16(v)),"nonfinite actual front input");for(auto v:ho)need(std::isfinite(fp16(v)),"nonfinite actual output input");
            Buffer xf(hf.size()*2),xo(ho.size()*2),scratch(size_t(8192)*2048*2);xf.put(hf.data());xo.put(ho.data());
            ck(cudaStreamSynchronize(nullptr),"initial allocation default-stream handoff");
            for(auto& wp:matrices){auto& w=*wp;
                ck(cudaMemsetAsync(scratch.data,0xff,scratch.bytes,s.s),"expansion poison");
                need(K::qwen4_dense_w4_dequant_f16(w.w4.data,scratch.as<uint16_t>(),w.k,w.m,s.s),"full expansion");s.sync();const auto got=scratch.read();
                need(!std::memcmp(got.data(),w.expanded.data(),w.expanded.size()*2),"full CPU expansion mismatch");
                for(size_t i=w.expanded.size()*2;i<got.size();++i)need(got[i]==0xff,"full expansion tail changed");expansion_values+=w.expanded.size();
                need(K::qwen4_dense_w4_dequant_f16_scalar(w.w4.data,scratch.as<uint16_t>(),w.k,w.m,s.s),"scalar conversion control");
                s.sync();need(scratch.read()==got,"full scalar/vector expansion equivalence failed");
                Graph b(s.s,4,[&]{K::dequant_f16(8,w.w8.data,0,w.m,w.k,scratch.as<uint16_t>(),s.s);});
                Graph c(s.s,4,[&]{need(K::qwen4_dense_w4_dequant_f16(w.w4.data,scratch.as<uint16_t>(),w.k,w.m,s.s),"timed expansion");});
                b.run();c.run();s.sync();std::vector<double> bt,ct;for(int repeat=0;repeat<2;++repeat){bt.push_back(b.time(s));ct.push_back(c.time(s));ct.push_back(c.time(s));bt.push_back(b.time(s));}
                Graph previous(s.s,4,[&]{need(K::qwen4_dense_w4_dequant_f16_scalar(w.w4.data,scratch.as<uint16_t>(),w.k,w.m,s.s),"scalar timed control");});
                previous.run();c.run();s.sync();std::vector<double> pt,nt;for(int repeat=0;repeat<2;++repeat){pt.push_back(previous.time(s));nt.push_back(c.time(s));nt.push_back(c.time(s));pt.push_back(previous.time(s));}
                std::printf("{\"kind\":\"expansion_timing\",\"name\":\"%s\",\"baseline_us\":%.6f,\"candidate_us\":%.6f,\"candidate_over_baseline\":%.9f,\"previous_scalar_us\":%.6f,\"same_elf_candidate_us\":%.6f,\"candidate_over_previous_scalar\":%.9f,\"ABBA_repeats\":2,\"graph_iterations\":4}\n",w.name.c_str(),median(bt),median(ct),median(ct)/median(bt),median(pt),median(nt),median(nt)/median(pt));
            }
            if(layer==0){partial_checks(s,*matrices.front());partial_checks(s,*matrices.back());}
            for(int T:{512,4096}){
                std::vector<std::unique_ptr<Buffer>> reference,oracle,output;
                for(auto& w:matrices){const size_t extent=size_t(T+2)*w->m*4;reference.emplace_back(new Buffer(extent));oracle.emplace_back(new Buffer(extent));output.emplace_back(new Buffer(extent));}
                ck(cudaStreamSynchronize(nullptr),"case allocation default-stream handoff");
                for(auto* list:{&reference,&oracle,&output})for(auto& b:*list)ck(cudaMemsetAsync(b->data,0xff,b->bytes,s.s),"case output poison");
                const auto single=[&](size_t i,int arm){auto& w=*matrices[i];const void* weight=w.oracle.data;
                    if(arm==0){K::dequant_f16(8,w.w8.data,0,w.m,w.k,scratch.as<uint16_t>(),s.s);weight=scratch.data;}
                    if(arm==1){need(K::qwen4_dense_w4_dequant_f16(w.w4.data,scratch.as<uint16_t>(),w.k,w.m,s.s),"candidate expansion");weight=scratch.data;}
                    auto& y=(arm==0?reference:arm==1?output:oracle)[i];gemm(s,w,weight,w.k==2048?xf.data:xo.data,y->as<float>(),T,w.m);};
                const auto baseline=[&]{for(size_t i=0;i<matrices.size();++i)single(i,0);};
                const auto candidate=[&]{for(size_t i=0;i<matrices.size();++i)single(i,1);};
                const auto host_oracle=[&]{for(size_t i=0;i<matrices.size();++i)single(i,2);};
                baseline();host_oracle();candidate();s.sync();std::vector<std::vector<uint8_t>> expected;
                for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];auto y=output[i]->read();const auto own=oracle[i]->read();output_checks(w,y,T);output_checks(w,own,T);
                    need(y==own,"full host-expanded weight GEMM oracle mismatch");oracle_values+=uint64_t(T)*w.m;diagnostic(w,reference[i]->read(),y,T);expected.push_back(std::move(y));}
                for(auto& y:output)ck(cudaMemsetAsync(y->data,0xff,y->bytes,s.s),"replay poison");candidate();s.sync();
                for(size_t i=0;i<matrices.size();++i){need(output[i]->read()==expected[i],"full deterministic replay mismatch");replay_values+=uint64_t(T)*matrices[i]->m;}
                Graph b(s.s,2,baseline),c(s.s,2,candidate);b.run();c.run();s.sync();
                if(T==512){
                    auto changed_front=hf,changed_out=ho;for(auto& v:changed_front)v^=0x8000;for(auto& v:changed_out)v^=0x8000;
                    ck(cudaMemcpyAsync(xf.data,changed_front.data(),xf.bytes,cudaMemcpyHostToDevice,s.s),"graph B front");
                    ck(cudaMemcpyAsync(xo.data,changed_out.data(),xo.bytes,cudaMemcpyHostToDevice,s.s),"graph B output input");c.run();host_oracle();s.sync();uint64_t changed=0;
                    for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];const auto y=output[i]->read();output_checks(w,y,T);need(y==oracle[i]->read(),"graph B refreshed full oracle mismatch");
                        for(size_t j=0;j<size_t(T)*w.m;++j)changed+=get<uint32_t>(y.data()+j*4)!=get<uint32_t>(expected[i].data()+j*4);refresh_values+=uint64_t(T)*w.m;}
                    need(changed>0,"graph B did not change output");
                    ck(cudaMemcpyAsync(xf.data,hf.data(),xf.bytes,cudaMemcpyHostToDevice,s.s),"graph A front restore");
                    ck(cudaMemcpyAsync(xo.data,ho.data(),xo.bytes,cudaMemcpyHostToDevice,s.s),"graph A output input restore");c.run();s.sync();
                    for(size_t i=0;i<matrices.size();++i)need(output[i]->read()==expected[i],"graph A/B/A restoration mismatch");
                }
                std::vector<double> bt,ct;for(int repeat=0;repeat<2;++repeat){bt.push_back(b.time(s));ct.push_back(c.time(s));ct.push_back(c.time(s));bt.push_back(b.time(s));}
                s.sync();for(size_t i=0;i<matrices.size();++i)need(output[i]->read()==expected[i],"timed graph changed output");
                std::printf("{\"kind\":\"timing\",\"layer\":%d,\"family\":\"%s\",\"T\":%d,\"matrices\":%zu,\"includes_expansion_every_call\":true,\"baseline_us\":%.6f,\"candidate_us\":%.6f,\"candidate_over_baseline\":%.9f,\"ABBA_repeats\":2,\"graph_iterations\":2}\n",layer,qsa?"QSA":"GDN",T,matrices.size(),median(bt),median(ct),median(ct)/median(bt));
                for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];Graph pb(s.s,2,[&]{single(i,0);}),pc(s.s,2,[&]{single(i,1);});pb.run();pc.run();s.sync();std::vector<double> pt,qt;
                    for(int repeat=0;repeat<2;++repeat){pt.push_back(pb.time(s));qt.push_back(pc.time(s));qt.push_back(pc.time(s));pt.push_back(pb.time(s));}
                    s.sync();need(output[i]->read()==expected[i],"individual timed projection changed output");
                    std::printf("{\"kind\":\"projection_timing\",\"name\":\"%s\",\"T\":%d,\"includes_expansion_every_call\":true,\"baseline_us\":%.6f,\"candidate_us\":%.6f,\"candidate_over_baseline\":%.9f,\"ABBA_repeats\":2,\"graph_iterations\":2}\n",w.name.c_str(),T,median(pt),median(qt),median(qt)/median(pt));
                }
                for(auto* list:{&reference,&oracle,&output})for(auto& y:*list)y->guards();
            }
            for(auto& w:matrices){need(w->w8.read()==w->raw,"original weights mutated");need(w->w4.read()==w->packed,"W4 weights mutated");need(w->oracle.read()==bytes(w->expanded),"oracle weights mutated");w->w8.guards();w->w4.guards();w->oracle.guards();}
            need(xf.read()==bytes(hf),"front input mutated");need(xo.read()==bytes(ho),"output input mutated");xf.guards();xo.guards();scratch.guards();
        }
        std::printf("{\"kind\":\"closure\",\"status\":\"PASS_NATIVE_DENSE_W4F16_BULK_COMPONENT\",\"full_CPU_expansion_values\":%llu,\"full_host_weight_oracle_values\":%llu,\"full_replay_values\":%llu,\"graph_refreshed_values\":%llu,\"partial_shapes\":6,\"production_qualified\":false,\"task_quality_measured\":false}\n",(unsigned long long)expansion_values,(unsigned long long)oracle_values,(unsigned long long)replay_values,(unsigned long long)refresh_values);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"native_dense_w4f16_probe: %s\n",e.what());return 1;}
}
