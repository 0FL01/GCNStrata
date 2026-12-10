// Actual retained Qwen4 dense weight and prefill activation fixtures. Narrow
// cases are slices of real prefill inputs, not captured decode activations.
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
struct Matrix{
    std::string name;int k,m;std::vector<uint8_t> raw,packed;Buffer w8,w4;
    Matrix(const std::string& dir,const std::string& name_,int k_,int m_):name(name_),k(k_),m(m_),
      raw(load<uint8_t>(dir+"/"+name+".q8_0",size_t(k/32)*m*34)),packed(K::qwen4_dense_w4_layout(k,m).bytes),w8(raw.size()),w4(packed.size()){
        std::string error;need(K::qwen4_dense_pack_w4(raw.data(),raw.size(),k,m,packed.data(),packed.size(),error),error.c_str());w8.put(raw.data());w4.put(packed.data());
        std::printf("{\"kind\":\"matrix\",\"name\":\"%s\",\"K\":%d,\"M\":%d,\"original_bytes\":%zu,\"resident_W4_bytes\":%zu,\"original_fnv64\":\"%016llx\",\"W4_fnv64\":\"%016llx\"}\n",name.c_str(),k,m,raw.size(),packed.size(),(unsigned long long)hash(raw.data(),raw.size()),(unsigned long long)hash(packed.data(),packed.size()));
    }
};
int nibble(const uint8_t* p,size_t element){const int n=(p[element/2]>>(4*(element&1)))&15;return n>=8?n-16:n;}
int activation(const std::vector<uint8_t>& q,size_t group,int j,size_t groups,int bits){
    const int high=nibble(q.data()+group*16,size_t(j));
    return bits==4?high:16*high+nibble(q.data()+groups*16+group*16,size_t(j))+8;
}
void check_prepare(const std::vector<float>& input,const std::vector<uint8_t>& q,int k,int T,int bits){
    const size_t groups=size_t(k/32)*T;
    // All narrow groups, plus every 257th bulk group and both boundaries.
    for(size_t g=0;g<groups;++g){if(T>8 && g!=0 && g+1!=groups && g%257)continue;
        float maximum=0;for(int j=0;j<32;++j)maximum=std::max(maximum,std::min(65504.0f,std::abs(input[g*32+j])));
        const float d=div(maximum,float(bits==8?127:7));
        const float expected=bits==8?half_round(d):d;
        need(std::bit_cast<uint32_t>(get<float>(q.data()+groups*(bits==8?32:16)+g*4))==std::bit_cast<uint32_t>(expected),"activation CPU scale mismatch");
        for(int j=0;j<32;++j){const float v=std::clamp(input[g*32+j],-65504.0f,65504.0f);const float ratio=d==0.0f?0.0f:div(v,d);
            const int qi=int(bits==8?std::round(ratio):std::nearbyint(ratio));const int expected_q=std::clamp(qi,bits==8?-127:-7,bits==8?127:7);
            need(activation(q,g,j,groups,bits)==expected_q,"activation CPU code mismatch");}
    }
}
float oracle(const Matrix& w,const std::vector<uint8_t>& q,int T,int t,int row,int bits){
    float partial[32]{};const int groups=w.k/32;const size_t wg=size_t(w.m)*groups,xg=size_t(T)*groups;
    for(int lane=0;lane<32;++lane)for(int g=lane;g<groups;g+=32){
        const size_t wi=size_t(row)*groups+g,xi=size_t(t)*groups+g;int dot=0;
        for(int j=0;j<32;++j)dot+=nibble(w.packed.data()+wi*16,j)*activation(q,xi,j,xg,bits);
        const float scale=get<float>(w.packed.data()+wg*16+wi*4),dx=get<float>(q.data()+xg*(bits==8?32:16)+xi*4);
        partial[lane]=add(partial[lane],mul(mul(scale,dx),float(dot)));
    }
    for(int d=16;d;d>>=1){float next[32];for(int i=0;i<32;++i)next[i]=add(partial[i],partial[i^d]);std::memcpy(partial,next,sizeof next);}
    return partial[0];
}
void output_checks(const Matrix& w,const std::vector<uint8_t>& v,int T,int ldy){
    for(int t=0;t<T+2;++t)for(int r=0;r<ldy;++r){const auto bits=get<uint32_t>(v.data()+(size_t(t)*ldy+r)*4);
        if(t>=T || r>=w.m)need(bits==0xffffffffu,"inactive output/padding changed");
        else need(std::isfinite(std::bit_cast<float>(bits)),"nonfinite/incomplete output");}
}
void cpu_output_checks(const Matrix& w,const std::vector<uint8_t>& prepared,const std::vector<uint8_t>& result,int T,int bits){
    const int ldy=w.m+37;const std::array<int,3> tokens{0,T/2,T-1};
    const std::array<int,8> outputs{0,1,7,8,w.m/2-1,w.m/2,w.m-2,w.m-1};
    for(int t:tokens)for(int row:outputs){const float expected=oracle(w,prepared,T,t,row,bits);
        if(std::bit_cast<uint32_t>(expected)!=get<uint32_t>(result.data()+(size_t(t)*ldy+row)*4))fail("own CPU oracle mismatch "+w.name+" T"+std::to_string(T)+" A"+std::to_string(bits));}
}
void error_report(const Matrix& w,const std::vector<uint8_t>& baseline,const std::vector<uint8_t>& actual,int T,int bits){
    long double error=0,signal=0;double maxabs=0;uint64_t differences=0;
    for(int t=0;t<T;++t)for(int row=0;row<w.m;++row){const float a=get<float>(baseline.data()+(size_t(t)*w.m+row)*4),b=get<float>(actual.data()+(size_t(t)*(w.m+37)+row)*4);
        need(std::isfinite(a)&&std::isfinite(b),"nonfinite diagnostic");const double d=double(a)-b;error+=d*d;signal+=double(a)*a;maxabs=std::max(maxabs,std::abs(d));differences+=a!=b;}
    std::printf("{\"kind\":\"numerical_diagnostic\",\"name\":\"%s\",\"T\":%d,\"activation_bits\":%d,\"NRMSE\":%.9g,\"max_abs\":%.9g,\"different_values\":%llu,\"quality_gate\":false}\n",w.name.c_str(),T,bits,std::sqrt(double(error/(signal?signal:1))),maxabs,(unsigned long long)differences);
}
}

int main(int argc,char** argv){
    std::setvbuf(stdout,nullptr,_IONBF,0);
    try{
        need(argc==4,"usage: native_dense_probe weights_dir activations_dir device");const int device=std::stoi(argv[3]);need(device>=0&&device<4,"device range");
        setenv("STRATA_Q4_Q8_POLICY","1",1);K::native_mmvq_set_multi_exact(true);
        ck(cudaSetDevice(device),"select device");cudaDeviceProp props{};ck(cudaGetDeviceProperties(&props,device),"properties");need(props.warpSize==64&&!std::strncmp(props.gcnArchName,"gfx906",6),"gfx906 wave64 required");
        Stream s;uint64_t oracle_words=0,replay_words=0;
        std::printf("{\"kind\":\"identity\",\"device\":%d,\"scope\":\"Actual dense Q8_0 weights and retained T4096 prefill activations; narrow slices are not actual decode captures; projection-set components exclude recurrence/attention, HC and router; no AgentOps speed or quality claim\",\"narrow_baseline\":\"selected Q8 shape policy plus direct Q8_1 prepare\",\"bulk_baseline\":\"production dequant_f16 plus FP16-input FP32-output hipBLAS including dequant every call\",\"target_A8\":\"qwen4-dense-sym-w4a8-v1\",\"target_A4\":\"qwen4-dense-sym-w4a4-v1\"}\n",device);
        for(int layer:{0,3}){
            const bool qsa=layer==3;const std::string prefix="blk."+std::to_string(layer)+".";std::vector<std::unique_ptr<Matrix>> matrices;
            if(qsa){matrices.emplace_back(new Matrix(argv[1],prefix+"attn_q.weight",2048,8192));matrices.emplace_back(new Matrix(argv[1],prefix+"attn_k.weight",2048,512));matrices.emplace_back(new Matrix(argv[1],prefix+"attn_v.weight",2048,512));}
            else{matrices.emplace_back(new Matrix(argv[1],prefix+"attn_qkv.weight",2048,8192));matrices.emplace_back(new Matrix(argv[1],prefix+"attn_gate.weight",2048,4096));}
            matrices.emplace_back(new Matrix(argv[1],prefix+(qsa?"attn_output.weight":"ssm_out.weight"),4096,2048));
            const std::string stem=std::string(argv[2])+"/dense_l"+std::to_string(layer);
            auto hf=load<uint16_t>(stem+"_mixed_t4096_k2048.f16",size_t(4096)*2048),ho=load<uint16_t>(stem+"_out_t4096_k4096.f16",size_t(4096)*4096);
            std::vector<float> ff(hf.size()),fo(ho.size());for(size_t i=0;i<hf.size();++i){ff[i]=fp16(hf[i]);need(std::isfinite(ff[i]),"nonfinite actual front input");}for(size_t i=0;i<ho.size();++i){fo[i]=fp16(ho[i]);need(std::isfinite(fo[i]),"nonfinite actual output input");}
            Buffer xf(ff.size()*4),xo(fo.size()*4),xf16(hf.size()*2),xo16(ho.size()*2),scratch(size_t(8192)*2048*2);
            xf.put(ff.data());xo.put(fo.data());xf16.put(hf.data());xo16.put(ho.data());
            ck(cudaStreamSynchronize(nullptr),"initial allocation default-stream handoff");
            for(int T:{1,2,3,7,8,512,4096}){
                const bool bulk=T>8;Buffer qf(K::native_q8_1_bytes(2048,bulk?1:T)),qo(K::native_q8_1_bytes(4096,bulk?1:T));
                std::vector<std::unique_ptr<Buffer>> reference,output;std::vector<std::vector<uint8_t>> baseline;
                for(auto& wp:matrices){reference.emplace_back(new Buffer(size_t(T)*wp->m*4));output.emplace_back(new Buffer(size_t(T+2)*(wp->m+37)*4));}
                ck(cudaStreamSynchronize(nullptr),"case allocation default-stream handoff");
                const auto base=[&]{
                    if(!bulk){K::native_quantize_q8_1(xf.as<float>(),qf.data,2048,T,s.s);K::native_quantize_q8_1(xo.as<float>(),qo.data,4096,T,s.s);}
                    for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];const bool front=w.k==2048;
                        if(!bulk)K::native_mmvq(8,w.w8.data,front?qf.data:qo.data,reference[i]->as<float>(),w.k,w.m,T,s.s);
                        else {K::dequant_f16(8,w.w8.data,0,w.m,w.k,scratch.as<uint16_t>(),s.s);const float one=1,zero=0;
                            bc(hipblasGemmEx(s.blas,HIPBLAS_OP_T,HIPBLAS_OP_N,w.m,T,w.k,&one,scratch.data,HIP_R_16F,w.k,front?xf16.data:xo16.data,HIP_R_16F,w.k,&zero,reference[i]->data,HIP_R_32F,w.m,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));}
                    }
                };
                base();s.sync();for(auto& r:reference)baseline.push_back(r->read());
                for(int bits:{8,4}){
                    Buffer af(K::qwen4_dense_activation_bytes(2048,T,bits)),ao(K::qwen4_dense_activation_bytes(4096,T,bits));
                    ck(cudaStreamSynchronize(nullptr),"prepared allocation default-stream handoff");
                    const auto prepare=[&]{if(bulk){need(K::qwen4_dense_prepare_f16(xf16.as<uint16_t>(),2048,T,bits,af.data,s.s),"front f16 prepare");need(K::qwen4_dense_prepare_f16(xo16.as<uint16_t>(),4096,T,bits,ao.data,s.s),"out f16 prepare");}
                        else {need(K::qwen4_dense_prepare_f32(xf.as<float>(),2048,T,bits,af.data,s.s),"front f32 prepare");need(K::qwen4_dense_prepare_f32(xo.as<float>(),4096,T,bits,ao.data,s.s),"out f32 prepare");}};
                    const auto candidate=[&]{prepare();for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];need(K::qwen4_dense_w4_mm(w.w4.data,w.k==2048?af.data:ao.data,output[i]->as<float>(),w.k,w.m,T,w.m+37,bits,bulk?16:6,s.s),"dense launch");}};
                    for(auto& y:output)ck(cudaMemsetAsync(y->data,0xff,y->bytes,s.s),"poison");candidate();s.sync();
                    const auto pa=af.read(),pb=ao.read();check_prepare(ff,pa,2048,T,bits);check_prepare(fo,pb,4096,T,bits);
                    std::vector<std::vector<uint8_t>> expected;
                    for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];expected.push_back(output[i]->read());output_checks(w,expected.back(),T,w.m+37);cpu_output_checks(w,w.k==2048?pa:pb,expected.back(),T,bits);oracle_words+=24;error_report(w,baseline[i],expected.back(),T,bits);}
                    if(T==3){
                        auto& w=*matrices[0];
                        for(int partial:{1,7,9}){
                            const auto layout=K::qwen4_dense_w4_layout(w.k,partial);std::vector<uint8_t> host(layout.bytes);std::string error;
                            need(K::qwen4_dense_pack_w4(w.raw.data(),size_t(partial)*(w.k/32)*34,w.k,partial,host.data(),host.size(),error),"partial matrix pack");
                            Buffer weight(host.size()),y(size_t(T+2)*(partial+5)*4);weight.put(host.data());
                            ck(cudaStreamSynchronize(nullptr),"partial allocation default-stream handoff");
                            for(int tile:{0,4,5,6,16}){
                                ck(cudaMemsetAsync(y.data,0xff,y.bytes,s.s),"partial poison");
                                need(K::qwen4_dense_w4_mm(weight.data,af.data,y.as<float>(),w.k,partial,T,partial+5,bits,tile,s.s),"partial matrix launch");s.sync();const auto got=y.read();
                                for(int t=0;t<T+2;++t)for(int row=0;row<partial+5;++row){const auto value=get<uint32_t>(got.data()+(size_t(t)*(partial+5)+row)*4);
                                    if(t<T && row<partial)need(value==get<uint32_t>(expected[0].data()+(size_t(t)*(w.m+37)+row)*4),"partial output mismatch");
                                    else need(value==0xffffffffu,"partial padding/tail write");}
                            }
                            weight.guards();y.guards();
                        }
                        need(!K::qwen4_dense_w4_mm(w.w4.data,af.data,output[0]->as<float>(),w.k,0,T,w.m+37,bits,0,s.s),"zero matrix accepted");
                        need(!K::qwen4_dense_w4_mm(w.w4.data,af.data,output[0]->as<float>(),w.k,w.m,0,w.m+37,bits,16,s.s),"zero rows accepted");
                    }
                    // Opposite output poison then replay; bulk and narrow share
                    // the exact own reduction for every active narrow value.
                    for(auto& y:output)ck(cudaMemsetAsync(y->data,0xff,y->bytes,s.s),"replay poison");candidate();s.sync();
                    for(size_t i=0;i<matrices.size();++i){need(output[i]->read()==expected[i],"deterministic full output replay mismatch");replay_words+=uint64_t(T)*matrices[i]->m;}
                    if(!bulk){
                        for(auto& y:output)ck(cudaMemsetAsync(y->data,0xff,y->bytes,s.s),"original narrow equivalence poison");
                        for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];need(K::qwen4_dense_w4_mm(w.w4.data,w.k==2048?af.data:ao.data,output[i]->as<float>(),w.k,w.m,T,w.m+37,bits,0,s.s),"original narrow equivalence");}
                        s.sync();for(size_t i=0;i<matrices.size();++i)need(output[i]->read()==expected[i],"floor/original narrow own arithmetic differs");
                        for(auto& y:output)ck(cudaMemsetAsync(y->data,0xff,y->bytes,s.s),"shared narrow equivalence poison");
                        for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];need(K::qwen4_dense_w4_mm(w.w4.data,w.k==2048?af.data:ao.data,output[i]->as<float>(),w.k,w.m,T,w.m+37,bits,4,s.s),"shared narrow equivalence");}
                        s.sync();for(size_t i=0;i<matrices.size();++i)need(output[i]->read()==expected[i],"floor/shared narrow own arithmetic differs");
                        for(auto& y:output)ck(cudaMemsetAsync(y->data,0xff,y->bytes,s.s),"bulk equivalence poison");
                        for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];need(K::qwen4_dense_w4_mm(w.w4.data,w.k==2048?af.data:ao.data,output[i]->as<float>(),w.k,w.m,T,w.m+37,bits,16,s.s),"narrow-to-bulk equivalence");}
                        s.sync();for(size_t i=0;i<matrices.size();++i)need(output[i]->read()==expected[i],"bulk/narrow own arithmetic differs");
                    }
                    // An independent T1 call checks every output at all three
                    // sampled token positions in the full bulk projection.
                    if(bulk)for(int t:{0,T/2,T-1})for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];Buffer oneq(K::qwen4_dense_activation_bytes(w.k,1,bits)),oney(size_t(w.m)*4);
                        ck(cudaStreamSynchronize(nullptr),"T1 allocation default-stream handoff");
                        const float* original=(w.k==2048?xf.as<float>():xo.as<float>())+size_t(t)*w.k;
                        need(K::qwen4_dense_prepare_f32(original,w.k,1,bits,oneq.data,s.s),"T1 prepare");need(K::qwen4_dense_w4_mm(w.w4.data,oneq.data,oney.as<float>(),w.k,w.m,1,w.m,bits,0,s.s),"T1 reference");s.sync();const auto own=oney.read();
                        need(!std::memcmp(own.data(),expected[i].data()+size_t(t)*(w.m+37)*4,own.size()),"bulk/T1 all-output arithmetic mismatch");oneq.guards();oney.guards();}
                    if(T!=7){
                        const int nodes=bulk?2:16;Graph b(s.s,nodes,base),c(s.s,nodes,candidate);b.run();c.run();s.sync();std::vector<double> bt,ct;
                        if(T==2){
                            std::vector<float> changed_front(ff.begin(),ff.begin()+size_t(T)*2048),changed_out(fo.begin(),fo.begin()+size_t(T)*4096);
                            for(auto& x:changed_front)x=-x;for(auto& x:changed_out)x=-x;
                            ck(cudaMemcpyAsync(xf.data,changed_front.data(),changed_front.size()*4,cudaMemcpyHostToDevice,s.s),"graph payload B front");
                            ck(cudaMemcpyAsync(xo.data,changed_out.data(),changed_out.size()*4,cudaMemcpyHostToDevice,s.s),"graph payload B out");c.run();s.sync();uint64_t changed=0;
                            for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];const auto payload_b=output[i]->read();output_checks(w,payload_b,T,w.m+37);
                                for(int t=0;t<T;++t)for(int r=0;r<w.m;++r){const size_t at=(size_t(t)*(w.m+37)+r)*4;const float a=get<float>(expected[i].data()+at),v=get<float>(payload_b.data()+at);need(v==-a,"captured graph failed refreshed sign-flip payload");changed+=v!=a;}}
                            need(changed>0,"graph payload witness has no changed outputs");
                            ck(cudaMemcpyAsync(xf.data,ff.data(),changed_front.size()*4,cudaMemcpyHostToDevice,s.s),"graph payload A restore front");
                            ck(cudaMemcpyAsync(xo.data,fo.data(),changed_out.size()*4,cudaMemcpyHostToDevice,s.s),"graph payload A restore out");c.run();s.sync();
                            for(size_t i=0;i<matrices.size();++i)need(output[i]->read()==expected[i],"captured graph A/B/A restoration mismatch");
                        }
                        for(int repeat=0;repeat<2;++repeat){bt.push_back(b.time(s));ct.push_back(c.time(s));ct.push_back(c.time(s));bt.push_back(b.time(s));}
                        s.sync();for(size_t i=0;i<matrices.size();++i)need(output[i]->read()==expected[i],"timed graph changed own output");
                        double own_previous_us=0.0;
                        if(!bulk){
                            const auto previous=[&]{prepare();for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];need(K::qwen4_dense_w4_mm(w.w4.data,w.k==2048?af.data:ao.data,output[i]->as<float>(),w.k,w.m,T,w.m+37,bits,4,s.s),"previous narrow timing");}};
                            Graph old(s.s,nodes,previous);old.run();s.sync();std::vector<double> ot,nt;
                            for(int repeat=0;repeat<2;++repeat){ot.push_back(old.time(s));nt.push_back(c.time(s));nt.push_back(c.time(s));ot.push_back(old.time(s));}
                            own_previous_us=median(ot);
                            s.sync();for(size_t i=0;i<matrices.size();++i)need(output[i]->read()==expected[i],"old/new timing own output differs");
                            std::printf("{\"kind\":\"narrow_dataflow_timing\",\"layer\":%d,\"T\":%d,\"activation_bits\":%d,\"previous_us\":%.6f,\"candidate_us\":%.6f,\"candidate_over_previous\":%.9f,\"ABBA_repeats\":2,\"graph_iterations\":%d}\n",layer,T,bits,own_previous_us,median(nt),median(nt)/own_previous_us,nodes);
                        }
                        if(!bulk)for(size_t i=0;i<matrices.size();++i){auto& w=*matrices[i];
                            const auto projection=[&](int tile){const bool front=w.k==2048;
                                need(K::qwen4_dense_prepare_f32(front?xf.as<float>():xo.as<float>(),w.k,T,bits,front?af.data:ao.data,s.s),"individual projection prepare");
                                need(K::qwen4_dense_w4_mm(w.w4.data,front?af.data:ao.data,output[i]->as<float>(),w.k,w.m,T,w.m+37,bits,tile,s.s),"individual projection launch");};
                            Graph po(s.s,nodes,[&]{projection(4);}),pn(s.s,nodes,[&]{projection(6);});po.run();pn.run();s.sync();std::vector<double> ot,nt;
                            for(int repeat=0;repeat<2;++repeat){ot.push_back(po.time(s));nt.push_back(pn.time(s));nt.push_back(pn.time(s));ot.push_back(po.time(s));}
                            s.sync();need(output[i]->read()==expected[i],"individual projection timed output differs");
                            std::printf("{\"kind\":\"projection_resource_timing\",\"name\":\"%s\",\"T\":%d,\"activation_bits\":%d,\"includes_own_input_preparation\":true,\"summable_as_full_projection_set\":false,\"previous_us\":%.6f,\"candidate_us\":%.6f,\"candidate_over_previous\":%.9f,\"ABBA_repeats\":2,\"graph_iterations\":%d}\n",w.name.c_str(),T,bits,median(ot),median(nt),median(nt)/median(ot),nodes);
                        }
                        std::printf("{\"kind\":\"timing\",\"layer\":%d,\"family\":\"%s\",\"T\":%d,\"activation_bits\":%d,\"matrices\":%zu,\"includes_both_input_preparations\":true,\"baseline_us\":%.6f,\"candidate_us\":%.6f,\"candidate_over_baseline\":%.9f,\"ABBA_repeats\":2,\"graph_iterations\":%d}\n",layer,qsa?"QSA":"GDN",T,bits,matrices.size(),median(bt),median(ct),median(ct)/median(bt),nodes);
                    }
                    for(auto& y:output)y->guards();af.guards();ao.guards();
                }
                qf.guards();qo.guards();for(auto& y:reference)y->guards();
            }
            for(auto& w:matrices){need(w->w8.read()==w->raw,"original weights mutated");need(w->w4.read()==w->packed,"packed weights mutated");w->w8.guards();w->w4.guards();}
            need(xf.read()==std::vector<uint8_t>(reinterpret_cast<uint8_t*>(ff.data()),reinterpret_cast<uint8_t*>(ff.data())+ff.size()*4),"front input mutation");
            need(xo.read()==std::vector<uint8_t>(reinterpret_cast<uint8_t*>(fo.data()),reinterpret_cast<uint8_t*>(fo.data())+fo.size()*4),"output input mutation");
            need(xf16.read()==std::vector<uint8_t>(reinterpret_cast<uint8_t*>(hf.data()),reinterpret_cast<uint8_t*>(hf.data())+hf.size()*2),"front f16 mutation");
            need(xo16.read()==std::vector<uint8_t>(reinterpret_cast<uint8_t*>(ho.data()),reinterpret_cast<uint8_t*>(ho.data())+ho.size()*2),"output f16 mutation");
            for(auto* b:{&xf,&xo,&xf16,&xo16,&scratch})b->guards();
        }
        std::printf("{\"kind\":\"closure\",\"status\":\"PASS_NATIVE_DENSE_COMPONENT\",\"CPU_oracle_samples\":%llu,\"full_replay_values\":%llu,\"production_qualified\":false,\"task_quality_measured\":false}\n",(unsigned long long)oracle_words,(unsigned long long)replay_words);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"native_dense_probe: %s\n",e.what());return 1;}
}
