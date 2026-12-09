// Explicit Qwen4 Q8 row-reuse/LDS component experiment. This is a component test, not
// a runtime attention oracle or TG benchmark: X is actual captured MoE X,
// truncated/tiled across K and cycled across T when necessary.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace {
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
void ck(cudaError_t e,const char* op) { if (e!=cudaSuccess) fail(std::string(op)+": "+cudaGetErrorString(e)); }
int number(const char* s,int lo,int hi) { char* e=nullptr; const long v=std::strtol(s,&e,10); if (!s[0]||!e||*e||v<lo||v>hi) fail("invalid integer"); return int(v); }
std::vector<std::string> split(const std::string& s) { std::vector<std::string> r; std::istringstream in(s); std::string v; while(std::getline(in,v,',')) { if(v.empty()) fail("empty shard"); r.push_back(v); } if(r.empty()||s.back()==',')fail("empty shard list"); return r; }
struct Buffer {
    uint8_t* allocation=nullptr; uint8_t* data=nullptr; size_t bytes=0;
    explicit Buffer(size_t n):bytes(n) { ck(cudaMalloc((void**)&allocation,n+512),"allocate"); data=allocation+256; ck(cudaMemset(allocation,0xa7,n+512),"guard fill"); }
    ~Buffer() { if(allocation) (void)cudaFree(allocation); }
    Buffer(const Buffer&)=delete;
    template<class T> T* as() const { return reinterpret_cast<T*>(data); }
    void put(const void* x,size_t n) { if(n!=bytes)fail("put extent"); ck(cudaMemcpy(data,x,n,cudaMemcpyHostToDevice),"upload"); }
    std::vector<uint8_t> get() const { std::vector<uint8_t> r(bytes); ck(cudaMemcpy(r.data(),data,bytes,cudaMemcpyDeviceToHost),"download"); return r; }
    void guards() const {
        std::array<uint8_t,512> g{}; ck(cudaMemcpy(g.data(),allocation,256,cudaMemcpyDeviceToHost),"front canary");
        ck(cudaMemcpy(g.data()+256,data+bytes,256,cudaMemcpyDeviceToHost),"back canary");
        for(auto b:g) if(b!=0xa7) fail("canary overwritten");
    }
};
struct Frame {
    std::array<int64_t,17> h{}; std::vector<float> x;
    explicit Frame(const char* path) {
        std::ifstream f(path,std::ios::binary); char magic[8]{};
        if(!f.read(magic,8)||std::memcmp(magic,"Q4MOCAP1",8)||!f.read(reinterpret_cast<char*>(h.data()),sizeof(h)))fail("capture header");
        if(h[0]!=1||h[4]<0||h[4]>=40||h[5]<1||h[5]>8||h[6]!=2048||h[7]!=8||h[16]<1)fail("capture metadata");
        x.resize(size_t(h[5])*2048);
        if(!f.read(reinterpret_cast<char*>(x.data()),x.size()*4))fail("capture X extent");
        for(float v:x)if(!std::isfinite(v))fail("nonfinite captured X");
    }
};
struct Stream {
    cudaStream_t s=nullptr; cudaEvent_t a=nullptr,b=nullptr;
    Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");ck(cudaEventCreate(&a),"begin event");ck(cudaEventCreate(&b),"end event");}
    ~Stream(){if(s)(void)cudaStreamSynchronize(s);if(a)(void)cudaEventDestroy(a);if(b)(void)cudaEventDestroy(b);if(s)(void)cudaStreamDestroy(s);}
    template<class F> double time(F&& f,int iterations) {
        f(); ck(cudaEventRecord(a,s),"begin");for(int i=0;i<iterations;++i)f();ck(cudaEventRecord(b,s),"end");
        ck(cudaEventSynchronize(b),"elapsed sync");float ms=0;ck(cudaEventElapsedTime(&ms,a,b),"elapsed");return 1000.*ms/iterations;
    }
};
}


namespace {
struct Graph {
    cudaGraph_t graph=nullptr; cudaGraphExec_t exec=nullptr; cudaStream_t stream=nullptr; int nodes;
    template<class F> Graph(cudaStream_t s,int n,F&& f):stream(s),nodes(n) {
        ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal),"capture begin");
        for(int i=0;i<n;++i)f();
        ck(cudaStreamEndCapture(s,&graph),"capture end");
        ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate");
    }
    ~Graph(){if(exec)(void)cudaGraphExecDestroy(exec);if(graph)(void)cudaGraphDestroy(graph);}
    void run(){ck(cudaGraphLaunch(exec,stream),"graph launch");}
    double time(Stream& s){ck(cudaEventRecord(s.a,s.s),"start");run();ck(cudaEventRecord(s.b,s.s),"end");ck(cudaEventSynchronize(s.b),"event sync");float ms;ck(cudaEventElapsedTime(&ms,s.a,s.b),"elapsed");return 1000.*ms/nodes;}
};
double median(std::vector<double> x){std::sort(x.begin(),x.end());return (x[1]+x[2])/2.;}
}
int main(int argc,char** argv){
    std::setvbuf(stdout,nullptr,_IONBF,0);
    try {
        if(argc<4||argc>5){std::fprintf(stderr,"usage: q8_variant_probe shards capture device [nodes=16]\n");return 2;}
        const int device=number(argv[3],0,3),nodes=argc==5?number(argv[4],1,64):16;
        ck(cudaSetDevice(device),"device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"properties");
        if(prop.warpSize!=64||std::strncmp(prop.gcnArchName,"gfx906",6))fail("wave64 gfx906 required");
        const strata::GgufModel model(split(argv[1]));const Frame frame(argv[2]);const int layer=int(frame.h[4]);
        std::vector<std::string> roles=layer%4==3?std::vector<std::string>{"attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight"}:
          std::vector<std::string>{"attn_qkv.weight","attn_gate.weight","ssm_out.weight"};
        for(const char* x:{"ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight"})roles.emplace_back(x);
        std::vector<std::string> names;for(auto& x:roles)names.push_back("blk."+std::to_string(layer)+"."+x);names.push_back("output.weight");
        uint64_t cases=0,words=0;
        std::printf("{\"kind\":\"identity\",\"device\":%d,\"layer\":%d,\"graph_nodes\":%d,\"scope\":\"Actual Q8 weights; captured MoE X tiled across K/T; warm graph component experiment, no TG claim\"}\n",device,layer,nodes);
        for(const auto& name:names){
            size_t shard=0;const auto* tensor=model.find(name,&shard);
            if(!tensor||tensor->type!=8||tensor->shape.size()!=2)fail("missing Q8 matrix: "+name);
            const int k=int(tensor->shape[0]),m=int(tensor->shape[1]),ldy=m+37;
            if((k!=512&&k!=2048&&k!=4096)||m<256||m%4)fail("unexpected Qwen4 geometry");
            const size_t row_bytes=size_t(k/32)*34,weight_bytes=row_bytes*m;
            const auto& gguf=model.shard(shard);
            if(tensor->offset>gguf.file_size()-gguf.data_start()||weight_bytes>gguf.file_size()-gguf.data_start()-tensor->offset)fail("weight extent");
            const auto* source=gguf.tensor_data(*tensor);
            Buffer w(weight_bytes),x(size_t(8)*k*4),q(K::native_q8_1_bytes(k,8)),truth(size_t(8)*m*4),actual(size_t(8)*ldy*4);
            w.put(source,weight_bytes);std::vector<float> hx(size_t(8)*k);
            for(int t=0;t<8;++t)for(int c=0;c<k;++c)hx[size_t(t)*k+c]=frame.x[size_t(t%frame.h[5])*2048+c%2048];
            x.put(hx.data(),hx.size()*4);Stream stream;
            const int cuts[5]={0,1,m/4+4,3*m/4+3,m};
            for(int T:{8,1,4,2,7,3,6,5}){
                K::native_quantize_q8_1(x.as<float>(),q.data,k,T,stream.s);
                K::native_mmvq(8,w.data,q.data,truth.as<float>(),k,m,T,stream.s);
                ck(cudaStreamSynchronize(stream.s),"truth");const auto expected=truth.get();
                for(int R:{1,2,4})for(bool lds:{false,true}){
                    const auto before=actual.get();
                    for(int part=0;part<4;++part){
                        const int first=cuts[part],count=cuts[part+1]-first;
                        if(!K::native_qwen4_q8_rows_variant(w.data+size_t(first)*row_bytes,q.data,actual.as<float>()+first,k,count,ldy,T,R,lds,stream.s))fail("variant rejected");
                    }
                    ck(cudaStreamSynchronize(stream.s),"variant completion");const auto observed=actual.get();
                    for(int t=0;t<T;++t){
                        if(std::memcmp(expected.data()+size_t(t)*m*4,observed.data()+size_t(t)*ldy*4,size_t(m)*4))fail("variant fullword mismatch: "+name+" T"+std::to_string(T)+" R"+std::to_string(R)+" LDS"+std::to_string(lds));
                        if(std::memcmp(before.data()+(size_t(t)*ldy+m)*4,observed.data()+(size_t(t)*ldy+m)*4,37*4))fail("padding changed");
                    }
                    if(std::memcmp(before.data()+size_t(T)*ldy*4,observed.data()+size_t(T)*ldy*4,size_t(8-T)*ldy*4))fail("inactive tail changed");
                    ++cases;words+=uint64_t(T)*m;
                    // Adaptive verification also chooses T3/5/6/7. Their costs
                    // matter when a faster even width changes the depth policy.
                    {
                        Graph baseline(stream.s,nodes,[&]{K::native_mmvq(8,w.data,q.data,truth.as<float>(),k,m,T,stream.s);});
                        Graph candidate(stream.s,nodes,[&]{if(!K::native_qwen4_q8_rows_variant(w.data,q.data,actual.as<float>(),k,m,ldy,T,R,lds,stream.s))fail("graph variant rejected");});
                        baseline.run();candidate.run();ck(cudaStreamSynchronize(stream.s),"warm graphs");
                        std::vector<double> a,b;
                        for(int repeat=0;repeat<2;++repeat){a.push_back(baseline.time(stream));b.push_back(candidate.time(stream));b.push_back(candidate.time(stream));a.push_back(baseline.time(stream));}
                        const auto after=actual.get();
                        for(int t=0;t<T;++t){
                            if(std::memcmp(expected.data()+size_t(t)*m*4,after.data()+size_t(t)*ldy*4,size_t(m)*4))fail("graph replay changed arithmetic");
                            if(std::memcmp(observed.data()+(size_t(t)*ldy+m)*4,after.data()+(size_t(t)*ldy+m)*4,37*4))fail("graph replay changed padding");
                        }
                        if(std::memcmp(observed.data()+size_t(T)*ldy*4,after.data()+size_t(T)*ldy*4,size_t(8-T)*ldy*4))fail("graph replay changed inactive tail");
                        std::printf("{\"kind\":\"timing\",\"name\":\"%s\",\"K\":%d,\"M\":%d,\"T\":%d,\"R\":%d,\"LDS\":%d,\"baseline_us\":%.6f,\"candidate_us\":%.6f,\"ratio\":%.6f,\"ABBA_repeats\":2}\n",name.c_str(),k,m,T,R,int(lds),median(a),median(b),median(a)/median(b));
                    }
                }
            }
            if(std::memcmp(w.get().data(),source,weight_bytes))fail("weight mutation");
            if(std::memcmp(x.get().data(),hx.data(),hx.size()*4))fail("input mutation");
            for(const auto* v:{&w,&x,&q,&truth,&actual})v->guards();
            std::printf("{\"kind\":\"matrix\",\"name\":\"%s\",\"status\":\"PASS\"}\n",name.c_str());
        }
        std::printf("{\"kind\":\"closure\",\"status\":\"PASS\",\"cases\":%llu,\"fullword_comparisons\":%llu}\n",(unsigned long long)cases,(unsigned long long)words);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"q8_variant_probe: %s\n",e.what());return 1;}
}
