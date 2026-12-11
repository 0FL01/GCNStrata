// Actual Qwen4 Q8 row arithmetic/stride oracle. This is a component test, not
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

int main(int argc,char** argv) {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    try {
        if(argc<4||argc>5) {std::fprintf(stderr,"usage: q8_rows_probe shard.gguf[,shard...] capture.bin device [iterations=30]\n");return 2;}
        const int device=number(argv[3],0,31),iterations=argc==5?number(argv[4],1,1000):30;
        ck(cudaSetDevice(device),"device"); cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"properties");
        if(prop.warpSize!=64||std::strncmp(prop.gcnArchName,"gfx906",6))fail("wave64 gfx906 required");
        const strata::GgufModel model(split(argv[1])); const Frame frame(argv[2]); const int layer=int(frame.h[4]);
        const bool qsa=layer%4==3;
        std::vector<std::string> roles=qsa?std::vector<std::string>{"attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight"}:
                                                    std::vector<std::string>{"attn_qkv.weight","attn_gate.weight","ssm_out.weight"};
        for(const char* role:{"ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight"})roles.emplace_back(role);
        std::vector<std::string> names;for(const auto& role:roles)names.push_back("blk."+std::to_string(layer)+"."+role);names.push_back("output.weight");
        std::printf("{\"kind\":\"identity\",\"scope\":\"actual Q8 weights; actual MoE X tiled/subselected, component oracle only\",\"device\":%d,\"capture_layer\":%d,\"capture_T\":%lld,\"position\":%lld,\"iterations\":%d}\n",device,layer,(long long)frame.h[5],(long long)frame.h[9],iterations);
        uint64_t cases=0,words=0;
        for(const auto& name:names) {
            size_t shard=0;const auto* tensor=model.find(name,&shard);
            if(!tensor||tensor->type!=8||tensor->shape.size()!=2)fail("missing Q8 matrix: "+name);
            const int input=int(tensor->shape[0]),rows=int(tensor->shape[1]),ldy=rows+37;
            if((input!=512&&input!=2048&&input!=4096)||rows<256||rows%4)fail("unexpected actual Qwen4 dense geometry");
            const size_t row_bytes=size_t(input/32)*34,weight_bytes=row_bytes*rows;
            const auto& gguf=model.shard(shard);
            if(tensor->offset>gguf.file_size()-gguf.data_start()||weight_bytes>gguf.file_size()-gguf.data_start()-tensor->offset)fail("truncated weights");
            const auto* source=gguf.tensor_data(*tensor);
            Buffer weights(weight_bytes),x(size_t(8)*input*4),q(K::native_q8_1_bytes(input,8));
            Buffer reference(size_t(8)*rows*4),strided(size_t(8)*ldy*4);
            weights.put(source,weight_bytes);
            std::vector<float> input_host(size_t(8)*input);
            for(int t=0;t<8;++t)for(int c=0;c<input;++c) input_host[size_t(t)*input+c]=frame.x[size_t(t%frame.h[5])*2048+c%2048];
            x.put(input_host.data(),input_host.size()*4); Stream stream;
            // Deliberately uneven shards exercise first-row offsets, one-row
            // launches, non-multiple-of-four tails and padded leading strides.
            const int boundaries[5]={0,1,rows/4+4,3*rows/4+3,rows};
            for(int T:{8,1,4,2,7,3,6,5,1,8}) {
                const auto before=strided.get();
                K::native_quantize_q8_1(x.as<float>(),q.data,input,T,stream.s);
                K::native_mmvq(8,weights.data,q.data,reference.as<float>(),input,rows,T,stream.s);
                for(int part=0;part<4;++part) {
                    const int first=boundaries[part],count=boundaries[part+1]-first;
                    if(!K::native_qwen4_q8_rows(weights.data+size_t(first)*row_bytes,q.data,strided.as<float>()+first,
                                               input,count,ldy,T,stream.s))fail("exact Q8 rows rejected supported shape");
                }
                ck(cudaGetLastError(),"row launches");ck(cudaStreamSynchronize(stream.s),"row completion");
                const auto expected=reference.get(),actual=strided.get();
                for(int t=0;t<T;++t) {
                    if(std::memcmp(expected.data()+size_t(t)*rows*4,actual.data()+size_t(t)*ldy*4,size_t(rows)*4))fail("Q8 row arithmetic/stride mismatch: "+name);
                    for(int r=0;r<rows;++r){float v;std::memcpy(&v,actual.data()+(size_t(t)*ldy+r)*4,4);if(!std::isfinite(v))fail("nonfinite row result");}
                    if(std::memcmp(before.data()+(size_t(t)*ldy+rows)*4,actual.data()+(size_t(t)*ldy+rows)*4,37*4))fail("leading-dimension padding changed");
                }
                if(std::memcmp(before.data()+size_t(T)*ldy*4,actual.data()+size_t(T)*ldy*4,size_t(8-T)*ldy*4))fail("inactive max-T output tail changed");
                ++cases; words+=uint64_t(T)*rows;
                if(T==1||T==2||T==4||T==8) {
                    const double full=stream.time([&]{K::native_mmvq(8,weights.data,q.data,reference.as<float>(),input,rows,T,stream.s);},iterations);
                    const double quarter=stream.time([&]{if(!K::native_qwen4_q8_rows(weights.data,q.data,strided.as<float>(),input,rows/4,ldy,T,stream.s))fail("quarter rejected");},iterations);
                    std::printf("{\"kind\":\"component_timing\",\"name\":\"%s\",\"K\":%d,\"M\":%d,\"T\":%d,\"weight_bytes\":%zu,\"full_us\":%.6f,\"quarter_compute_only_us\":%.6f,\"scope\":\"warm repeated kernel; excludes all peer transport\"}\n",name.c_str(),input,rows,T,weight_bytes,full,quarter);
                }
            }
            const auto after=weights.get();if(std::memcmp(after.data(),source,weight_bytes))fail("weights changed");
            const auto x_after=x.get();if(std::memcmp(x_after.data(),input_host.data(),x_after.size()))fail("input changed");
            for(const auto* b:{&weights,&x,&q,&reference,&strided})b->guards();
            std::printf("{\"kind\":\"matrix_parity\",\"name\":\"%s\",\"status\":\"PASS\",\"odd_row_partitions\":true,\"padding_words\":37,\"changing_T\":true}\n",name.c_str());
        }
        std::printf("{\"kind\":\"closure\",\"status\":\"PASS\",\"cases\":%llu,\"fullword_comparisons\":%llu}\n",(unsigned long long)cases,(unsigned long long)words);
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"qwen4_q8_rows_probe: %s\n",e.what());return 1;}
}
