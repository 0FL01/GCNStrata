// Actual Qwen4 K-quant grouped component, unchanged native GGUF weights.
// argv: shard.gguf[,shard...] device iterations capture.bin [capture.bin ...]
// Exact native grouped baseline and capture output; six explicit weight-reuse
// variants, eager/captured parity, guarded scratch and per-phase ABBA timings.
// Component evidence only: this executable does not change engine dispatch.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace {
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what)+": "+cudaGetErrorString(e));
}
struct On {
    int previous = 0;
    explicit On(int d) { ck(cudaGetDevice(&previous),"get device"); if(d!=previous) ck(cudaSetDevice(d),"set device"); }
    ~On() { cudaSetDevice(previous); }
};
template<class T> void read(std::ifstream& f, T* p, size_t n) {
    if (!f.read(reinterpret_cast<char*>(p), n*sizeof(T))) fail("truncated fixture/model");
}
std::string json_string(const std::string& s) {
    std::string r="\"";
    for (unsigned char c:s) {
        if(c=='\\'||c=='\"') {r+='\\';r+=char(c);}
        else if(c<32) {char b[8];std::snprintf(b,sizeof b,"\\u%04x",c);r+=b;}
        else r+=char(c);
    }
    return r+'\"';
}
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v; std::istringstream ss(s); std::string x;
    while(std::getline(ss,x,',')) { if(x.empty()) fail("empty list item"); v.push_back(x); }
    if(v.empty()||s.back()==',') fail("empty list"); return v;
}
int number(const std::string& s,int lo,int hi) {
    char* end=nullptr; long x=std::strtol(s.c_str(),&end,10);
    if(s.empty()||!end||*end||x<lo||x>hi) fail("integer outside range: "+s);
    return int(x);
}
struct Frame {
    std::array<int64_t,17> h{};
    int t=0,n=0,k=0,layer=0;
    std::vector<float> x,w,shared,sg,output;
    std::vector<int32_t> ids,tokens;
    explicit Frame(const char* path) {
        std::ifstream f(path,std::ios::binary); if(!f) fail("cannot open capture");
        char magic[8]; read(f,magic,8); if(std::memcmp(magic,"Q4MOCAP1",8)) fail("capture magic");
        read(f,h.data(),h.size()); t=int(h[5]); n=int(h[6]); k=int(h[7]); layer=int(h[4]);
        if(h[0]!=1||h[5]<1||h[5]>8||h[6]!=2048||h[7]!=8||h[13]!=256||h[14]!=512||
           h[10]<t||h[10]>8||h[2]<0||h[2]>layer||layer>=h[3]||h[3]>40||
           (h[11]!=1&&h[11]!=2)||(h[12]&~int64_t(0x100ff))||(h[12]&255)>=(1<<t)||h[8]<1||h[9]<0||h[16]<1)
            fail("unsupported capture shape/metadata");
        x.resize(t*n);ids.resize(t*k);w.resize(t*k);shared.resize(t*n);sg.resize(t);output.resize(t*n);tokens.resize(t);
        read(f,x.data(),x.size());read(f,ids.data(),ids.size());read(f,w.data(),w.size());
        read(f,shared.data(),shared.size());read(f,sg.data(),sg.size());read(f,output.data(),output.size());read(f,tokens.data(),tokens.size());
        char trailing; if(f.read(&trailing,1)) fail("trailing capture bytes");
        for(const auto* values:{&x,&w,&shared,&sg,&output}) for(float v:*values) if(!std::isfinite(v)) fail("nonfinite fixture");
        for(int token=0;token<t;token++) {
            std::set<int> unique;
            for(int j=0;j<k;j++) {const int e=ids[token*k+j];if(e<0||e>=256||!unique.insert(e).second)fail("invalid route");}
        }
    }
};

// Every allocation has 256-byte guards on both sides; exact input/weight
// readback and scratch snapshots are checked outside timed regions.
struct Buffer {
    int dev=-1; size_t bytes=0; uint8_t* allocation=nullptr; uint8_t* data=nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete; Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if(allocation) {On on(dev);cudaFree(allocation);} }
    void init(int d,size_t n,bool uncached=false) {
        if(allocation||!n) fail("buffer initialization"); dev=d;bytes=n;On on(d);
        if(uncached) ck(hipExtMallocWithFlags((void**)&allocation,n+512,hipDeviceMallocUncached),"uncached allocation");
        else ck(cudaMalloc((void**)&allocation,n+512),"allocation");
        data=allocation+256;
        ck(cudaMemset(allocation,0xa7,n+512),"guard initialization");
    }
    template<class T> T* as() const { return reinterpret_cast<T*>(data); }
    void put(const void* p,size_t n) {if(n!=bytes)fail("upload extent");On on(dev);ck(cudaMemcpy(data,p,n,cudaMemcpyHostToDevice),"upload");}
    template<class T> void put(const std::vector<T>& v) {put(v.data(),v.size()*sizeof(T));}
    std::vector<uint8_t> get() const {On on(dev);std::vector<uint8_t> v(bytes);ck(cudaMemcpy(v.data(),data,bytes,cudaMemcpyDeviceToHost),"readback");return v;}
    void check() const {
        On on(dev); std::array<uint8_t,512> g;
        ck(cudaMemcpy(g.data(),allocation,256,cudaMemcpyDeviceToHost),"front guard");
        ck(cudaMemcpy(g.data()+256,data+bytes,256,cudaMemcpyDeviceToHost),"back guard");
        for(auto c:g) if(c!=0xa7) fail("device canary changed");
    }
    void equal(const void* p,size_t n,const char* what) const {auto v=get();if(n!=v.size()||std::memcmp(p,v.data(),n))fail(std::string("input/weight changed: ")+what);}
};
struct Graph {
    cudaGraphExec_t exec=nullptr;
    int dev=-1;
    ~Graph(){if(exec){On on(dev);cudaGraphExecDestroy(exec);}}
    template<class Fn> void make(int d,cudaStream_t s,Fn&& fn) {
        dev=d;On on(d);ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal),"begin capture");
        fn();cudaGraph_t graph=nullptr;ck(cudaStreamEndCapture(s,&graph),"end capture");
        const auto error=cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0);cudaGraphDestroy(graph);ck(error,"instantiate graph");
    }
};
struct Weights {
    K::NativeExpertLayout layout;
    std::vector<uint8_t> blobs;
    Weights(const std::string& paths,int layer) {
        std::vector<std::unique_ptr<strata::GgufFile>> shards;
        for(const auto& p:split(paths))shards.push_back(std::make_unique<strata::GgufFile>(p));
        const strata::TensorInfo* tensors[3]={};const strata::GgufFile* owners[3]={};
        const char* roles[3]={"gate","up","down"};
        for(const auto& shard:shards) for(const auto& ti:shard->tensors())for(int r=0;r<3;r++)
            if(ti.name=="blk."+std::to_string(layer)+".ffn_"+roles[r]+"_exps.weight") {
                if(tensors[r])fail("duplicate expert tensor");tensors[r]=&ti;owners[r]=shard.get();
            }
        if(!tensors[0]||!tensors[1]||!tensors[2])fail("missing actual layer expert tensor");
        for(int r=0;r<3;r++) {
            const auto& s=tensors[r]->shape;
            if(s.size()!=3||s[0]!=uint64_t(r==2?512:2048)||s[1]!=uint64_t(r==2?2048:512)||s[2]!=256)fail("expert shape mismatch");
        }
        if(tensors[0]->type!=tensors[1]->type)fail("gate/up format mismatch");
        layout=K::native_expert_layout(int(tensors[0]->type),int(tensors[2]->type),2048,512);
        if(!K::native_expert_supported(layout.gu_type,layout.d_type,2048,512)||layout.tail_off)fail("unsupported native expert pair");
        blobs.resize(256*layout.bytes);
        const uint8_t* g=owners[0]->tensor_data(*tensors[0]);
        const uint8_t* u=owners[1]->tensor_data(*tensors[1]);
        const uint8_t* d=owners[2]->tensor_data(*tensors[2]);
        const size_t down=layout.bytes-layout.down_off;
        for(int e=0;e<256;e++) {
            auto* p=blobs.data()+e*layout.bytes;
            std::memcpy(p,g+e*layout.up_off,layout.up_off);
            std::memcpy(p+layout.up_off,u+e*layout.up_off,layout.up_off);
            std::memcpy(p+layout.down_off,d+e*down,down);
        }
    }

};
struct Diff {size_t words=0,nonfinite=0;double max_abs=0;};
Diff compare(const Buffer& b,const std::vector<float>& expected) {
    auto bytes=b.get();if(bytes.size()!=expected.size()*4)fail("comparison extent");Diff d;
    for(size_t i=0;i<expected.size();i++) {
        float x;std::memcpy(&x,bytes.data()+i*4,4);
        d.words+=std::memcmp(&x,&expected[i],4)!=0;
        if(!std::isfinite(x))++d.nonfinite;
        else d.max_abs=std::max(d.max_abs,std::abs(double(x)-expected[i]));
    }
    return d;
}
void require_exact(const Buffer& b,const std::vector<float>& expected,const char* label) {
    const auto d=compare(b,expected);
    std::printf("{\"kind\":\"parity\",\"arm\":%s,\"different_words\":%zu,\"nonfinite\":%zu,\"max_abs\":%.9g}\n",
                json_string(label).c_str(),d.words,d.nonfinite,d.max_abs);
    if(d.words||d.nonfinite)fail(std::string("runtime oracle mismatch: ")+label);
}

struct Shared {
    const Frame& f;int dev;bool profile;
    Buffer x,ids,w,sh,sg,q,stamps;
    cudaStream_t stream=nullptr;
    cudaEvent_t begin=nullptr,end=nullptr,ready=nullptr;
    Shared(const Frame& frame,int d,bool instrument=false):f(frame),dev(d),profile(instrument) {
        On on(d);ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"main stream");
        for(auto* e:{&begin,&end,&ready})ck(cudaEventCreate(e),"event");
        x.init(d,f.x.size()*4);x.put(f.x);ids.init(d,f.ids.size()*4);ids.put(f.ids);
        w.init(d,f.w.size()*4);w.put(f.w);sh.init(d,f.shared.size()*4);sh.put(f.shared);
        sg.init(d,f.sg.size()*4);sg.put(f.sg);q.init(d,size_t(f.t)*f.n/32*36);
        if(profile)stamps.init(d,8*8);
    }
    ~Shared(){On on(dev);if(stream)cudaStreamSynchronize(stream);for(auto e:{begin,end,ready})if(e)cudaEventDestroy(e);if(stream)cudaStreamDestroy(stream);}
    void stamp(int i){if(profile)K::gpu_stamp(stamps.as<unsigned long long>(),i,stream);}
    void quantize(){K::quantize_q8_1_rows(x.as<float>(),f.t,f.n,q.data,stream);}
    void combine(const Buffer& parts,Buffer& out) {
        const unsigned mask=unsigned(f.h[12])&255u;const bool resident=(f.h[12]&(1<<16))!=0;
        if(mask==0) {
            if(resident)K::native_moe_combine_multi(parts.as<float>(),w.as<float>(),sh.as<float>(),out.as<float>(),f.n,f.k,f.t,stream);
            else K::native_moe_combine_multi_hits(parts.as<float>(),w.as<float>(),sh.as<float>(),out.as<float>(),f.n,f.k,f.t,stream);
        } else if(mask==unsigned((1<<f.t)-1)) {
            K::native_moe_combine_multi_hits_gated(parts.as<float>(),w.as<float>(),sh.as<float>(),sg.as<float>(),out.as<float>(),f.n,f.k,f.t,stream);
        } else for(int t=0;t<f.t;t++) {
            const auto* p=parts.as<float>()+size_t(t)*f.k*f.n;
            if(mask&(1u<<t))K::native_moe_combine_multi_hits_gated(p,w.as<float>()+t*f.k,sh.as<float>()+t*f.n,sg.as<float>()+t,out.as<float>()+t*f.n,f.n,f.k,1,stream);
            else if(resident)K::native_moe_combine_multi(p,w.as<float>()+t*f.k,sh.as<float>()+t*f.n,out.as<float>()+t*f.n,f.n,f.k,1,stream);
            else K::native_moe_combine_multi_hits(p,w.as<float>()+t*f.k,sh.as<float>()+t*f.n,out.as<float>()+t*f.n,f.n,f.k,1,stream);
        }
    }
    void integrity(){x.equal(f.x.data(),f.x.size()*4,"X");ids.equal(f.ids.data(),f.ids.size()*4,"ids");w.equal(f.w.data(),f.w.size()*4,"weights");sh.equal(f.shared.data(),f.shared.size()*4,"shared");sg.equal(f.sg.data(),f.sg.size()*4,"shared_gate");for(auto* b:{&x,&ids,&w,&sh,&sg,&q})b->check();}
};

size_t checked_bytes = 0;
void exact(const Buffer& actual, const std::vector<uint8_t>& expected, const char* what) {
    const auto bytes = actual.get();
    if (bytes.size() != expected.size()) fail(std::string("extent differs: ")+what);
    size_t different = 0, first = bytes.size();
    for (size_t i=0;i<bytes.size();++i) if (bytes[i]!=expected[i]) { ++different; first=std::min(first,i); }
    if (different) {
        std::fprintf(stderr,"FAIL %s: %zu different bytes; first=%zu expected=%u actual=%u\n",
                     what,different,first,unsigned(expected[first]),unsigned(bytes[first]));
        fail(std::string("full-byte parity: ")+what);
    }
    checked_bytes += bytes.size();
    actual.check();
}
void finite_prefix(const std::vector<uint8_t>& bytes,size_t n,const char* what) {
    if(n>bytes.size() || n%4)fail("finite extent");
    for(size_t i=0;i<n;i+=4) {float v;std::memcpy(&v,bytes.data()+i,4);if(!std::isfinite(v))fail(std::string("nonfinite: ")+what);}
}
struct Output {
    Buffer scratch,parts,out;
    Output(Shared& c) {
        scratch.init(c.dev,K::native_expert_scratch_bytes(c.f.t*c.f.k,512));
        parts.init(c.dev,size_t(c.f.t)*c.f.k*c.f.n*4);
        out.init(c.dev,c.f.output.size()*4);
    }
    void poison(cudaStream_t s) {
        for(auto* b:{&scratch,&parts,&out})ck(cudaMemsetAsync(b->data,0xcd,b->bytes,s),"poison outputs");
    }
    void guards(){for(auto* b:{&scratch,&parts,&out})b->check();}
};
struct Fixture {
    Shared& c; const Weights& weights; const Buffer& bank;
    Buffer plan,res,error;
    int cap,ptr_off;
    Fixture(Shared& common,const Weights& ws,const Buffer& native_bank):c(common),weights(ws),bank(native_bank),
        cap(common.f.t*common.f.k),ptr_off(((4+(cap+1)+2*cap)+1)&~1) {
        plan.init(c.dev,size_t(ptr_off+5*cap+16)*4);res.init(c.dev,256*4);error.init(c.dev,4);
        std::vector<int32_t> identity(256);for(int i=0;i<256;i++)identity[i]=i;res.put(identity);
        const uint32_t zero=0;error.put(&zero,4);
        prepare();ck(cudaStreamSynchronize(c.stream),"fixture setup");integrity();
    }
    void prepare() {
        c.quantize();
        K::resident_plan(c.ids.as<int32_t>(),cap,c.f.k,res.as<int32_t>(),256,bank.data,nullptr,
                         weights.layout.bytes,plan.as<int32_t>(),cap,nullptr,0,c.stream,error.as<uint32_t>());
    }
    void run(Output& out,const K::Qwen4KquantReuse* variant,int phase) {
        const int32_t* p=plan.as<int32_t>();
        if(variant) {
            if(!K::native_qwen4_kquant_grouped(weights.layout,
                reinterpret_cast<const unsigned long long*>(p+ptr_off),p+4,p,p+4+cap+1,p+4+cap+1+cap,
                cap,cap,c.q.data,out.scratch.data,out.parts.as<float>(),c.stream,*variant,phase))fail("explicit Kquant admission");
        } else {
            K::native_expert_set_mode(-1,phase);
            K::native_expert_grouped(weights.layout,reinterpret_cast<const unsigned long long*>(p+ptr_off),p+4,p,
                p+4+cap+1,p+4+cap+1+cap,cap,cap,c.q.data,out.scratch.data,out.parts.as<float>(),c.stream);
            K::native_expert_set_mode(-1,0);
        }
        if(phase==0)c.combine(out.parts,out.out);
        ck(cudaGetLastError(),"component launch");
    }
    void integrity() {
        const auto e=error.get();for(auto b:e)if(b)fail("resident plan error");
        const auto raw=plan.get();std::vector<int32_t> p(raw.size()/4);std::memcpy(p.data(),raw.data(),raw.size());
        if(p[0]<1||p[0]>cap)fail("resident group count");
        std::vector<int> seen(cap,0);
        for(int g=0;g<p[0];g++) {
            const int begin=p[4+g],end=p[4+g+1];
            if(begin<0||begin>=end||end>cap||(g==0&&begin!=0)||(g==p[0]-1&&end!=cap))fail("resident group bounds");
            unsigned long long address=0;std::memcpy(&address,raw.data()+4*ptr_off+8*g,8);
            int expert=-1;
            for(int j=begin;j<end;j++) {
                const int dst=p[4+cap+1+j],tok=p[4+cap+1+cap+j];
                if(dst<0||dst>=cap||tok!=dst/c.f.k||seen[dst]++)fail("resident route slot mapping");
                if(expert<0)expert=c.f.ids[dst];else if(c.f.ids[dst]!=expert)fail("mixed expert group");
            }
            if(address!=(unsigned long long)(bank.data+size_t(expert)*weights.layout.bytes))fail("resident weight pointer");
        }
        for(auto n:seen)if(n!=1)fail("resident route coverage");
        for(auto* b:{&plan,&res,&error})b->check();
    }
};
double time_graph(Graph& graph,Shared& common,int iterations) {
    ck(cudaGraphLaunch(graph.exec,common.stream),"warm graph");
    ck(cudaEventRecord(common.begin,common.stream),"begin timing");
    for(int i=0;i<iterations;i++)ck(cudaGraphLaunch(graph.exec,common.stream),"timed graph");
    ck(cudaEventRecord(common.end,common.stream),"end timing");
    ck(cudaEventSynchronize(common.end),"timing join");
    float ms=0;ck(cudaEventElapsedTime(&ms,common.begin,common.end),"elapsed graph");
    return double(ms)/iterations;
}

void probe(const Frame& frame,const Weights& weights,const Buffer& bank,int dev,int iterations,const char* path) {
    Shared c(frame,dev);Fixture fixture(c,weights,bank);Output baseline(c);
    fixture.run(baseline,nullptr,0);ck(cudaStreamSynchronize(c.stream),"baseline join");
    require_exact(baseline.out,frame.output,"native baseline versus actual capture");
    const auto scratch=baseline.scratch.get(),parts=baseline.parts.get(),output=baseline.out.get(),quantized=c.q.get();
    finite_prefix(scratch,size_t(frame.t)*frame.k*512*4*3,"native gate/up/SwiGLU");
    finite_prefix(parts,parts.size(),"native per-expert contributions");
    baseline.guards();
    Graph reference[3];
    for(int phase=0;phase<3;phase++)reference[phase].make(dev,c.stream,[&] {
        if(phase==0)fixture.prepare();fixture.run(baseline,nullptr,phase);
    });
    const auto compare_all=[&](Output& x) {
        exact(x.scratch,scratch,"gate/up/SwiGLU/q8 scratch");exact(x.parts,parts,"canonical top-k contributions");
        exact(x.out,output,"ordered combine");exact(c.q,quantized,"activation quantization");
    };
    for(int rows:{1,2,4})for(bool lds:{false,true}) {
        K::Qwen4KquantReuse variant{rows,rows,lds,lds};Output candidate(c);
        fixture.run(candidate,&variant,0);ck(cudaStreamSynchronize(c.stream),"candidate eager join");compare_all(candidate);
        Graph graphs[3];
        for(int phase=0;phase<3;phase++)graphs[phase].make(dev,c.stream,[&] {
            if(phase==0)fixture.prepare();fixture.run(candidate,&variant,phase);
        });
        // Poisoning after capture rejects a stale/eager-copy graph that never writes its outputs.
        candidate.poison(c.stream);
        for(int i=0;i<4;i++)ck(cudaGraphLaunch(graphs[0].exec,c.stream),"captured parity replay");
        ck(cudaStreamSynchronize(c.stream),"captured parity join");compare_all(candidate);
        for(int phase=0;phase<3;phase++) {
            const double a0=time_graph(reference[phase],c,iterations),b0=time_graph(graphs[phase],c,iterations);
            const double b1=time_graph(graphs[phase],c,iterations),a1=time_graph(reference[phase],c,iterations);
            compare_all(candidate);compare_all(baseline);fixture.integrity();
            std::printf("{\"kind\":\"timing\",\"path\":%s,\"layer\":%d,\"T\":%d,\"gu_type\":%d,\"down_type\":%d,\"rows\":%d,\"lds\":%s,\"phase\":%d,\"iterations\":%d,\"abba_ms\":[%.9g,%.9g,%.9g,%.9g],\"ratio\":%.9g}\n",
                json_string(path).c_str(),frame.layer,frame.t,weights.layout.gu_type,weights.layout.d_type,rows,lds?"true":"false",phase,iterations,
                a0,b0,b1,a1,(a0+a1)/(b0+b1));
            std::fflush(stdout);
        }
        candidate.guards();
    }
    c.integrity();fixture.integrity();baseline.guards();
    std::printf("{\"kind\":\"case_pass\",\"layer\":%d,\"T\":%d,\"window\":%lld,\"checked_bytes_cumulative\":%zu}\n",
                frame.layer,frame.t,(long long)frame.h[8],checked_bytes);
    std::fflush(stdout);
}
} // namespace

int main(int argc,char** argv) try {
    if(argc<5)fail("usage: qwen4_decode_kquant_reuse_probe SHARDS DEVICE ITERATIONS CAPTURE [CAPTURE ...]");
    // The reference is exactly the selected default path. Process-start knobs
    // are rejected because several existing native functions cache them statically.
    for(const char* name:{"STRATA_EXPERT_V2","STRATA_EXPERT_V2K","STRATA_GROUPED_V1","STRATA_EXP_MODE",
                         "STRATA_EXPDEC","STRATA_HIP_SWIGLU_FUSED","STRATA_OLD_KERNELS","STRATA_NO_SUB16_GU","STRATA_TSUM"})
        if(std::getenv(name))fail(std::string("reference kernel override present: ")+name);
    const int dev=number(argv[2],0,3),iterations=number(argv[3],1,1000);
    ck(cudaSetDevice(dev),"set selected device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev),"device properties");
    if(std::string(prop.gcnArchName).find("gfx906")!=0)fail("requires gfx906");
    std::map<int,std::vector<std::pair<std::string,std::unique_ptr<Frame>>>> by_layer;
    for(int i=4;i<argc;i++) {auto frame=std::make_unique<Frame>(argv[i]);const int layer=frame->layer;by_layer[layer].emplace_back(argv[i],std::move(frame));}
    size_t cases=0,skipped=0;
    for(const auto& [layer,frames]:by_layer) {
        Weights weights(argv[1],layer);
        const auto& layout=weights.layout;
        if((layout.gu_type!=12&&layout.gu_type!=13)||(layout.d_type!=13&&layout.d_type!=14)) {
            std::printf("{\"kind\":\"unsupported_native_pair\",\"layer\":%d,\"gu_type\":%d,\"down_type\":%d,\"frames\":%zu}\n",
                        layer,layout.gu_type,layout.d_type,frames.size());skipped+=frames.size();continue;
        }
        Buffer bank;bank.init(dev,weights.blobs.size());bank.put(weights.blobs);
        for(const auto& [path,frame]:frames) {probe(*frame,weights,bank,dev,iterations,path.c_str());++cases;}
        bank.equal(weights.blobs.data(),weights.blobs.size(),"shared native bank");bank.check();
    }
    if(!cases)fail("no admitted actual K-quant fixture");
    std::printf("{\"status\":\"PASS_KQUANT_COMPONENT\",\"cases\":%zu,\"skipped_unsupported\":%zu,\"variants\":6,\"checked_bytes\":%zu,\"scope\":\"actual native weights/routes; eager and captured full-byte parity; component timing only\"}\n",cases,skipped,checked_bytes);
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;
}
