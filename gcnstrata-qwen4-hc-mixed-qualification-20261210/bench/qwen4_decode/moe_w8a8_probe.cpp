// Isolated actual-frame W8A8 routed-expert discriminator. Ordinary runtime unchanged.
// Compare original GGUF blocks with CPU-reference Q8_0 conversion using the same
// native grouped A8/SwiGLU/down/combine path. Independent FP64 integer-block dot
// checks validate Q8 gate/up and down against actual native Q8_1 activations.
// Old-target output error is reported separately from this numerical oracle.
// argv: DEVICE ITERATIONS NEW_OUTPUT_DIR ORIGINAL_BANK CAPTURE [BANK CAPTURE ...]
#include "ggml.h"
#include <filesystem>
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
    int layer = -1;
    std::vector<uint8_t> blobs;
    std::vector<int32_t> ids, slots;
    explicit Weights(const std::string& path) : slots(256,-1) {
        std::ifstream f(path,std::ios::binary);if(!f)fail("cannot open bounded native bank");
        char magic[8];read(f,magic,8);if(std::memcmp(magic,"Q4W8PK01",8))fail("native bank magic");
        std::array<uint64_t,8> h{};read(f,h.data(),h.size());
        if(h[0]!=1||h[1]>=40||h[4]!=2048||h[5]!=512||h[6]<1||h[6]>64||
           (h[2]!=12&&h[2]!=13&&h[2]!=23)||(h[3]!=13&&h[3]!=14))fail("native bank admission");
        layer=int(h[1]);layout=K::native_expert_layout(int(h[2]),int(h[3]),2048,512);
        if(layout.bytes!=h[7]||layout.tail_off||!K::native_expert_supported(layout.gu_type,layout.d_type,2048,512))fail("native bank layout");
        ids.resize(size_t(h[6]));read(f,ids.data(),ids.size());
        for(size_t j=0;j<ids.size();++j){int e=ids[j];if(e<0||e>=256||(j&&e<=ids[j-1]))fail("bank expert ordering");slots[e]=int(j);}
        blobs.resize(ids.size()*layout.bytes);read(f,blobs.data(),blobs.size());
        char extra;if(f.read(&extra,1))fail("bank trailing bytes");
    }
    Weights(const Weights& source,bool convert) : layer(source.layer),ids(source.ids),slots(source.slots) {
        if(!convert)fail("conversion constructor");
        layout=K::native_expert_layout(8,8,2048,512);
        if(!K::native_expert_supported(8,8,2048,512)||layout.bytes!=3342336)fail("Q8 native layout");
        blobs.resize(ids.size()*layout.bytes);
        std::vector<float> decoded(2048),reconstructed(2048);
        double error[3]{},norm[3]{};size_t elements[3]{};
        for(size_t e=0;e<ids.size();++e)for(int role=0;role<3;++role){
            int cols=role==2?512:2048,rows=role==2?2048:512;
            int type=role==2?source.layout.d_type:source.layout.gu_type;
            size_t sr=role==2?source.layout.d_row:source.layout.gu_row,dr=role==2?layout.d_row:layout.gu_row;
            size_t so=role==0?0:role==1?source.layout.up_off:source.layout.down_off;
            size_t dest=role==0?0:role==1?layout.up_off:layout.down_off;
            const auto* old=ggml_get_type_traits(static_cast<ggml_type>(type));
            const auto* q8=ggml_get_type_traits(GGML_TYPE_Q8_0);
            if(!old||!old->to_float||!q8||!q8->from_float_ref||!q8->to_float)fail("CPU converter unavailable");
            for(int row=0;row<rows;++row){
                old->to_float(source.blobs.data()+e*source.layout.bytes+so+row*sr,decoded.data(),cols);
                for(int k=0;k<cols;++k)if(!std::isfinite(decoded[k]))fail("nonfinite decoded native weight");
                auto* out=blobs.data()+e*layout.bytes+dest+row*dr;
                q8->from_float_ref(decoded.data(),out,cols);q8->to_float(out,reconstructed.data(),cols);
                for(int k=0;k<cols;++k){double a=decoded[k],b=reconstructed[k];if(!std::isfinite(b))fail("nonfinite Q8 weight");error[role]+=(a-b)*(a-b);norm[role]+=a*a;++elements[role];}
            }
        }
        std::printf("{\"kind\":\"conversion\",\"layer\":%d,\"experts\":%zu,\"original_bytes\":%zu,\"q8_bytes\":%zu,\"weight_nrmse\":[%.12g,%.12g,%.12g],\"weight_elements_each\":%zu,\"format\":\"native_Q8_0_W8A8\"}\n",layer,ids.size(),source.blobs.size(),blobs.size(),std::sqrt(error[0]/norm[0]),std::sqrt(error[1]/norm[1]),std::sqrt(error[2]/norm[2]),elements[0]);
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
        res.put(weights.slots);
        for(int e:c.f.ids)if(weights.slots[e]<0)fail("capture references missing expert");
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
            if(address!=(unsigned long long)(bank.data+size_t(weights.slots[expert])*weights.layout.bytes))fail("resident weight pointer");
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

std::vector<float> floats(const std::vector<uint8_t>& raw,size_t offset,size_t count) {
    if(offset+count*4>raw.size())fail("float view extent");
    std::vector<float> out(count);std::memcpy(out.data(),raw.data()+offset,count*4);
    for(float v:out)if(!std::isfinite(v))fail("nonfinite numerical output");
    return out;
}
struct Error {double nrmse=0,cosine=1,max_abs=0,max_abs_over_rms=0;};
Error error(const std::vector<float>& actual,const std::vector<float>& expected) {
    if(actual.size()!=expected.size()||actual.empty())fail("error comparison extent");
    double e2=0,r2=0,a2=0,dot=0;Error out;
    for(size_t i=0;i<actual.size();++i){
        double a=actual[i],r=expected[i];if(!std::isfinite(a)||!std::isfinite(r))fail("nonfinite oracle");
        e2+=(a-r)*(a-r);r2+=r*r;a2+=a*a;dot+=a*r;out.max_abs=std::max(out.max_abs,std::abs(a-r));
    }
    if(r2==0){if(e2!=0)fail("nonzero result against zero oracle");return out;}
    out.nrmse=std::sqrt(e2/r2);out.cosine=a2?dot/std::sqrt(a2*r2):0;
    out.max_abs_over_rms=out.max_abs/std::sqrt(r2/actual.size());return out;
}
void report_error(const char* role,const Error& e,bool independent) {
    std::printf("{\"kind\":\"numerical_error\",\"role\":%s,\"independent_q8_reference\":%s,\"nrmse\":%.12g,\"cosine\":%.12g,\"max_abs\":%.12g,\"max_abs_over_rms\":%.12g}\n",
                json_string(role).c_str(),independent?"true":"false",e.nrmse,e.cosine,e.max_abs,e.max_abs_over_rms);
    // Roundoff-only oracle for unchanged Q8 codes/scales and actual A8 inputs.
    // This is not a model-quality tolerance for replacing the original weights.
    if(independent&&(e.nrmse>5e-6||e.max_abs_over_rms>5e-5))fail(std::string("independent Q8 oracle: ")+role);
}
void dump_bytes(const std::filesystem::path& path,const void* bytes,size_t size) {
    if(std::filesystem::exists(path))fail("refuse artifact overwrite");
    std::ofstream out(path,std::ios::binary);if(!out||!out.write(static_cast<const char*>(bytes),size))fail("artifact write");
}
template<class T> void dump_vector(const std::filesystem::path& path,const std::vector<T>& values) {
    dump_bytes(path,values.data(),values.size()*sizeof(T));
}
double q8_dot_reference(const uint8_t* w,const uint8_t* x,int n) {
    // Scalar signed-byte dot with FP64 block accumulation; independent of the
    // native GPU weight decoder, lane mapping and reduction implementation.
    double total=0;
    for(int b=0;b<n/32;++b){
        ggml_fp16_t wh,xh;std::memcpy(&wh,w+b*34,2);std::memcpy(&xh,x+b*36,2);
        const auto* wq=reinterpret_cast<const int8_t*>(w+b*34+2);
        const auto* xq=reinterpret_cast<const int8_t*>(x+b*36+4);
        int32_t dot=0;for(int j=0;j<32;++j)dot+=int32_t(wq[j])*int32_t(xq[j]);
        total+=double(ggml_fp16_to_fp32(wh))*double(ggml_fp16_to_fp32(xh))*dot;
    }
    return total;
}
void independent_q8(const Frame& f,const Weights& w,const Fixture& fixture,const Shared& c,
                    const Output& out,const std::filesystem::path& dir) {
    const int entries=f.t*f.k;const size_t plane=size_t(entries)*512*4;
    const size_t aligned=(plane+255)&~size_t(255);
    auto scratch=out.scratch.get(),parts=out.parts.get(),q=c.q.get(),planbytes=fixture.plan.get();
    std::vector<int32_t> plan(planbytes.size()/4);std::memcpy(plan.data(),planbytes.data(),planbytes.size());
    const int32_t* dst=plan.data()+4+entries+1;
    const int32_t* tok=dst+entries;
    std::vector<float> gate(size_t(entries)*512),up(gate.size()),down(size_t(entries)*2048);
    for(int j=0;j<entries;++j){
        const int e=f.ids[dst[j]],slot=w.slots[e];if(slot<0||tok[j]!=dst[j]/8)fail("Q8 oracle route");
        const auto* blob=w.blobs.data()+size_t(slot)*w.layout.bytes;
        const auto* x=q.data()+size_t(tok[j])*2048/32*36;
        const auto* h=scratch.data()+3*aligned+size_t(j)*512/32*36;
        for(int row=0;row<512;++row){
            gate[size_t(j)*512+row]=float(q8_dot_reference(blob+size_t(row)*w.layout.gu_row,x,2048));
            up[size_t(j)*512+row]=float(q8_dot_reference(blob+w.layout.up_off+size_t(row)*w.layout.gu_row,x,2048));
        }
        for(int row=0;row<2048;++row)
            down[size_t(dst[j])*2048+row]=float(q8_dot_reference(blob+w.layout.down_off+size_t(row)*w.layout.d_row,h,512));
    }
    auto actual_g=floats(scratch,0,gate.size()),actual_u=floats(scratch,aligned,up.size());
    auto actual_h=floats(scratch,2*aligned,gate.size());std::vector<float> h(gate.size());
    for(size_t j=0;j<h.size();++j)h[j]=float(double(actual_g[j])/(1.0+std::exp(-double(actual_g[j])))*double(actual_u[j]));
    report_error("gate_vs_fp64_q8_dot",error(actual_g,gate),true);
    report_error("up_vs_fp64_q8_dot",error(actual_u,up),true);
    report_error("silu_up_vs_fp64_of_native_gu",error(actual_h,h),true);
    auto actual_parts=floats(parts,0,down.size());
    report_error("down_vs_fp64_q8_dot_of_native_hq",error(actual_parts,down),true);
    std::vector<float> combined(size_t(f.t)*f.n);
    const unsigned mask=unsigned(f.h[12])&255u;const bool resident=(f.h[12]&(1<<16))!=0;
    for(int t=0;t<f.t;++t)for(int n=0;n<f.n;++n){
        auto part=[&](int k){float v=actual_parts[(size_t(t)*8+k)*2048+n];return resident&&!((mask>>t)&1u)?v:0.0f+v;};
        float v=part(0)*f.w[t*8];for(int k=1;k<8;++k)v=std::fma(part(k),f.w[t*8+k],v);
        float shared=f.shared[size_t(t)*f.n+n];if((mask>>t)&1u)shared*=1.0f/(1.0f+std::exp(-f.sg[t]));
        combined[size_t(t)*f.n+n]=v+shared;
    }
    report_error("native_ordered_combine_cpu",error(floats(out.out.get(),0,combined.size()),combined),true);
    dump_vector(dir/"q8-gate-reference.f32",gate);dump_vector(dir/"q8-up-reference.f32",up);
    dump_vector(dir/"q8-down-reference.f32",down);dump_vector(dir/"q8-combine-reference.f32",combined);
    dump_vector(dir/"q8-native-scratch.bin",scratch);dump_vector(dir/"native-input-q8_1.bin",q);
    dump_vector(dir/"resident-plan.bin",planbytes);
}
void probe(const Frame& frame,const Weights& original,const Weights& converted,int dev,int iterations,
           const std::filesystem::path& dir) {
    if(frame.layer!=original.layer||frame.layer!=converted.layer)fail("capture/bank layer mismatch");
    if(!std::filesystem::create_directory(dir))fail("output case directory exists");
    Shared c(frame,dev);Buffer native_bank,q8_bank;
    native_bank.init(dev,original.blobs.size());native_bank.put(original.blobs);
    q8_bank.init(dev,converted.blobs.size());q8_bank.put(converted.blobs);
    Fixture a(c,original,native_bank),b(c,converted,q8_bank);Output baseline(c),candidate(c);
    a.run(baseline,nullptr,0);b.run(candidate,nullptr,0);ck(cudaStreamSynchronize(c.stream),"eager join");
    require_exact(baseline.out,frame.output,"original native versus captured output");
    auto as=baseline.scratch.get(),ap=baseline.parts.get(),ao=baseline.out.get();
    auto bs=candidate.scratch.get(),bp=candidate.parts.get(),bo=candidate.out.get(),aq=c.q.get();
    finite_prefix(as,frame.t*frame.k*512*4*3,"original GU/h");finite_prefix(bs,frame.t*frame.k*512*4*3,"Q8 GU/h");
    report_error("new_Q8_per_expert_vs_original",error(floats(bp,0,bp.size()/4),floats(ap,0,ap.size()/4)),false);
    const auto changed=error(floats(bo,0,bo.size()/4),frame.output);
    report_error("new_Q8_combined_vs_original",changed,false);
    independent_q8(frame,converted,b,c,candidate,dir);
    dump_vector(dir/"original-parts.f32",ap);dump_vector(dir/"q8-parts.f32",bp);
    dump_vector(dir/"original-output.f32",ao);dump_vector(dir/"q8-output.f32",bo);
    dump_vector(dir/"converted-q8-weights.bin",converted.blobs);
    Graph ga[3],gb[3];
    for(int phase=0;phase<3;++phase){
        ga[phase].make(dev,c.stream,[&]{if(phase==0)a.prepare();a.run(baseline,nullptr,phase);});
        gb[phase].make(dev,c.stream,[&]{if(phase==0)b.prepare();b.run(candidate,nullptr,phase);});
    }
    auto check=[&]{exact(baseline.scratch,as,"original scratch");exact(baseline.parts,ap,"original route parts");exact(baseline.out,ao,"original output");
                   exact(candidate.scratch,bs,"Q8 scratch");exact(candidate.parts,bp,"Q8 route parts");exact(candidate.out,bo,"Q8 output");exact(c.q,aq,"unchanged native A8");};
    baseline.poison(c.stream);candidate.poison(c.stream);
    for(int repeat=0;repeat<3;++repeat){ck(cudaGraphLaunch(ga[0].exec,c.stream),"capture A");ck(cudaGraphLaunch(gb[0].exec,c.stream),"capture B");}
    ck(cudaStreamSynchronize(c.stream),"captured parity join");check();
    for(int phase=0;phase<3;++phase){
        double a0=time_graph(ga[phase],c,iterations),b0=time_graph(gb[phase],c,iterations);
        double b1=time_graph(gb[phase],c,iterations),a1=time_graph(ga[phase],c,iterations);check();
        std::printf("{\"kind\":\"timing\",\"layer\":%d,\"T\":%d,\"routes\":%d,\"distinct_experts\":%zu,\"original_gu_type\":%d,\"original_down_type\":%d,\"phase\":%d,\"iterations\":%d,\"abba_ms\":[%.12g,%.12g,%.12g,%.12g],\"speedup\":%.12g,\"saved_us\":%.12g}\n",
                    frame.layer,frame.t,frame.t*frame.k,original.ids.size(),original.layout.gu_type,original.layout.d_type,phase,iterations,a0,b0,b1,a1,(a0+a1)/(b0+b1),500.0*(a0+a1-b0-b1));std::fflush(stdout);
    }
    c.integrity();a.integrity();b.integrity();baseline.guards();candidate.guards();
    native_bank.equal(original.blobs.data(),original.blobs.size(),"original bank");q8_bank.equal(converted.blobs.data(),converted.blobs.size(),"Q8 bank");native_bank.check();q8_bank.check();
    std::printf("{\"kind\":\"case_pass\",\"layer\":%d,\"T\":%d,\"changed_weight_output_nrmse\":%.12g,\"changed_weight_output_cosine\":%.12g,\"model_quality_qualified\":false,\"full_resident_capacity_qualified\":false,\"checked_bytes_cumulative\":%zu}\n",frame.layer,frame.t,changed.nrmse,changed.cosine,checked_bytes);std::fflush(stdout);
}
} // namespace

int main(int argc,char** argv) try {
    if(argc<6||(argc-4)%2)fail("usage: moe_w8a8_probe DEVICE|cpu ITERATIONS NEW_OUTPUT_DIR ORIGINAL_BANK CAPTURE [BANK CAPTURE ...]");
    for(const char* name:{"STRATA_EXPERT_V2","STRATA_EXPERT_V2K","STRATA_GROUPED_V1","STRATA_EXP_MODE","STRATA_EXPDEC","STRATA_HIP_SWIGLU_FUSED","STRATA_OLD_KERNELS","STRATA_NO_SUB16_GU","STRATA_TSUM","STRATA_Q4_KQUANT_REUSE"})
        if(std::getenv(name))fail(std::string("kernel override present: ")+name);
    const bool cpu=std::string(argv[1])=="cpu";
    const int dev=cpu?0:number(argv[1],0,3),iterations=number(argv[2],1,1000);
    const std::filesystem::path out(argv[3]);if(!std::filesystem::create_directory(out))fail("output directory must be new");
    std::array<uint8_t,8*34> testw{};std::array<uint8_t,8*36> testx{};
    const auto dh=ggml_fp32_to_fp16(0.5f),xh=ggml_fp32_to_fp16(0.25f);
    for(int b=0;b<8;++b){std::memcpy(testw.data()+b*34,&dh,2);std::memcpy(testx.data()+b*36,&xh,2);
        std::memset(testw.data()+b*34+2,127,32);std::memset(testx.data()+b*36+4,128,32);}
    if(q8_dot_reference(testw.data(),testx.data(),256)!=-520192.0)fail("independent signed Q8 reference selftest");
    if(!cpu){ck(cudaSetDevice(dev),"set device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev),"device properties");
        if(std::string(prop.gcnArchName).find("gfx906")!=0)fail("requires gfx906");}
    int cases=0;
    for(int i=4;i<argc;i+=2){
        Weights original(argv[i]);Weights converted(original,true);Frame frame(argv[i+1]);
        if(frame.layer!=original.layer)fail("capture/weight layer identity differs");
        for(int e:frame.ids)if(original.slots[e]<0)fail("missing actual route");
        if(cpu)dump_vector(out/("layer"+std::to_string(frame.layer)+"-converted-q8.bin"),converted.blobs);
        else probe(frame,original,converted,dev,iterations,out/("layer"+std::to_string(frame.layer)));
        ++cases;
    }
    if(cpu){std::printf("{\"status\":\"PASS_CPU_CONVERSION_ONLY\",\"cases\":%d,\"signed_reference_selftest\":true,\"gpu_execution\":false,\"model_quality_qualified\":false}\n",cases);return 0;}
    std::printf("{\"status\":\"PASS_W8A8_COMPONENT_NUMERICS\",\"cases\":%d,\"checked_bytes\":%zu,\"runtime_changed\":false,\"model_quality_qualified\":false,\"scope\":\"actual routed expert component only; original capture exact; new Q8 independent arithmetic and stable graphs\"}\n",cases,checked_bytes);
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}

