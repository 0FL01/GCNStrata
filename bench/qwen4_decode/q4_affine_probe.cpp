// Actual-frame Q4_K affine GU numerical/operator discriminator.
// Standalone component only: no runtime task quality, state or capacity claim.
// Common guarded fixture IO is retained from moe_w8a8_probe.cpp.
#include "strata/kernels/qwen4_affine_gu.hpp"
#include "strata/artifact/dequant.hpp"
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
// Device memset initialization belongs to the default stream; this probe uses
// nonblocking operator streams. Establish its completion before publishing a
// new buffer. The diagnostic mode alone retains the old unsynchronized arm.
bool synchronize_initialization=true;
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
    Frame() = default; // The separate actual-prefill reader validates its own raw format.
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
        if(synchronize_initialization)ck(cudaStreamSynchronize(nullptr),"guard initialization dependency");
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
    explicit Weights(const std::string& path,int max_experts=64) : slots(256,-1) {
        if(max_experts<1||max_experts>256)fail("native bank expert bound");
        std::ifstream f(path,std::ios::binary);if(!f)fail("cannot open bounded native bank");
        char magic[8];read(f,magic,8);if(std::memcmp(magic,"Q4W8PK01",8))fail("native bank magic");
        std::array<uint64_t,8> h{};read(f,h.data(),h.size());
        if(h[0]!=1||h[1]>=40||h[4]!=2048||h[5]!=512||h[6]<1||h[6]>uint64_t(max_experts)||
           (h[2]!=12&&h[2]!=13&&h[2]!=23)||(h[3]!=13&&h[3]!=14))fail("native bank admission");
        layer=int(h[1]);layout=K::native_expert_layout(int(h[2]),int(h[3]),2048,512);
        if(layout.bytes!=h[7]||layout.tail_off||!K::native_expert_supported(layout.gu_type,layout.d_type,2048,512))fail("native bank layout");
        ids.resize(size_t(h[6]));read(f,ids.data(),ids.size());
        for(size_t j=0;j<ids.size();++j){int e=ids[j];if(e<0||e>=256||(j&&e<=ids[j-1]))fail("bank expert ordering");slots[e]=int(j);}
        blobs.resize(ids.size()*layout.bytes);read(f,blobs.data(),blobs.size());
        char extra;if(f.read(&extra,1))fail("bank trailing bytes");
    }
};

size_t checked_bytes=0,oracle_words=0;
void need(bool x,const char* why){if(!x)fail(why);}
void exact(const Buffer& b,const std::vector<uint8_t>& expected,const char* name){
    auto actual=b.get();need(actual.size()==expected.size(),"comparison size");
    if(actual!=expected){
        size_t first=0;while(first<actual.size()&&actual[first]==expected[first])++first;
        const size_t word=first&~size_t(3);uint32_t a=0,e=0;
        if(word+4<=actual.size()){std::memcpy(&a,actual.data()+word,4);std::memcpy(&e,expected.data()+word,4);}
        char detail[128];std::snprintf(detail,sizeof(detail)," byte mismatch at %zu expected_word=%08x actual_word=%08x",first,e,a);
        fail(std::string(name)+detail);
    }
    checked_bytes+=actual.size();b.check();
}
template<class T>T load(const uint8_t* p){T x;std::memcpy(&x,p,sizeof x);return x;}
float mul(float a,float b){volatile float r=a*b;return r;}
float add(float a,float b){volatile float r=a+b;return r;}
float sub(float a,float b){volatile float r=a-b;return r;}
struct Error{double nrmse=0,max_abs=0;size_t changed=0;};
Error error(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b){
    need(a.size()==b.size()&&a.size()%4==0,"error extent");Error out;double e2=0,r2=0;
    for(size_t i=0;i<a.size();i+=4){float x=load<float>(a.data()+i),y=load<float>(b.data()+i);
        need(std::isfinite(x)&&std::isfinite(y),"nonfinite operator output");
        const double d=double(x)-y;e2+=d*d;r2+=double(y)*y;out.max_abs=std::max(out.max_abs,std::abs(d));
        out.changed+=std::memcmp(a.data()+i,b.data()+i,4)!=0;
    }
    out.nrmse=r2?std::sqrt(e2/r2):0;return out;
}
template<class T>std::vector<uint8_t> bytes(const std::vector<T>& v){
    std::vector<uint8_t> out(v.size()*sizeof(T));std::memcpy(out.data(),v.data(),out.size());return out;
}

Frame repeat(const Frame& seed,int t){
    Frame f=seed;f.t=t;f.h[5]=t;f.h[10]=std::max(t,2);f.h[12]=65536;
    auto copy=[&](auto& dst,const auto& src,int width){dst.resize(size_t(t)*width);
        for(int i=0;i<t;++i)std::copy_n(src.data()+size_t(i%seed.t)*width,width,dst.data()+size_t(i)*width);};
    copy(f.x,seed.x,2048);copy(f.ids,seed.ids,8);copy(f.w,seed.w,8);copy(f.shared,seed.shared,2048);
    copy(f.output,seed.output,2048);copy(f.sg,seed.sg,1);copy(f.tokens,seed.tokens,1);return f;
}
struct Packed {
    K::NativeExpertLayout layout{};std::vector<uint8_t> blobs;
    explicit Packed(const Weights& source){
        need(source.layer>=8&&source.layer<=31,"only original GU Q4_K layers8..31");
        need(K::qwen4_affine_runtime_layout(source.layout,layout),"original Q4_K/Q5_K geometry");
        blobs.resize(source.ids.size()*layout.bytes);std::string message;
        for(size_t e=0;e<source.ids.size();++e){
            const auto* old=source.blobs.data()+e*source.layout.bytes;auto* now=blobs.data()+e*layout.bytes;
            need(K::qwen4_affine_pack_gu_v1(old,source.layout.bytes,source.layout,now,K::kQwen4AffineGuBytes,message),message.c_str());
            std::memcpy(now+layout.down_off,old+source.layout.down_off,720896);
            need(!std::memcmp(now+layout.down_off,old+source.layout.down_off,720896),"unchanged down bytes");
        }
    }
};
struct Common {
    Frame f;int dev,seed_rows;Buffer x,ids,w,shared,q;
    cudaStream_t stream=nullptr;cudaEvent_t begin=nullptr,end=nullptr;
    Common(const Frame& seed,int t,int d):f(repeat(seed,t)),dev(d),seed_rows(seed.t){
        On on(d);ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
        ck(cudaEventCreate(&begin),"event");ck(cudaEventCreate(&end),"event");
        x.init(d,f.x.size()*4);x.put(f.x);ids.init(d,f.ids.size()*4);ids.put(f.ids);
        w.init(d,f.w.size()*4);w.put(f.w);shared.init(d,f.shared.size()*4);shared.put(f.shared);
        q.init(d,size_t(t)*64*36);quantize();ck(cudaStreamSynchronize(stream),"initial quantize");
    }
    ~Common(){On on(dev);cudaStreamSynchronize(stream);cudaEventDestroy(begin);cudaEventDestroy(end);cudaStreamDestroy(stream);}
    void quantize(){K::quantize_q8_1_rows(x.as<float>(),f.t,2048,q.data,stream);}
    void combine(const Buffer& parts,Buffer& out){K::native_moe_combine_multi(parts.as<float>(),w.as<float>(),shared.as<float>(),out.as<float>(),2048,8,f.t,stream);}
    void integrity(){x.equal(f.x.data(),f.x.size()*4,"X");ids.equal(f.ids.data(),f.ids.size()*4,"routes");w.equal(f.w.data(),f.w.size()*4,"route weights");shared.equal(f.shared.data(),f.shared.size()*4,"shared");for(auto* b:{&x,&ids,&w,&shared,&q})b->check();}
};
struct Plan {
    Common& c;const Weights& source;const Buffer& bank;K::NativeExpertLayout layout;
    Buffer p,res,err;std::vector<int32_t> host;int cap,groups=0,po,cap_groups;
    Plan(Common& common,const Weights& src,const Buffer& b,K::NativeExpertLayout L):c(common),source(src),bank(b),layout(L),
        cap(common.f.t*8),po(((4+(cap+1)+2*cap)+1)&~1),cap_groups(std::min(cap,256)){
        host.assign(size_t(po)+5*cap+16,0);std::vector<int> experts;
        for(int e:c.f.ids)if(std::find(experts.begin(),experts.end(),e)==experts.end())experts.push_back(e);
        groups=int(experts.size());host[0]=groups;int entry=0;
        for(int g=0;g<groups;++g){
            host[4+g]=entry;const int expert=experts[g];need(source.slots[expert]>=0,"missing expert");
            const unsigned long long ptr=reinterpret_cast<unsigned long long>(bank.data+size_t(source.slots[expert])*layout.bytes);
            std::memcpy(host.data()+po+2*g,&ptr,8);
            for(int dst=0;dst<cap;++dst)if(c.f.ids[dst]==expert){host[4+cap+1+entry]=dst;host[4+cap+1+cap+entry]=dst/8;++entry;}
        }
        need(entry==cap,"plan route coverage");host[4+groups]=entry;
        p.init(c.dev,host.size()*4);p.put(host);res.init(c.dev,256*4);res.put(source.slots);err.init(c.dev,4);
        uint32_t zero=0;err.put(&zero,4);refresh();ck(cudaStreamSynchronize(c.stream),"plan setup");integrity();
    }
    int32_t* starts(){return p.as<int32_t>()+4;}
    int32_t* dst(){return p.as<int32_t>()+4+cap+1;}
    int32_t* tok(){return dst()+cap;}
    unsigned long long* gp(){return reinterpret_cast<unsigned long long*>(p.as<int32_t>()+po);}
    void refresh(){if(c.f.t<=8)K::resident_plan(c.ids.as<int32_t>(),cap,8,res.as<int32_t>(),256,bank.data,nullptr,layout.bytes,p.as<int32_t>(),cap,nullptr,0,c.stream,err.as<uint32_t>());}
    void integrity(){
        for(auto v:err.get())need(v==0,"resident plan error");const auto got=p.get();
        need(load<int32_t>(got.data())==groups,"native plan group count");
        for(auto bounds:std::array<std::pair<size_t,size_t>,4>{{{4,size_t(groups)+1},{size_t(4+cap+1),size_t(cap)},{size_t(4+2*cap+1),size_t(cap)},{size_t(po),size_t(groups)*2}}})
            need(!std::memcmp(got.data()+bounds.first*4,host.data()+bounds.first,bounds.second*4),"first-seen native plan differs");
        for(auto* b:{&p,&res,&err})b->check();
    }
};
struct Legacy {
    Common& c;Plan& plan;Buffer scratch,parts,out;
    Legacy(Common& common,Plan& p):c(common),plan(p){scratch.init(c.dev,K::native_expert_scratch_bytes(plan.cap,512));parts.init(c.dev,size_t(plan.cap)*2048*4);out.init(c.dev,size_t(c.f.t)*2048*4);}
    void run(int phase){
        if(phase==0){c.quantize();plan.refresh();}
        K::native_expert_set_mode(-1,phase);
        K::native_expert_grouped(plan.layout,plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.dst(),plan.tok(),plan.cap_groups,plan.cap,c.q.data,scratch.data,parts.as<float>(),c.stream);
        K::native_expert_set_mode(-1,0);
        if(phase==0)c.combine(parts,out);
    }
};
struct Candidate {
    Common& c;Plan& plan;K::Qwen4AffineDot dot;int layout;
    Buffer prepared,gu,hq,parts,out;
    Candidate(Common& common,Plan& p,K::Qwen4AffineDot d,int row_layout=0):c(common),plan(p),dot(d),layout(row_layout){
        prepared.init(c.dev,K::qwen4_affine_activation_bytes(c.f.t));gu.init(c.dev,size_t(plan.cap)*1024*4);
        hq.init(c.dev,size_t(plan.cap)*16*36);parts.init(c.dev,size_t(plan.cap)*2048*4);out.init(c.dev,size_t(c.f.t)*2048*4);
    }
    K::Qwen4AffineGuOutput view(){
        if(layout==0)return {gu.as<float>(),gu.as<float>()+size_t(plan.cap)*512,512,1};
        if(layout==1)return {gu.as<float>(),gu.as<float>()+512,1024,1};
        return {gu.as<float>(),gu.as<float>()+1,1024,2};
    }
    void prepare(){need(K::qwen4_affine_prepare_f32(c.x.as<float>(),c.f.t,prepared.data,c.f.t,dot,c.stream),"prepare f32 admission");}
    void gu_hidden(){
        need(K::qwen4_affine_gu_grouped(plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.tok(),plan.cap_groups,plan.cap,prepared.data,c.f.t,view(),dot,c.stream),"GU admission");
        need(K::qwen4_affine_swiglu_q81_grouped(view(),plan.starts(),plan.p.as<int32_t>(),plan.cap,hq.data,c.stream),"SwiGLU admission");
    }
    void down(){need(K::native_qwen4_down_grouped(plan.layout,plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.dst(),plan.cap_groups,hq.data,parts.as<float>(),c.stream),"down admission");}
    void run(int phase){if(phase==0){prepare();plan.refresh();}if(phase!=2)gu_hidden();if(phase!=1)down();if(phase==0)c.combine(parts,out);}
    std::vector<uint8_t> canonical_gu(){
        const auto raw=gu.get();std::vector<uint8_t> out(raw.size());
        for(int e=0;e<plan.cap;++e)for(int row=0;row<1024;++row){
            size_t index=layout==0?size_t(row/512)*plan.cap*512+size_t(e)*512+row%512:
                layout==1?size_t(e)*1024+row:size_t(e)*1024+2*(row%512)+row/512;
            std::memcpy(out.data()+(size_t(e)*1024+row)*4,raw.data()+index*4,4);
        }
        return out;
    }
    void guards(){for(auto* b:{&prepared,&gu,&hq,&parts,&out})b->check();}
};

// CPU original-code reference: no packed-bank word, GPU dot, or GPU reduction
// is reused. The new FP32 reduction order is explicit and deterministic.
float reference_row(const uint8_t* original,const uint8_t* q81,int row){
    std::array<float,64> terms{};
    for(int group=0;group<64;++group){
        const auto* block=original+size_t(row)*1152+(group/8)*144;const int j=group%8;
        uint8_t sc,m;strata::get_scale_min_k4(j,block+4,sc,m);
        const float a=mul(strata::fp16_to_fp32(strata::read_u16(block)),float(sc));
        const float b=sub(mul(8,a),mul(strata::fp16_to_fp32(strata::read_u16(block+2)),float(m)));
        const auto* x=q81+group*36;int dot=0,sx=0;
        for(int k=0;k<32;++k){const auto v=block[16+(j/2)*32+k];const int q=(j&1)?v>>4:v&15;const int a8=int(int8_t(x[4+k]));dot+=(q-8)*a8;sx+=a8;}
        terms[group]=mul(strata::fp16_to_fp32(strata::read_u16(x)),std::fma(a,float(dot),mul(b,float(sx))));
    }
    std::array<float,32> lane{};for(int i=0;i<32;++i)lane[i]=add(terms[i],terms[i+32]);
    for(int o=16;o;o>>=1){const auto prior=lane;for(int i=0;i<32;++i)lane[i]=add(prior[i],prior[i^o]);}
    return lane[0];
}
void independent_gu(const Weights& w,Common& c,Plan& p,const std::vector<uint8_t>& gu){
    const auto q=c.q.get();std::map<std::pair<int,int>,std::vector<float>> cache;
    for(int e=0;e<p.cap;++e){
        const int dst=p.host[4+p.cap+1+e],t=p.host[4+2*p.cap+1+e],expert=c.f.ids[dst];
        const auto key=std::pair{expert,t%c.seed_rows};auto it=cache.find(key);
        if(it==cache.end()){
            std::vector<float> v(1024);const auto* bank=w.blobs.data()+size_t(w.slots[expert])*w.layout.bytes;
            for(int row=0;row<1024;++row)v[row]=reference_row(bank,q.data()+size_t(t)*64*36,row);
            it=cache.emplace(key,std::move(v)).first;
        }
        for(int row=0;row<1024;++row){
            const size_t offset=(size_t(e)*1024+row)*4;float actual=load<float>(gu.data()+offset);
            need(std::isfinite(actual),"nonfinite new-target GU");
            if(std::memcmp(&actual,&it->second[row],4))fail("independent new-target GU mismatch at entry "+std::to_string(e)+" row "+std::to_string(row));
            ++oracle_words;
        }
    }
}
std::vector<uint8_t> prepared_reference(const std::vector<uint8_t>& q,int rows,K::Qwen4AffineDot dot,int capacity=0){
    if(!capacity)capacity=rows;
    std::vector<uint8_t> out(K::qwen4_affine_activation_bytes(capacity),0xa7);
    for(int g=0;g<rows*64;++g){
        const auto* x=q.data()+size_t(g)*36;int sx=0;std::array<uint32_t,8> words{};
        for(int lane=0;lane<32;++lane){const int v=int(int8_t(x[4+lane]));sx+=v;
            if(dot==K::Qwen4AffineDot::Dot4)words[lane/4]|=uint32_t(v&255)<<(8*(lane%4));
            else{const int h=v>=0?v/16:-((-v+15)/16),low=v-16*h-8;
                words[lane/8]|=uint32_t(h&15)<<(4*(lane%8));words[4+lane/8]|=uint32_t(low&15)<<(4*(lane%8));}
        }
        std::memcpy(out.data()+size_t(g)*32,words.data(),32);
        const float scale=strata::fp16_to_fp32(strata::read_u16(x));const int16_t sum=int16_t(sx);
        std::memcpy(out.data()+size_t(capacity)*2048+size_t(g)*4,&scale,4);
        std::memcpy(out.data()+size_t(capacity)*2304+size_t(g)*2,&sum,2);
    }
    return out;
}
void check_prepare(Common& c,Candidate& a){
    const auto q=c.q.get(),expected=prepared_reference(q,c.f.t,a.dot);
    exact(a.prepared,expected,"fused prepare against native Q81/scalar packing");
    Buffer imported;imported.init(c.dev,a.prepared.bytes);
    need(K::qwen4_affine_prepare_q81(c.q.data,c.f.t,imported.data,c.f.t,a.dot,c.stream),"Q81 import");
    ck(cudaStreamSynchronize(c.stream),"Q81 import join");exact(imported,expected,"Q81 import representation");
}
void prepare_edge_cases(int dev){
    cudaStream_t stream=nullptr;ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"prepare test stream");
    int cases=0;
    for(int rows:{1,2,3,7,8})for(int capacity:{rows,8}){
        std::vector<uint8_t> q(size_t(rows)*64*36);
        const uint16_t scales[5]={0,1,0x0400,0x3c00,0x7bff};
        for(int g=0;g<rows*64;++g){
            const uint16_t scale=scales[g%5],ignored=0x7e00;std::memcpy(q.data()+size_t(g)*36,&scale,2);std::memcpy(q.data()+size_t(g)*36+2,&ignored,2);
            for(int j=0;j<32;++j)q[size_t(g)*36+4+j]=uint8_t(g*37+j*13);
        }
        Buffer native;native.init(dev,q.size());native.put(q);
        for(auto dot:{K::Qwen4AffineDot::Dot4,K::Qwen4AffineDot::Dot8}){
            Buffer output;output.init(dev,K::qwen4_affine_activation_bytes(capacity));
            need(K::qwen4_affine_prepare_q81(native.data,rows,output.data,capacity,dot,stream),"edge Q81 import");
            ck(cudaStreamSynchronize(stream),"edge import join");exact(output,prepared_reference(q,rows,dot,capacity),"all signed A8/import capacity and ignored halfsum");++cases;
            need(!K::qwen4_affine_prepare_q81(native.data,capacity+1,output.data,capacity,dot,stream),"rows beyond capacity rejected");
            need(!K::qwen4_affine_prepare_q81(native.data,1,output.data,65536,dot,stream),"capacity bound rejected");
        }
        native.equal(q.data(),q.size(),"synthetic Q81 source");native.check();
        std::vector<float> x(size_t(rows)*2048);
        for(size_t i=0;i<x.size();++i){const float values[8]={0.0f,-0.0f,1e-20f,-1e-20f,1.0f,-1.0f,1e7f,-1e7f};x[i]=values[2*((i/32)%4)+(i%2)];}
        Buffer input,quant;input.init(dev,x.size()*4);input.put(x);quant.init(dev,q.size());
        K::quantize_q8_1_rows(input.as<float>(),rows,2048,quant.data,stream);ck(cudaStreamSynchronize(stream),"finite native quantize join");const auto native_finite=quant.get();
        for(auto dot:{K::Qwen4AffineDot::Dot4,K::Qwen4AffineDot::Dot8}){
            Buffer output;output.init(dev,K::qwen4_affine_activation_bytes(capacity));
            need(K::qwen4_affine_prepare_f32(input.as<float>(),rows,output.data,capacity,dot,stream),"finite fused prepare");
            ck(cudaStreamSynchronize(stream),"finite prepare join");exact(output,prepared_reference(native_finite,rows,dot,capacity),"finite clamp/zero prepare against native quantizer");++cases;
        }
        input.equal(x.data(),x.size()*4,"finite F32 source");input.check();quant.check();
    }
    ck(cudaStreamDestroy(stream),"prepare stream destroy");
    std::printf("{\"kind\":\"activation_prepare_pass\",\"cases\":%d,\"all_signed_A8_codes\":true,\"ignored_native_halfsum_poison\":true,\"inactive_capacity_bytes_unchanged\":true}\n",cases);
}
void import_ordering_diagnostic(const Frame& seed,int dev){
    Common c(seed,4096,dev);const auto q=c.q.get();
    const auto expected=prepared_reference(q,4096,K::Qwen4AffineDot::Dot4);
    size_t old_bad=0,sync_bad=0;bool old_first_poison=true;
    for(int round=0;round<4;++round)for(bool sync:{false,true,true,false}){
        synchronize_initialization=sync;
        Buffer imported;imported.init(dev,expected.size());
        need(K::qwen4_affine_prepare_q81(c.q.data,4096,imported.data,4096,K::Qwen4AffineDot::Dot4,c.stream),"diagnostic import launch");
        ck(cudaStreamSynchronize(c.stream),"diagnostic import join");const auto actual=imported.get();
        size_t different=0,first=actual.size();
        for(size_t i=0;i<actual.size();++i)if(actual[i]!=expected[i]){++different;first=std::min(first,i);}
        uint32_t a=0,e=0;
        if(different){const size_t word=first&~size_t(3);std::memcpy(&a,actual.data()+word,4);std::memcpy(&e,expected.data()+word,4);}
        if(sync)sync_bad+=different!=0;else{old_bad+=different!=0;if(different)old_first_poison&=a==0xa7a7a7a7u;}
        std::printf("{\"kind\":\"import_ordering_trial\",\"round\":%d,\"synchronized_initialization\":%s,\"different_bytes\":%zu,\"first_byte\":%lld,\"expected_word\":\"%08x\",\"actual_word\":\"%08x\",\"first_word_is_initialization_poison\":%s}\n",round,sync?"true":"false",different,different?(long long)first:-1ll,e,a,different&&a==0xa7a7a7a7u?"true":"false");
        imported.check();ck(cudaDeviceSynchronize(),"diagnostic all-stream drain");
    }
    synchronize_initialization=true;c.q.equal(q.data(),q.size(),"diagnostic immutable native Q81");c.integrity();
    need(sync_bad==0,"synchronized import still differs from scalar native-Q81 reference");
    const bool causal=old_bad>0&&old_first_poison;
    std::printf("{\"status\":\"%s\",\"original_initialization_failed_trials\":%zu,\"synchronized_initialization_failed_trials\":%zu,\"all_original_first_mismatches_are_poison\":%s,\"trials\":16,\"GPU_kernel_changed\":false,\"oracle_relaxed\":false}\n",causal?"PASS_INIT_DEPENDENCY_CAUSAL_REPRO":"PASS_SYNC_IMPORT_CAUSE_NOT_REPRODUCED",old_bad,sync_bad,old_first_poison?"true":"false");
}
double time_graph(Graph& graph,Common& c,int n){
    ck(cudaGraphLaunch(graph.exec,c.stream),"warm graph");ck(cudaEventRecord(c.begin,c.stream),"time begin");
    for(int i=0;i<n;++i)ck(cudaGraphLaunch(graph.exec,c.stream),"timed graph");
    ck(cudaEventRecord(c.end,c.stream),"time end");ck(cudaEventSynchronize(c.end),"time join");
    float ms=0;ck(cudaEventElapsedTime(&ms,c.begin,c.end),"elapsed");return double(ms)/n;
}
void old_down_control(Legacy& control,Candidate& candidate){
    const size_t plane=(size_t(control.plan.cap)*512*4+255)&~size_t(255);
    ck(cudaMemcpyAsync(control.scratch.data+3*plane,candidate.hq.data,candidate.hq.bytes,cudaMemcpyDeviceToDevice,control.c.stream),"same hidden Q81 control");
    control.run(2);ck(cudaStreamSynchronize(control.c.stream),"down control join");
    exact(control.parts,candidate.parts.get(),"custom-offset down versus original-bank native down");
    control.run(0);ck(cudaStreamSynchronize(control.c.stream),"restore original control");
}

void run_case(const Frame& seed,const Weights& w,const Packed& packed,const Buffer& old_bank,
              const Buffer& new_bank,int dev,int t,int iterations){
    Common c(seed,t,dev);Plan old_plan(c,w,old_bank,w.layout),new_plan(c,w,new_bank,packed.layout);
    Legacy old(c,old_plan);Candidate direct(c,new_plan,K::Qwen4AffineDot::Dot4,0),dual(c,new_plan,K::Qwen4AffineDot::Dot8,1);
    old.run(0);direct.run(0);dual.run(0);ck(cudaStreamSynchronize(c.stream),"eager operator join");
    exact(old.out,bytes(c.f.output),"original native output versus repeated captured target");
    const auto dg=direct.canonical_gu(),dh=direct.hq.get(),dp=direct.parts.get(),dy=direct.out.get();
    need(dual.canonical_gu()==dg,"DOT4/DOT8 full GU words differ");exact(dual.hq,dh,"DOT4/DOT8 hidden Q81");
    exact(dual.parts,dp,"DOT4/DOT8 down parts");exact(dual.out,dy,"DOT4/DOT8 combined output");
    independent_gu(w,c,new_plan,dg);check_prepare(c,direct);check_prepare(c,dual);old_down_control(old,direct);
    const auto original=old.out.get();const Error changed=error(dy,original);
    if(t==seed.t){
        for(auto* a:{&direct,&dual})
            need(!K::qwen4_affine_gu_grouped(new_plan.gp(),new_plan.starts(),new_plan.p.as<int32_t>(),
                new_plan.tok(),new_plan.cap_groups,new_plan.cap,a->prepared.data+4,c.f.t,a->view(),a->dot,c.stream),
                "unaligned prepared GU input rejected before launch");
        Candidate interleaved(c,new_plan,K::Qwen4AffineDot::Dot8,2);interleaved.run(0);
        ck(cudaStreamSynchronize(c.stream),"interleaved output join");need(interleaved.canonical_gu()==dg,"element-interleaved GU stride");
        exact(interleaved.hq,dh,"element-interleaved hidden");exact(interleaved.parts,dp,"element-interleaved down");interleaved.guards();
    }
    Graph graphs[3][3];
    for(int phase=0;phase<3;++phase){
        graphs[phase][0].make(dev,c.stream,[&]{old.run(phase);});
        graphs[phase][1].make(dev,c.stream,[&]{direct.run(phase);});
        graphs[phase][2].make(dev,c.stream,[&]{dual.run(phase);});
    }
    // Poison all active outputs, then A/B/A graph order. Inputs and each arm's
    // own immutable graph remain unchanged; a separate two-input test follows.
    for(auto* b:{&direct.gu,&direct.hq,&direct.parts,&direct.out,&dual.gu,&dual.hq,&dual.parts,&dual.out})ck(cudaMemsetAsync(b->data,0xcd,b->bytes,c.stream),"poison graph outputs");
    for(int arm:{1,2,1})ck(cudaGraphLaunch(graphs[0][arm].exec,c.stream),"graph arithmetic replay");
    ck(cudaStreamSynchronize(c.stream),"graph arithmetic join");
    need(direct.canonical_gu()==dg&&dual.canonical_gu()==dg,"captured GU");exact(direct.hq,dh,"captured direct hidden");exact(dual.hq,dh,"captured dual hidden");
    exact(direct.parts,dp,"captured direct parts");exact(dual.parts,dp,"captured dual parts");exact(direct.out,dy,"captured direct output");exact(dual.out,dy,"captured dual output");
    const int timed=t<=8?iterations:std::max(1,std::min(iterations,3));
    for(int phase=0;phase<3;++phase){
        std::array<double,6> ms{};const int order[6]={0,1,2,2,1,0};
        for(int i=0;i<6;++i)ms[i]=time_graph(graphs[phase][order[i]],c,timed);
        need(direct.canonical_gu()==dg&&dual.canonical_gu()==dg,"timed GU stability");
        exact(direct.hq,dh,"timed direct hidden");exact(dual.hq,dh,"timed dual hidden");
        exact(direct.parts,dp,"timed direct parts");exact(dual.parts,dp,"timed dual parts");exact(direct.out,dy,"timed direct output");exact(dual.out,dy,"timed dual output");
        std::printf("{\"kind\":\"timing\",\"T\":%d,\"entries\":%d,\"groups\":%d,\"phase\":%d,\"iterations\":%d,\"order\":\"legacy,dot4,dot8,dot8,dot4,legacy\",\"ms\":[%.12g,%.12g,%.12g,%.12g,%.12g,%.12g],\"gpu_resident_plan_in_full_phase\":%s,\"legacy_bulk_is_native_grouped_not_MMQ\":%s}\n",t,new_plan.cap,new_plan.groups,phase,timed,ms[0],ms[1],ms[2],ms[3],ms[4],ms[5],t<=8?"true":"false",t>8?"true":"false");std::fflush(stdout);
    }
    if(t==seed.t){
        Graph empty;empty.make(dev,c.stream,[&]{direct.gu_hidden();direct.down();});
        const int32_t zero=0;ck(cudaMemcpyAsync(new_plan.p.data,&zero,4,cudaMemcpyHostToDevice,c.stream),"empty plan count");
        for(auto* b:{&direct.gu,&direct.hq,&direct.parts})ck(cudaMemsetAsync(b->data,0xcd,b->bytes,c.stream),"empty plan poison");
        ck(cudaGraphLaunch(empty.exec,c.stream),"empty plan graph");ck(cudaStreamSynchronize(c.stream),"empty plan join");
        for(auto* b:{&direct.gu,&direct.hq,&direct.parts})exact(*b,std::vector<uint8_t>(b->bytes,0xcd),"zero-group plan writes nothing");
        ck(cudaGraphLaunch(graphs[0][1].exec,c.stream),"restore valid plan graph");ck(cudaStreamSynchronize(c.stream),"valid plan reset join");
        need(direct.canonical_gu()==dg,"empty/valid plan GU reset");exact(direct.out,dy,"empty/valid plan output reset");
        const auto a=c.f.x;for(float& v:c.f.x)v=-v*0.75f;c.x.put(c.f.x);c.quantize();
        ck(cudaGraphLaunch(graphs[0][1].exec,c.stream),"different input direct");ck(cudaGraphLaunch(graphs[0][2].exec,c.stream),"different input dual");
        ck(cudaStreamSynchronize(c.stream),"different input join");const auto bg=direct.canonical_gu();
        need(bg!=dg&&dual.canonical_gu()==bg,"different-input graph freshness");independent_gu(w,c,new_plan,bg);
        exact(dual.hq,direct.hq.get(),"different input hidden");exact(dual.parts,direct.parts.get(),"different input parts");
        c.f.x=a;c.x.put(a);c.quantize();
        for(int arm:{1,2})ck(cudaGraphLaunch(graphs[0][arm].exec,c.stream),"reset to original input");
        ck(cudaStreamSynchronize(c.stream),"input reset join");need(direct.canonical_gu()==dg&&dual.canonical_gu()==dg,"A/B/A GU reset");
        exact(direct.out,dy,"A/B/A direct output");exact(dual.out,dy,"A/B/A dual output");
    }
    c.integrity();old_plan.integrity();new_plan.integrity();direct.guards();dual.guards();
    for(auto* b:{&old.scratch,&old.parts,&old.out})b->check();
    std::printf("{\"kind\":\"case_pass\",\"T\":%d,\"actual_capture_T\":%d,\"repeated_capture_for_other_widths\":%s,\"new_output_nrmse_vs_legacy\":%.12g,\"new_output_max_abs_vs_legacy\":%.12g,\"new_output_changed_words\":%zu,\"old_tensor_error_gate\":false,\"quality_qualified\":false,\"independent_GU_words_cumulative\":%zu,\"checked_bytes_cumulative\":%zu}\n",t,seed.t,t==seed.t?"false":"true",changed.nrmse,changed.max_abs,changed.changed,oracle_words,checked_bytes);std::fflush(stdout);
}
} // namespace

int main(int argc,char** argv)try{
    if(argc!=6&&argc!=7)fail("usage: q4_affine_probe DEVICE ITERATIONS WIDTHS_CSV ORIGINAL_BANK CAPTURE [import-diagnostic]");
    const bool diagnose=argc==7;if(diagnose&&std::string(argv[6])!="import-diagnostic")fail("unknown diagnostic mode");
    for(const char* name:{"STRATA_EXPERT_V2","STRATA_EXPERT_V2K","STRATA_GROUPED_V1","STRATA_EXP_MODE","STRATA_EXPDEC","STRATA_HIP_SWIGLU_FUSED","STRATA_OLD_KERNELS","STRATA_NO_SUB16_GU","STRATA_TSUM","STRATA_Q4_KQUANT_REUSE"})
        if(std::getenv(name))fail(std::string("kernel override present: ")+name);
    const int dev=number(argv[1],0,3),iterations=number(argv[2],1,1000);
    Weights original(argv[4]);Frame frame(argv[5]);need(frame.layer==original.layer&&frame.h[12]==65536,"actual all-resident ungated Q4 capture");
    Packed packed(original);ck(cudaSetDevice(dev),"set device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev),"device properties");need(std::string(prop.gcnArchName).find("gfx906")==0,"requires gfx906");
    if(diagnose){import_ordering_diagnostic(frame,dev);return 0;}
    prepare_edge_cases(dev);
    Buffer old_bank,new_bank;old_bank.init(dev,original.blobs.size());old_bank.put(original.blobs);new_bank.init(dev,packed.blobs.size());new_bank.put(packed.blobs);
    int cases=0;std::set<int> unique;
    for(const auto& item:split(argv[3])){const int t=number(item,1,4096);need(unique.insert(t).second,"duplicate width");run_case(frame,original,packed,old_bank,new_bank,dev,t,iterations);++cases;}
    old_bank.equal(original.blobs.data(),original.blobs.size(),"original weights");new_bank.equal(packed.blobs.data(),packed.blobs.size(),"packed weights");old_bank.check();new_bank.check();
    std::printf("{\"status\":\"PASS_Q4_AFFINE_COMPONENT\",\"profile\":\"qwen4-q4k-affine-w4a8-v1\",\"cases\":%d,\"original_bytes\":%zu,\"runtime_bytes\":%zu,\"added_bytes_per_expert\":524288,\"independent_GU_words\":%zu,\"checked_bytes\":%zu,\"runtime_or_quality_qualified\":false,\"full_resident_capacity_qualified\":false}\n",cases,original.blobs.size(),packed.blobs.size(),oracle_words,checked_bytes);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
