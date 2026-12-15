#include "ep_common.cuh"
#include "strata/core/qwen4_micro_pipeline.hpp"
#include "strata/kernels/native_mmvq.hpp"

namespace strata::kernels {
void ready54(int,const int*,const int*,const uint8_t*,const unsigned long long*,const void*,void*,float*,unsigned*,void*,const uint8_t* const*,unsigned long long*,unsigned*,const void*);
}
namespace {
using namespace qwen4_ep_bench;
constexpr int N=2048, Ktop=8, H=512, layer=16;
struct Bank {
    Buffer raw, sources;
    K::NativeExpertLayout layout;
    Bank(const char* path, bool q8,int device=0) {
        Weights w(path, layer);
        layout=w.layout;
        if(layout.gu_type!=(q8?8:12) || layout.d_type!=(q8?8:13) ||
           layout.bytes!=size_t(N)*H*(q8?34*3*8:144*2+176)/256) fail("unexpected expert layout");
        raw.init(device,w.blobs.size()); raw.put(w.blobs);
        std::vector<const uint8_t*> p;
        for(int i=0;i<256;++i) p.push_back(raw.data+i*layout.bytes);
        sources.init(device,p.size()*sizeof(p[0])); sources.put(p);
    }
};

// Like direct512_pair, check every hidden block in grouped order and every
// Down float in original order. Build grouped inputs directly from expert IDs,
// never from the tested resident mapping, offsets or resolved pointers.
struct Arm {
    Bank& bank;

    static constexpr int n=2,entries=16;
    Buffer xq,ids,res,off,scratch,parts,error,plan;
    std::vector<int32_t> routes;
    cudaStream_t stream;
    Arm(Bank& b,cudaStream_t s,int count,int device=0):bank(b),routes(16*count),stream(s){
        std::vector<int32_t> slots(256);
        std::vector<unsigned long long> offsets(256);
        for(int i=0;i<256;++i){slots[i]=255-i; offsets[slots[i]]=i*b.layout.bytes;}
        res.init(device,256*4); res.put(slots); off.init(device,256*8); off.put(offsets);
        xq.init(device,count*4608); ids.init(device,count*64);
        scratch.init(device,K::native_expert_scratch_bytes(entries,H));
        parts.init(device,count*entries*N*4); error.init(device,4); plan.init(device,sizeof(EpPlan));
    }
    void clear() { ck(cudaMemsetAsync(error.data,0,4,stream),"clear"); }
    void poison() {
        ck(cudaMemsetAsync(parts.data,0xff,parts.bytes,stream),"parts poison");
        ck(cudaMemsetAsync(scratch.data,0xff,scratch.bytes,stream),"scratch poison");
    }
    void join() { ck(cudaStreamSynchronize(stream),"join"); }
    void direct(int g) {
        K::native_qwen4_direct512(bank.layout.gu_type,ids.as<int32_t>()+g*entries,n,res.as<int32_t>(),256,
            bank.raw.data,off.as<unsigned long long>(),bank.layout.bytes,xq.data+g*n*64*36,scratch.data,
            parts.as<float>()+g*entries*N,error.as<uint32_t>(),stream,bank.sources.as<const uint8_t*>());
    }
    void parity(int g) {
        EpPlan p{};
        int m=0,r=0;
        for(int e=255;e>=0;--e) {
            int first=r;
            for(int j=0;j<entries;++j) if(routes[g*entries+j]==e) { p.dst[r]=j; p.tok[r++]=j/Ktop; }
            if(first!=r) { p.ptr[m]=reinterpret_cast<unsigned long long>(bank.raw.data+e*bank.layout.bytes); p.start[m++]=first; }
        }
        if(r!=entries) fail("group coverage");
        p.start[m]=r; p.counts[0]=m; p.counts[1]=r;
        join(); plan.put(&p,sizeof p); auto* d=plan.as<EpPlan>();
        auto out=parts.as<float>()+g*entries*N;
        K::native_expert_grouped(bank.layout,d->ptr,d->start,d->counts,d->dst,d->tok,entries,entries,
            xq.data+g*n*64*36,scratch.data,out,stream);
        join(); auto hidden=scratch.get();
        std::vector<uint8_t> ref(entries*N*4),test(ref.size());
        ck(cudaMemcpy(ref.data(),out,ref.size(),cudaMemcpyDeviceToHost),"ref");
        ck(cudaMemsetAsync(out,0xff,entries*N*4,stream),"Down poison");
        ck(cudaMemsetAsync(scratch.data,0xff,scratch.bytes,stream),"HQ poison");
        direct(g); join(); auto got=scratch.get();
        size_t hq=3*entries*H*4;
        for(int j=0;j<entries;++j) if(std::memcmp(hidden.data()+hq+j*576,got.data()+hq+p.dst[j]*576,576))
            fail("grouped HQ mismatch at route "+std::to_string(p.dst[j]));
        ck(cudaMemcpy(test.data(),out,test.size(),cudaMemcpyDeviceToHost),"test");
        if(test!=ref || error.get()!=std::vector<uint8_t>(4)) fail("grouped Down or route mismatch");
        for(int i=0;i<entries*N;++i) {
            float v; std::memcpy(&v,ref.data()+4*i,4);
            if(!std::isfinite(v)) fail("nonfinite Down");
        }
    }
};
struct Record { int32_t ids[16]; uint8_t xq[4608]; };
static_assert(sizeof(Record)==4672);
}
#include <fstream>
int main(int argc,char** argv) try {
    if(argc!=4) fail("need shard capture native");
    bool native=std::string(argv[3])=="native";
    if(!native) fail("mode");
    std::ifstream f(argv[2],std::ios::binary|std::ios::ate);
    auto bytes=std::streamoff(f.tellg());
    if(bytes<=0 || bytes>256*4672 || bytes%4672) fail("invalid capture extent");
    int count=bytes/4672;
    std::vector<Record> records(count);
    f.seekg(0);
    if(!f.read((char*)records.data(),bytes)||f.peek()!=EOF) fail("capture read");
    std::vector<int> dup(count);
    for(int i=0;i<count;i++) {
        bool seen[2][256]={};
        for(int j=0;j<16;j++) {
            int e=records[i].ids[j];
            if(unsigned(e)>=256 || seen[j/8][e]) fail("bad top8");
            if(j>=8 && seen[0][e]) dup[i]++;
            seen[j/8][e]=true;
        }
        if(i && !std::memcmp(&records[i],&records[i-1],4672)) fail("adjacent duplicate capture");
    }
    On device(0); cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");
    K::native_expert_set_mode(7,0);
    Bank bank(argv[1],true); Arm a(bank,s,count);
    std::vector<uint8_t> xq(count*4608);
    for(int i=0;i<count;i++) {
        std::memcpy(a.routes.data()+16*i,records[i].ids,64);
        std::memcpy(xq.data()+4608*i,records[i].xq,4608);
    }
    a.ids.put(a.routes); a.xq.put(xq); ck(cudaDeviceSynchronize(),"fixture");
    a.clear(); a.poison();
    for(int i=0;i<count;i++) a.parity(i);
    auto expected=a.parts.get();
    printf("PARITY PASS records=%d hq_bytes=%d down_f32=%d resident=256 layer=16\n",count,count*16*576,count*16*N);
    constexpr int off=3*16*512*4;
    Buffer hqa,state;
    auto stride=(a.scratch.bytes+255)&~size_t(255);
    hqa.init(0,count*stride); state.init(0,count*16*8);
    std::vector<uint8_t> ref(count*stride);
    for(int i=0;i<count;i++){
        a.direct(i);a.join();auto u=a.scratch.get();
        std::memcpy(ref.data()+i*stride+off,u.data()+off,9216);
    }

    Buffer late,snap;
    late.init(0,count*16*4);snap.init(0,count*stride);snap.put(ref);
    auto invoke=[&](int i,int mode){
        auto q=hqa.data+i*stride;
        auto ids=a.ids.as<int>()+16*i;
        auto x=a.xq.data+i*4608;
        auto parts=a.parts.as<float>()+i*16*N;
        if(mode) K::ready54(mode,ids,a.res.as<int>(),bank.raw.data,a.off.as<unsigned long long>(),x,q,parts,
            a.error.as<unsigned>(),s,bank.sources.as<const uint8_t*>(),state.as<unsigned long long>()+16*i,late.as<unsigned>()+16*i,snap.data+i*stride+off);
        else K::native_qwen4_direct512(8,ids,2,a.res.as<int>(),256,bank.raw.data,a.off.as<unsigned long long>(),
            bank.layout.bytes,x,q,parts,a.error.as<unsigned>(),s,bank.sources.as<const uint8_t*>());
    };
    auto reset=[&]{
        ck(cudaMemsetAsync(late.data,0,late.bytes,s),"late");
        a.clear();a.poison();
        ck(cudaMemsetAsync(hqa.data,0xff,hqa.bytes,s),"poison");
        ck(cudaMemsetAsync(state.data,0,state.bytes,s),"clear");a.join();
    };
    int bad=255-(a.routes[0]^1);
    ck(cudaMemcpy(a.res.as<int>()+a.routes[0],&bad,4,cudaMemcpyHostToDevice),"bad slot");
    reset();invoke(0,1);a.join();if(!a.error.get()[0])fail("wrong slot accepted");
    int good=255-a.routes[0];ck(cudaMemcpy(a.res.as<int>()+a.routes[0],&good,4,cudaMemcpyHostToDevice),"restore");
    hipEvent_t events[2];for(auto& e:events)ck(hipEventCreate(&e),"event");
    for(int rep=-1;rep<4;rep++)for(int k=0;k<10;k++) {
        int mode=rep<0?0:(rep%2?9-k:k);
        reset();Graph go;go.make(0,s,[&]{for(int i=0;i<count;i++)invoke(i,mode);});
        ck(hipEventRecord(events[0],s),"begin");ck(cudaGraphLaunch(go.exec,s),"owner");ck(hipEventRecord(events[1],s),"end");a.join();
        float ms;ck(hipEventElapsedTime(&ms,events[0],events[1]),"timing");
        auto got=hqa.get();
        for(int i=0;i<count;i++)if(std::memcmp(got.data()+i*stride+off,ref.data()+i*stride+off,9216))fail("HQ mismatch");
        if(a.parts.get()!=expected||a.error.get()[0])fail("Down mismatch");
        auto b=state.get();
        for(int i=0;i<count*16;++i){
            unsigned long long v;std::memcpy(&v,b.data()+8*i,8);
            if(v!=(mode==0?0ull:(mode<=3||mode>=6)?0xffffffff00000010ull:0xffff00000010ull))fail("state");
        }
        auto masks=late.get();int missing=0,all=0;
        for(int i=0;i<count*16;++i){
            unsigned bits;std::memcpy(&bits,masks.data()+4*i,4);
            missing+=__builtin_popcount(bits);all+=bits==0xffffffffu;
        }
        printf("CHAIN mode=%d rep=%d us=%.4f late=%d full=%d\n",mode,rep,1000*ms/count,missing,all);fflush(stdout);
        if(rep<0)break;
    }
    for(auto b:{&a.bank.raw,&a.bank.sources,&a.ids,&a.xq,&a.res,&a.off,&a.plan,&a.scratch,&a.parts,&a.error,&hqa,&state,&late,&snap})b->check();
    for(auto e:events) ck(hipEventDestroy(e),"destroy event");
    ck(cudaStreamDestroy(s),"destroy"); puts("SEQUENCE PASS"); return 0;
} catch(const std::exception& e){puts(e.what());return 1;}
