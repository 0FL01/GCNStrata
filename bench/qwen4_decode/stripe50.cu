#include "ep_common.cuh"
#include "strata/core/qwen4_micro_pipeline.hpp"
#include "strata/kernels/native_mmvq.hpp"

namespace strata::kernels {
void stripe50(int,void*,const float*,float*,void*);
void opposite40(int,bool,const int32_t*,const int32_t*,const uint8_t*,const unsigned long long*,const void*,void*,float*,uint32_t*,void*,const uint8_t* const*);
}
struct alignas(128) Box {
    volatile unsigned req;
    alignas(128) unsigned data[1184];
    struct alignas(128) Tile { volatile unsigned ack; alignas(128) float v[256]; } ret[16];
};
// One-shot, per-stripe release. Receiver reduces on the read path.
template<bool Answer, bool Send>
__global__ void wire(Box* b, unsigned* ids, unsigned* x, float* gates, float* y, unsigned* err) {
    const int t=threadIdx.x, k=blockIdx.x;
    volatile unsigned* flag=Answer?&b->ret[k].ack:&b->req;
    __shared__ int ok;
    if constexpr (!Send) {
        if(!t){
            auto begin=clock64();
            while(!*flag && clock64()-begin<500000000ull) {}
            ok=*flag==1;
            if(!ok) atomicExch(err,2u);
        }
        __syncthreads();
        if(!ok)return;
        __threadfence_system();
    }
    if constexpr(Answer){
        volatile float* p=b->ret[k].v+t;
        if constexpr(Send)*p=y[k*256+t]; else y[k*256+t]+=*p;
    } else for(int i=t;i<1184;i+=256) {
        unsigned* p=i<16?ids+i:i<32?reinterpret_cast<unsigned*>(gates)+(i-16):x+(i-32);
        volatile unsigned* m=b->data+i;
        if constexpr(Send)*m=*p; else *p=*m;
    }
    if constexpr (Send) {
        __threadfence_system(); __syncthreads(); if(!t)*flag=1;
    }
}
__global__ void reduce50(const float* parts,const float* gates,float* out){
    int i=blockIdx.x*256+threadIdx.x, t=i/2048;
    float sum=0;
    for(int k=0;k<8;++k)sum=fmaf(parts[(8*t+k)*2048+i%2048],gates[8*t+k],sum);
    out[i]=sum;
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

    printf("PARITY PASS records=%d hq_bytes=%d down_f32=%d resident=256 layer=16\n",count,count*16*576,count*16*N);
    constexpr int off=3*16*512*4;
    Buffer hqa,hqb;
    auto stride=(a.scratch.bytes+255)&~size_t(255);
    hqa.init(0,count*stride); hqb.init(2,count*stride);
    std::vector<uint8_t> ref(count*stride);
    for(int i=0;i<count;i++){
        a.direct(i);a.join();auto u=a.scratch.get();
        std::memcpy(ref.data()+i*stride+off,u.data()+off,9216);
    }
    cudaStream_t r;
    {On remote(2);ck(cudaStreamCreateWithFlags(&r,cudaStreamNonBlocking),"helper");}
    Bank buddy(argv[1],true,2); Arm z(buddy,r,count,2);
    Box* host=nullptr;
    ck(hipHostMalloc((void**)&host,count*sizeof(Box),hipHostMallocMapped|hipHostMallocPortable|hipHostMallocCoherent),"mailboxes");
    auto invoke=[&](Arm& u,uint8_t* scratch,int i,int tiles,bool suffix,bool down){
        K::opposite40(tiles,suffix,u.ids.as<int32_t>()+16*i,u.res.as<int32_t>(),u.bank.raw.data,u.off.as<unsigned long long>(),
            u.xq.data+i*4608,scratch,down?u.parts.as<float>()+i*16*N:nullptr,u.error.as<uint32_t>(),u.stream,u.bank.sources.as<const uint8_t*>());
    };
    // Fault injected only on helper: an in-range slot for the wrong source.
    {On remote(2);z.clear();z.ids.put(a.routes);z.xq.put(xq);int bad=255-(a.routes[0]^1);
     ck(cudaMemcpy(z.res.as<int>()+a.routes[0],&bad,4,cudaMemcpyHostToDevice),"bad slot");
     invoke(z,hqb.data,0,6,true,false);z.join();if(!z.error.get()[0])fail("wrong slot accepted");
     z.res.put(a.res.get()); z.clear();z.join();}
    std::vector<hipEvent_t> events(count+1);
    for(auto& e:events) ck(hipEventCreate(&e),"event");
    Buffer ga,gz,ya,yz;
    ga.init(0,count*64);gz.init(2,count*64);ya.init(0,count*16384);yz.init(2,count*16384);
    // Capture contains X and routes, not scores. Fixed nonuniform gate stencil.
    std::vector<float> gates(16*count);
    for(int i=0;i<16*count;++i)gates[i]=(8-i%8)/36.f;
    ga.put(gates);gz.put(gates);
    std::vector<uint8_t> base,split,reply;
    auto sweep=[&](int mode){
        // 0 Direct+reduce, 1 fused local, 2 ideal half, 3 sham, 4 real
        std::memset(host,0,count*sizeof(Box));
        a.poison();a.clear();a.join();
        ck(cudaMemset(ya.data,0xff,ya.bytes),"output poison");
        ck(cudaMemset(hqa.data,0xff,hqa.bytes),"local HQ poison");
        if(mode>=3){On remote(2);z.poison();z.clear();
            for(auto* b:{&z.ids,&z.xq,&gz,&yz,&hqb})ck(cudaMemsetAsync(b->data,0xff,b->bytes,r),"remote poison");
            z.join();if(mode==3)yz.put(reply);}
        Graph go,gr;
        if(mode>=3)gr.make(2,r,[&]{
            for(int i=0;i<count;i++){
                auto* q=hqb.data+i*stride;auto* g=gz.as<float>()+16*i;auto* y=yz.as<float>()+4096*i;
                wire<false,false><<<1,256,0,r>>>(host+i,z.ids.as<unsigned>()+16*i,z.xq.as<unsigned>()+1152*i,g,nullptr,z.error.as<unsigned>());
                if(mode==4){invoke(z,q,i,8,true,false);K::stripe50(1,q,g,y,r);}
                wire<true,true><<<16,256,0,r>>>(host+i,nullptr,nullptr,nullptr,y,z.error.as<unsigned>());
            }
        });
        go.make(0,s,[&]{
            for(int i=0;i<count;i++){
                auto* q=hqa.data+i*stride;auto* g=ga.as<float>()+16*i;auto* y=ya.as<float>()+4096*i;
                if(mode>=3)wire<false,true><<<1,256,0,s>>>(host+i,a.ids.as<unsigned>()+16*i,a.xq.as<unsigned>()+1152*i,g,nullptr,a.error.as<unsigned>());
                invoke(a,q,i,mode>=2?8:16,false,false);
                if(!mode){invoke(a,q,i,16,false,true);reduce50<<<16,256,0,s>>>(a.parts.as<float>()+i*16*N,g,y);}
                else K::stripe50(mode>=2?0:-1,q,g,y,s);
                if(mode>=3)wire<true,false><<<16,256,0,s>>>(host+i,nullptr,nullptr,nullptr,y,a.error.as<unsigned>());
            }
        });
        if(mode>=3){On remote(2);ck(cudaGraphLaunch(gr.exec,r),"launch helper");}
        ck(hipEventRecord(events[0],s),"begin");ck(cudaGraphLaunch(go.exec,s),"owner");ck(hipEventRecord(events[1],s),"end");a.join();
        float ms;ck(hipEventElapsedTime(&ms,events[0],events[1]),"timing");
        auto h=hqa.get();
        auto checkhq=[&](const std::vector<uint8_t>& v,int start,int len){
            for(int i=0;i<count;++i)for(int j=0;j<16;++j){auto o=i*stride+off+j*576+start;
                if(std::memcmp(v.data()+o,ref.data()+o,len))fail("HQ mismatch");}
        };
        checkhq(h,0,mode>=2?288:576);
        if(mode>=3){On remote(2);z.join();if(z.error.get()[0]||z.ids.get()!=a.ids.get()||z.xq.get()!=xq||gz.get()!=ga.get())fail("remote request or timeout");
            if(mode==4){checkhq(hqb.get(),288,288);reply=yz.get();}}
        auto result=ya.get();if(a.error.get()[0])fail("local error");
        if(base.empty())base=result;
        if(mode<2 && result!=base)fail("local parity");
        if(mode>=3){
            if(split.empty())split=result;
            if(result!=split)fail("split repeat");
            double e=0,d=0;
            for(size_t j=0;j<base.size();j+=4){float x,y;std::memcpy(&x,&result[j],4);std::memcpy(&y,&base[j],4);e+=(x-y)*(x-y);d+=y*y;}
            if(!(e<1.e-10*d))fail("split discrepancy");
            printf("L2=%.8g ",sqrt(e/d));
        }
        printf("CHAIN mode=%d us=%.4f\n",mode,1000*ms/count);fflush(stdout);
    };
    sweep(0);sweep(4);
    for(int i=0;i<4;++i)for(int j=0;j<5;++j)sweep(i%2?4-j:j);
    for(auto* b:{&ga,&gz,&ya,&yz})b->check();
    for(auto* u:{&a,&z})for(auto* b:{&u->bank.raw,&u->bank.sources,&u->ids,&u->xq,&u->res,&u->off,&u->plan,&u->scratch,&u->parts,&u->error}) b->check();
    hqa.check();hqb.check();ck(hipHostFree(host),"host release");
    {On remote(2);ck(cudaStreamDestroy(r),"helper release");}
    for(auto e:events) ck(hipEventDestroy(e),"destroy event");
    ck(cudaStreamDestroy(s),"destroy"); puts("SEQUENCE PASS"); return 0;
} catch(const std::exception& e){puts(e.what());return 1;}
