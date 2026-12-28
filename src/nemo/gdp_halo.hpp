#pragma once
// Included inside nemo. GPU1 keeps all recurrence, route and output work.
// Move K, plus V where there is an independent expert route to hide the
// larger round trip. Same row labels, full plane strides and packed panels.
namespace halo_detail {
using namespace gdp_detail;
constexpr int kv=nk+steps*nv;
static_assert(nq%q8i::fused_rows==0 && nk%q8i::fused_rows==0 && kv%q8i::fused_rows==0);
__global__ void owner(int skip,const void* wq,const void* wv,const void* wd,const void* wb,
                      const void* wg,const float* x,float* raw) {
    const int base=blockIdx.x*q8i::fused_rows;
    project_rows(base<nq ? base : base+skip,wq,nullptr,wv,wd,wb,wg,x,
                 raw,raw+channels,raw+channels+heads,raw+token_words-nv);
}
__global__ void helper(const void* wk,const void* wv,const float* x,float* out) {
    const int base=blockIdx.x*q8i::fused_rows;
    if (base<nk) q8i::fused<true>(wk,x,out,nk,base);
    else q8i::fused<true>(wv,x,out+nk,steps*nv,base-nk);
}
}

struct GdpHalo {
    struct Part {
        const void *k=nullptr,*v=nullptr;
        hipEvent_t sent{},returned{};
        int rows() const { return v ? halo_detail::kv : gdp_detail::nk; }
    };
    static constexpr int first=architecture::cuts[1],last=architecture::cuts[2];
    Part parts[last-first];
    hipStream_t peer{}; // existing S3 queue, not its draft or head queue
    float *mail=nullptr,*input=nullptr,*result=nullptr;
    long roots=0,calls=0;
    size_t bytes=0;
    bool owns(int idx) const { return idx>=first && idx<last && parts[idx-first].k; }
    GdpHalo()=default;
    GdpHalo(const GdpHalo&)=delete;
    ~GdpHalo() { // Helix drained both devices before destruction
        for (auto& p:parts) {
            if (p.sent) (void)hipEventDestroy(p.sent);
            if (p.returned) (void)hipEventDestroy(p.returned);
        }
        if (mail) (void)hipHostFree(mail);
    }
    // Copy the already packed device planes once at startup. No second
    // GGUF scan, peer mapping, expert replica or persistent staging slab.
    template<class Blocks> void open(const Blocks& blocks,Layer& storage,hipStream_t stream) {
        using namespace halo_detail;
        constexpr size_t row=width/32*sizeof(QBlock), chunk=4u<<20;
        auto buf=std::make_unique<unsigned char[]>(chunk);
        HIP_OK(hipSetDevice(3));
        peer=stream;
        input=storage.alloc(width);
        result=storage.alloc(kv);
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&mail),(width+kv)*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        size_t free=0,total=0;
        HIP_OK(hipMemGetInfo(&free,&total));
        auto mirror=[&](const void* src,size_t n) {
            auto* dst=static_cast<unsigned char*>(storage.reserve(n));
            for (size_t i=0;i<n;i+=chunk) {
                const size_t count=std::min(chunk,n-i);
                HIP_OK(hipSetDevice(1));
                HIP_OK(hipMemcpy(buf.get(),static_cast<const unsigned char*>(src)+i,count,hipMemcpyDeviceToHost));
                HIP_OK(hipSetDevice(3));
                HIP_OK(hipMemcpy(dst+i,buf.get(),count,hipMemcpyHostToDevice));
            }
            bytes+=n;
            return dst;
        };
        // Prefer late blocks if HBM is tight: less overlap with MTP on GPU3.
        for (int i=last-1;i>=first;--i) {
            const auto& b=*blocks.at(i-first);
            if (!b.gdp) continue;
            if (b.idx!=i || !storage.prefix.empty()) throw std::logic_error("Halo plane owner");
            if (bytes+row*(b.moe ? kv : nk)+(256u<<20)>free) continue;
            auto& p=parts[i-first];
            p.k=mirror(b.gdp->wk,row*nk);
            if (b.moe) p.v=mirror(b.gdp->wv,row*steps*nv);
            HIP_OK(hipEventCreateWithFlags(&p.returned,hipEventDisableTiming));
            HIP_OK(hipSetDevice(1));
            HIP_OK(hipEventCreateWithFlags(&p.sent,hipEventDisableTiming));
            HIP_OK(hipSetDevice(3));
        }
        if (!bytes) throw std::runtime_error("Halo: no GPU3 headroom");
        std::cerr<<"d19 halo gpu3_weight_bytes="<<bytes<<" blocks=";
        for (int i=first;i<last;++i) if (owns(i)) std::cerr<<i<<',';
        std::cerr<<std::endl;
    }
    struct OnPeer {
        OnPeer() { HIP_OK(hipSetDevice(3)); }
        ~OnPeer() { (void)hipSetDevice(1); }
    };
    // Every wait is submitted after its producer event. Keep system fences
    // on both coherent writes. The next send follows the previous receive
    // on S1, so a single pair of rows suffices for the whole root.
    static void transfer(float* dst,const float* src,int words,hipStream_t s,hipEvent_t event=nullptr) {
        int count=words/4;
        auto* to=reinterpret_cast<float4*>(dst);
        auto* from=reinterpret_cast<const float4*>(src);
        relay<<<(count+255)/256,256,0,s>>>(to,from,count);
        HIP_OK(hipGetLastError());
        if (event) HIP_OK(hipEventRecord(event,s));
    }
    void send(int idx,const float* x,hipStream_t s) {
        auto& p=parts[idx-first];
        transfer(mail,x,width,s,p.sent);
        OnPeer selected;
        HIP_OK(hipStreamWaitEvent(peer,p.sent,0));
        transfer(input,mail,width,peer);
        halo_detail::helper<<<p.rows()/q8i::fused_rows,512,0,peer>>>(p.k,p.v,input,result);
        HIP_OK(hipGetLastError());
        transfer(mail+width,result,p.rows(),peer,p.returned);
    }
    void finish(int idx,GDP& g,const float* x,float* y,hipStream_t s) {
        const auto& p=parts[idx-first];
        halo_detail::owner<<<(gdp_detail::integer_rows-p.rows())/q8i::fused_rows,512,0,s>>>(
            p.rows(),g.wq,g.wv,g.wd,g.wb,g.wg,x,g.slot);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamWaitEvent(s,p.returned,0));
        transfer(g.slot+gdp_detail::nq,mail+width,p.rows(),s);
        g.token(x,y,s,g.slot,true);
        ++calls;
    }
};
