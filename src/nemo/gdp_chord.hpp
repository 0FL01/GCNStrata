#pragma once
// Included inside nemo. One masked Helix root at a time. GPU0 retains all
// state and a complete copy of K: neither deadline is a correctness bound.
namespace chord_detail {
using gdp_detail::nk;
constexpr int inputs=6, stripes=48, span=nk/stripes;
static_assert(width==inputs*128*4 && nk==stripes*span && span%q8i::fused_rows==0);
struct alignas(128) Door { unsigned tag; };
struct Mail {
    float x[width],k[nk];
    Door input[inputs],result[stripes];
};
// All producers fence their own writes before the CTA leader releases.
__device__ void publish(Door& d,unsigned tag) {
    __threadfence_system();
    __syncthreads();
    if (!threadIdx.x) __hip_atomic_store(&d.tag,tag,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
}
// Only the leader polls, only a remote writer, never another CTA on this
// device. An odd tag is an explicit decline, zero/older tags mean not yet.
template<int budget> __device__ bool receive(Door& d,unsigned tag) {
    bool ok=true;
    if (!threadIdx.x) {
        unsigned seen=0;
        for (int i=0;i<budget && seen<tag;++i)
            seen=__hip_atomic_load(&d.tag,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);
        ok=seen==tag;
    }
    return !__syncthreads_or(!ok);
}
__global__ void send_x(Mail* m,unsigned tag,const float4* x) {
    int i=blockIdx.x*128+threadIdx.x;
    reinterpret_cast<float4*>(m->x)[i]=x[i];
    publish(m->input[blockIdx.x],tag);
}
__global__ void load_x(Mail* m,unsigned tag,float4* x,unsigned* valid) {
    int i=blockIdx.x*128+threadIdx.x;
    bool ok=receive<1024>(m->input[blockIdx.x],tag);
    if (!threadIdx.x) valid[blockIdx.x]=ok;
    if (ok) x[i]=reinterpret_cast<const float4*>(m->x)[i];
}
__global__ void project_k(const void* w,const float* x,float* k,const unsigned* valid) {
    for (int i=0;i<inputs;++i) if (!valid[i]) return;
    q8i::fused<true>(w,x,k,nk,blockIdx.x*q8i::fused_rows);
}
__global__ void send_k(Mail* m,unsigned tag,const float* k,const unsigned* valid) {
    bool ok=true;
    for (int i=0;i<inputs;++i) ok &= bool(valid[i]);
    int j=blockIdx.x*span+threadIdx.x;
    if (ok) m->k[j]=k[j];
    publish(m->result[blockIdx.x],tag+unsigned(!ok));
}
__global__ void join_k(Mail* m,unsigned tag,const void* w,const float* x,float* k,unsigned* missed) {
    const int base=blockIdx.x*span;
    if (receive<32>(m->result[blockIdx.x],tag)) {
        if (threadIdx.x<span) k[base+threadIdx.x]=m->k[base+threadIdx.x];
        return;
    }
    if (!threadIdx.x) atomicAdd(missed,1u);
    // Identical 16-row panels. Don't overwrite LDS until all eight waves
    // have finished reading the preceding panel.
#pragma unroll 1
    for (int j=0;j<span;j+=q8i::fused_rows) {
        q8i::fused<true>(w,x,k,nk,base+j);
        __syncthreads();
    }
}
}

struct GdpChord {
    const void* weights[architecture::cuts[1]]={};
    chord_detail::Mail* mail=nullptr;
    hipStream_t peer{};
    hipEvent_t retired[2]={};
    float *x=nullptr,*k=nullptr;
    unsigned *valid=nullptr,*missed=nullptr,tag=0;
    bool sealed=true;
    long calls=0,busy=0;
    GdpChord()=default;
    GdpChord(const GdpChord&)=delete;
    ~GdpChord() { // Helix has joined and synchronized both devices
        for (auto e:retired) if (e) (void)hipEventDestroy(e);
        if (mail) (void)hipHostFree(mail);
    }
    void open(Layer& local,Layer& storage,hipStream_t stream) {
        using namespace chord_detail;
        HIP_OK(hipSetDevice(0));
        missed=static_cast<unsigned*>(local.reserve(sizeof(unsigned)));
        HIP_OK(hipMemset(missed,0,sizeof(unsigned)));
        HIP_OK(hipEventCreateWithFlags(&retired[0],hipEventDisableTiming));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&mail),architecture::cuts[1]*sizeof(Mail),
                             hipHostMallocPortable|hipHostMallocCoherent|hipHostMallocMapped));
        std::memset(mail,0,architecture::cuts[1]*sizeof(Mail));
        HIP_OK(hipSetDevice(2));
        HIP_OK(hipEventCreateWithFlags(&retired[1],hipEventDisableTiming));
        peer=stream;
        x=storage.alloc(width);
        k=storage.alloc(nk);
        valid=static_cast<unsigned*>(storage.reserve(inputs*sizeof(unsigned)));
        for (int i=1;i<architecture::cuts[1];++i)
            if (architecture::graph.blocks[i].mixer==architecture::Mixer::GDP)
                weights[i]=storage.get("blk."+std::to_string(i)+".gdp_k.weight");
    }
    // Only the S0 worker issues. Even a cut or redrawn root can leave a
    // late reader/writer. Never reuse its mail until BOTH streams retire;
    // skip this root instead of waiting. An exception leaves it unsealed.
    bool begin() {
        if (!sealed || tag==~1u) return false;
        if (tag) for (auto e:retired) {
            auto status=hipEventQuery(e);
            if (status==hipErrorNotReady) { (void)hipGetLastError(); ++busy; return false; }
            HIP_OK(status);
        }
        sealed=false;
        tag+=2;
        return true;
    }
    // The S0 worker survives a failed pass. Restore its device on errors too.
    struct OnPeer {
        OnPeer() { HIP_OK(hipSetDevice(2)); }
        ~OnPeer() { (void)hipSetDevice(0); }
    };
    void end(hipStream_t s) {
        HIP_OK(hipEventRecord(retired[0],s));
        OnPeer selected;
        HIP_OK(hipEventRecord(retired[1],peer));
        sealed=true;
    }
    void send(int idx,const float* local,hipStream_t s) {
        using namespace chord_detail;
        auto* m=mail+idx;
        send_x<<<inputs,128,0,s>>>(m,tag,reinterpret_cast<const float4*>(local));
        HIP_OK(hipGetLastError());
        OnPeer selected;
        load_x<<<inputs,128,0,peer>>>(m,tag,reinterpret_cast<float4*>(x),valid);
        HIP_OK(hipGetLastError());
        project_k<<<nk/q8i::fused_rows,512,0,peer>>>(weights[idx],x,k,valid);
        HIP_OK(hipGetLastError());
        send_k<<<stripes,span,0,peer>>>(m,tag,k,valid);
        HIP_OK(hipGetLastError());
    }
    void join(int idx,GDP& g,const float* local,float* y,hipStream_t s) {
        using namespace gdp_detail;
        auto* raw=g.slot;
        project<true><<<(integer_rows-nk)/q8i::fused_rows,512,0,s>>>(
            g.wq,nullptr,g.wv,g.wd,g.wb,g.wg,local,raw,raw+channels,raw+channels+heads,raw+token_words-nv);
        HIP_OK(hipGetLastError());
        chord_detail::join_k<<<chord_detail::stripes,512,0,s>>>(mail+idx,tag,g.wk,local,raw+nq,missed);
        HIP_OK(hipGetLastError());
        g.token(local,y,s,raw,true); // projection already materialized, as for a memo hit
        ++calls;
    }
};
