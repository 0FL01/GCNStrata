#pragma once
// Inside nemo::q8i. One reusable stage-local image of the singleton input.
// This is not a second weight layout. In particular it works for the K384
// dense Down on both edge cards without a replica or a split-K reduction.
namespace quick {
// Cumulative isolation: edge = Lite, dense and relays; front also
// switches the GDP banks; 1 additionally switches the shared FFNs.
enum class Mode { off, edge, front, all };
inline Mode mode() {
    static const Mode value=[] {
        const char* p=std::getenv("NEMO_D21_QUICK");
        if(!p || !mi50_plan()) return Mode::off;
        const std::string_view flag=p;
        if(flag=="1") return Mode::all;
        if(flag=="front") return Mode::front;
        if(flag=="edge") return Mode::edge;
        return Mode::off;
    }();
    return value;
}
constexpr int threads=128, rows=8;
// One half-wave consumes two output rows. Adjacent lanes read adjacent
// int4s in BOTH code planes. Replicate neither the scale nor the digits.
template<int K>
__global__ void pack_one(const F* x,I* packed) {
    const int t=blockIdx.x*128+threadIdx.x;
    if(t>=8*K) return;
    unsigned q;
    float scale;
    byte_digits(x[t],q,scale);
    const int k=t/8;
    reinterpret_cast<unsigned*>(packed)[(t&4)*K+4*k+(t&3)]=q;
    if(!(t&7)) reinterpret_cast<float*>(packed+2*K)[k]=scale;
}

// A streaming pair shares each 36-byte input across two independent dot
// chains. No CTA-wide wait, no LDS and (for Dense Down) no 1024-thread
// workgroup retaining a 12K activation. Limit outstanding strips so the
// unrolled K384 loop cannot make twelve pairs of payloads live at once.
template<int K,class Op=Plain>
__device__ __forceinline__ void pair(const void* weights,const I* packed,float* out,int m,int base) {
    static_assert(K%32==0 && threads/32*2==rows);
    const I* w=static_cast<const I*>(weights);
    const auto* d=reinterpret_cast<const __half*>(w+2*m*K);
    const auto* sc=reinterpret_cast<const float*>(packed+2*K);
    const int lane=threadIdx.x%32, row=base+2*(threadIdx.x/32);
    float a=0,b=0;
#pragma unroll
    for(int p=0;p<K/32;++p) {
        const int k=p*32+lane,i=row*K+k;
        const I x=packed[k],y=packed[K+k];
        const float s=sc[k];
        a=update(w[i],w[m*K+i],__half2float(d[i]),x,y,s,a);
        b=update(w[i+K],w[m*K+i+K],__half2float(d[i+K]),x,y,s,b);
        if constexpr(K>=128) if((p&1) && p+1<K/32) __builtin_amdgcn_sched_barrier(0);
    }
    a=leader_sum<true>(a);
    b=leader_sum<true>(b);
    if(!lane) { out[row]=Op::out(a); out[row+1]=Op::out(b); }
}

template<int K,class Op>
__global__ __launch_bounds__(threads) void project_pair(const void* w,const I* packed,float* y,int m) {
    pair<K,Op>(w,packed,y,m,blockIdx.x*rows);
}
template<int K>
inline void pack(const float* x,I* packed,hipStream_t s) {
    static_assert(K%16==0 && K<=384);
    pack_one<K><<<K/16,128,0,s>>>(reinterpret_cast<const F*>(x),packed);
    HIP_OK(hipGetLastError());
}
template<int K,class Op=Plain>
inline void project(const void* w,const float* x,float* y,int m,I* packed,hipStream_t s) {
    pack<K>(x,packed,s);
    project_pair<K,Op><<<m/rows,threads,0,s>>>(w,packed,y,m);
    HIP_OK(hipGetLastError());
}
} // namespace quick
