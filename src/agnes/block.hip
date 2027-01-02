#include "block.hpp"
#include "hyper1.hpp"
#include "router.hpp"
#include <cstdlib>
#include <cstring>

namespace agnes {
namespace {
constexpr int Streams=4, Rank=320, Experts=512, Threads=256;
constexpr int Dilation=3, History=3*Dilation, Verify=8, Ring=History+Verify;
static_assert(HC==Streams*H && H==10*Threads && Rank==80*Streams);

__device__ __forceinline__ float sigmoid(float v) { return 1.f/(1.f+__expf(-v)); }
__device__ __forceinline__ float silu(float v) { return v*sigmoid(v); }

// Four wave64s per group. Each call site has its own LDS slots, used once.
__device__ __forceinline__ float sum256(float v, float* slots) {
    int t=threadIdx.x;
#pragma unroll
    for(int d=32;d;d>>=1) v+=__shfl_xor(v,d,64);
    if(!(t&63)) slots[t>>6]=v;
    __syncthreads();
    return (slots[0]+slots[1])+(slots[2]+slots[3]);
}

__device__ __forceinline__ float rms(float ss) { return rsqrtf(ss*(1.f/H)+1.e-6f); }

// On entry to the MLP, commit attention and normalize in the same pass.
template<bool Commit>
__global__ void normalize(const float* hc, const float* weight, float* norm,
                          float* residual, const float* update, const float* inject) {
    int group=blockIdx.x, t=threadIdx.x;
    float a[H/Threads], ss=0;
#pragma unroll
    for(int i=0;i<H/Threads;i++) {
        int j=t+i*Threads, p=group*H+j;
        float v=hc[p];
        if constexpr(Commit) {
            v=fmaf(update[(group/Streams)*H+j],inject[group],v);
            residual[p]=v;
        }
        a[i]=v;
        ss=fmaf(v,v,ss);
    }
    __shared__ float sums[4];
    float inv=rms(sum256(ss,sums));
#pragma unroll
    for(int i=0;i<H/Threads;i++) {
        int j=t+i*Threads;
        norm[group*H+j]=(a[i]*inv)*(1.f+weight[(group%Streams)*H+j]);
    }
}

// Four tiny BF16 rows would otherwise serialize 80 pairs per lane. Give
// each row a full CTA and activate its share of the low-rank projection.
template<bool Inject>
__global__ void activate(float* low, const unsigned* weights, const float2* norm, float* inject) {
    int group=blockIdx.x, t=threadIdx.x;
    if(t<Rank/Streams) {
        int i=group*(Rank/Streams)+t;
        low[i]=silu(low[i]*0.25f);
    }
    if constexpr(Inject) {
        float dot=0;
#pragma unroll
        for(int i=t;i<HC/2;i+=Threads) {
            unsigned b=weights[(group%Streams)*(HC/2)+i];
            float2 a=norm[(group/Streams)*(HC/2)+i];
            dot=fmaf(__uint_as_float(b<<16),a.x,dot);
            dot=fmaf(__uint_as_float(b&0xffff0000u),a.y,dot);
        }
        __shared__ float sums[4];
        float v=sum256(dot,sums);
        if(!t) inject[group]=2.f*sigmoid(v*0.25f);
    }
}

template<bool Weighted>
__global__ void combine(const float* hc, const float* logits, float* dst, int stride) {
    int j=blockIdx.x*Threads+threadIdx.x, start=blockIdx.y*HC+j;
    float v=0;
#pragma unroll
    for(int s=0;s<Streams;s++) {
        int i=start+s*H;
        if constexpr(Weighted) v=fmaf(hc[i],sigmoid(logits[i]),v);
        else v+=hc[i];
    }
    dst[blockIdx.y*stride+j]=v*0.25f;
}

void hyper(Run r, Weights w, const float* hc, float* x, float* inject, float* commit=nullptr) {
    const char* fused=std::getenv("AGNES_HYPER");
    if(r.n==1 && fused && !std::strcmp(fused,"fused"))
        return hyper1(r,w,hc,x,inject,commit);
    int groups=r.n*Streams;
    auto* norm=r.tmp.take(r.n*HC);
    auto* low=r.tmp.take(r.n*Rank);
    auto* logits=r.tmp.take(r.n*HC);
    auto* scale=w.vec("hc_norm.weight");
    if(commit)
        normalize<true><<<groups,Threads,0,r.stream>>>(hc,scale,norm,commit,x,inject);
    else
        normalize<false><<<groups,Threads,0,r.stream>>>(hc,scale,norm,nullptr,nullptr,nullptr);
    linear(r,w.mat("input_mix_weight_down.weight"),norm,low);
    if(inject) {
        Mat b=w.mat("block_inject_weight.weight");
        if(b.bits!=16 || b.in!=HC || b.out!=Streams) throw std::invalid_argument("invalid injection matrix");
        activate<true><<<groups,Threads,0,r.stream>>>(low,static_cast<const unsigned*>(b.data),
                                                     reinterpret_cast<const float2*>(norm),inject);
    } else {
        activate<false><<<groups,Threads,0,r.stream>>>(low,nullptr,nullptr,nullptr);
    }
    linear(r,w.mat("input_mix_weight_up.weight"),low,logits);
    combine<true><<<dim3(H/Threads,r.n),Threads,0,r.stream>>>(norm,logits,x,H);
    check(hipGetLastError());
}

// Renormalized top-k softmax only needs the selected logits. One wave
// keeps all 512 candidates in registers. Break exact ties by lower ID.
__global__ void select_routes(const float* logits, int* routes, float* scores) {
    constexpr float floor=-3.402823466e38f;
    int row=blockIdx.x, lane=threadIdx.x;
    float a[Experts/64];
#pragma unroll
    for(int i=0;i<Experts/64;i++) a[i]=logits[row*Experts+64*i+lane];
    float peak=0, total=0, mine=0;
    for(int k=0;k<K;k++) {
        float best=a[0];
        int id=lane;
#pragma unroll
        for(int i=1;i<Experts/64;i++) {
            if(a[i]>best) { best=a[i]; id=64*i+lane; }
        }
        float top=best;
#pragma unroll
        for(int d=32;d;d>>=1) top=fmaxf(top,__shfl_xor(top,d,64));
        int winner=best==top?id:Experts;
#pragma unroll
        for(int d=32;d;d>>=1) winner=min(winner,__shfl_xor(winner,d,64));
#pragma unroll
        for(int i=0;i<Experts/64;i++) if(64*i+lane==winner) a[i]=floor;
        if(!k) peak=top;
        float p=__expf(top-peak);
        total+=p;
        if(lane==k) { routes[row*K+k]=winner; mine=p; }
    }
    if(lane<K) scores[row*K+lane]=mine/total;
}

__global__ void swiglu(float* gate, const float* up, int count) {
    int i=blockIdx.x*Threads+threadIdx.x;
    if(i<count) gate[i]=silu(gate[i])*up[i];
}

__global__ void finish_mlp(float* hc, const float* expert, const float* shared,
                           const float* gate, const float* inject) {
    int row=blockIdx.y, j=blockIdx.x*Threads+threadIdx.x, i=row*H+j;
    float v=fmaf(shared[i],sigmoid(gate[row]),expert[i]);
#pragma unroll
    for(int s=0;s<Streams;s++) {
        int g=row*Streams+s;
        hc[g*H+j]=fmaf(v,inject[g],hc[g*H+j]);
    }
}

// Each group is one query/key pair over H channels. Keep the two RMS
// factors outside the dot, then normalize the gated value for convolution.
__global__ void ple_gate(const float* hc, float* keys, const float* value, const float* wk,
                         const float* wq, const float* wc, float* normalized) {
    int g=blockIdx.x, t=threadIdx.x, offset=(g%Streams)*H;
    float kk=0, qq=0, dot=0;
#pragma unroll
    for(int i=0;i<H/Threads;i++) {
        int j=t+i*Threads;
        float k=keys[g*H+j], q=hc[g*H+j];
        kk=fmaf(k,k,kk);
        qq=fmaf(q,q,qq);
        dot=fmaf(k*(1.f+wk[offset+j]),q*(1.f+wq[offset+j]),dot);
    }
    __shared__ float sums[4][4];
    float ik=rms(sum256(kk,sums[0]));
    float iq=rms(sum256(qq,sums[1]));
    float z=sum256(dot,sums[2])*ik*iq*rsqrtf(float(H));
    float gate=sigmoid(z==0.f?0.f:copysignf(sqrtf(fmaxf(fabsf(z),1.e-6f)),z));
    float a[H/Threads], ss=0;
#pragma unroll
    for(int i=0;i<H/Threads;i++) {
        int j=t+i*Threads;
        float v=value[(g/Streams)*H+j]*gate;
        a[i]=v;
        keys[g*H+j]=v;
        ss=fmaf(v,v,ss);
    }
    float inv=rms(sum256(ss,sums[3]));
#pragma unroll
    for(int i=0;i<H/Threads;i++) {
        int j=t+i*Threads;
        normalized[g*H+j]=(a[i]*inv)*(1.f+wc[offset+j]);
    }
}

__global__ void ple_conv(float* hc, const float* gated, const float* norm,
                         const float* ring, const float4* taps, int pos) {
    int j=blockIdx.x*Threads+threadIdx.x, row=blockIdx.y, i=row*HC+j;
    float4 w=taps[j];
    auto sample=[&](int lag) {
        int t=row-lag;
        if(t>=0) return norm[t*HC+j];
        if(pos+t<0) return 0.f;
        return ring[((pos+t)%Ring)*HC+j];
    };
    float v=w.x*sample(History);
    v=fmaf(w.y,sample(2*Dilation),v);
    v=fmaf(w.z,sample(Dilation),v);
    v=fmaf(w.w,norm[i],v);
    hc[i]+=gated[i]+silu(v);
}

// Publish only after all readers finish. The extra eight slots preserve
// the previous nine inputs even when the entire verify batch is rejected.
__global__ void ple_publish(float* ring, const float* norm, int pos, int n) {
    int j=blockIdx.x*Threads+threadIdx.x, row=n-1-blockIdx.y;
    ring[((pos+row)%Ring)*HC+j]=norm[row*HC+j];
}
} // namespace

void block(Run r, Weights w, int layer, float* hc, void* state, int capacity, Bank gu, Bank down) {
    int n=r.n;
    auto* x=r.tmp.take(n*H);
    auto* inject=r.tmp.take(n*Streams);
    r.mark(Marks::Begin);
    hyper(r,{w.impl,w.prefix+"attn_hyper_connection."},hc,x,inject);
    r.mark(Marks::AttnHC);
    // Both attention paths finish consuming x before their output projection.
    if(layer%4==3) qsa(r,w,state,capacity,x,x);
    else gdn(r,w,state,x,x);
    r.mark(Marks::Attention);
    hyper(r,{w.impl,w.prefix+"mlp_hyper_connection."},hc,x,inject,hc);

    r.mark(Marks::MlpHC);
    w.prefix+="mlp.";
    auto* ids=r.tmp.take<int>(n*K);
    auto* scores=r.tmp.take(n*K);
    auto* expert=r.tmp.take(n*H);
    {
        Run tmp=r;
        auto* logits=tmp.tmp.take(n*Experts);
        Mat router=w.mat("gate.weight");
        const char* mode=std::getenv("AGNES_ROUTER");
        if(mode && std::strcmp(mode,"fast")==0 && r.n>1 && (r.n<=6 || r.n>8)) router_fast(tmp,router,x,logits);
        else linear(tmp,router,x,logits);
        select_routes<<<n,64,0,r.stream>>>(logits,ids,scores);
    }
    r.mark(Marks::Routing);
    routed(r,gu,down,x,ids,scores,expert);
    r.mark(Marks::Experts);
    auto* scalar=r.tmp.take(n);
    auto* shared=r.tmp.take(n*H);
    auto* gate=r.tmp.take(n*FF);
    auto* up=r.tmp.take(n*FF);
    fan(r,x,{{w.mat("shared_expert_gate.weight"),scalar},
             {w.mat("shared_expert.gate_proj.weight"),gate},
             {w.mat("shared_expert.up_proj.weight"),up}});
    swiglu<<<(n*FF+Threads-1)/Threads,Threads,0,r.stream>>>(gate,up,n*FF);
    linear(r,w.mat("shared_expert.down_proj.weight"),gate,shared);
    finish_mlp<<<dim3(H/Threads,n),Threads,0,r.stream>>>(hc,expert,shared,scalar,inject);
    r.mark(Marks::Shared);
    check(hipGetLastError());
}

void mixer(Run r, Weights w, const float* hc, float* x) {
    w.prefix+="hyper_connection_mixer.";
    hyper(r,w,hc,x,nullptr);
}

void tap(Run r, const float* hc, float* taps, int index) {
    if(index<0 || index>=5) throw std::invalid_argument("invalid Agnes tap");
    combine<false><<<dim3(H/Threads,r.n),Threads,0,r.stream>>>(hc,nullptr,taps+index*H,5*H);
    check(hipGetLastError());
}

size_t ple_bytes() { return Ring*HC*sizeof(float); }

void ple(Run r, Weights w, float* hc, void* state, const float* embeddings) {
    int n=r.n;
    if(!state || n<1 || n>MAX_BATCH || r.pos<0 || (r.verify && n>Verify))
        throw std::invalid_argument("invalid Agnes PLE window");
    w.prefix+="ple.";
    auto* ring=static_cast<float*>(state);
    auto* keys=r.tmp.take(n*HC);
    auto* value=r.tmp.take(n*H);
    auto* norm=r.tmp.take(n*HC);
    linear(r,w.mat("key_proj.weight"),embeddings,keys);
    linear(r,w.mat("value_proj.weight"),embeddings,value);
    ple_gate<<<n*Streams,Threads,0,r.stream>>>(hc,keys,value,w.vec("norm_key.weight"),
        w.vec("norm_query.weight"),w.vec("norm_conv.weight"),norm);
    auto* taps=reinterpret_cast<const float4*>(w.vec("conv1d.weight"));
    ple_conv<<<dim3(HC/Threads,n),Threads,0,r.stream>>>(hc,keys,norm,ring,taps,r.pos);
    int keep=n<History?n:History;
    ple_publish<<<dim3(HC/Threads,keep),Threads,0,r.stream>>>(ring,norm,r.pos,n);
    check(hipGetLastError());
}
} // namespace agnes
