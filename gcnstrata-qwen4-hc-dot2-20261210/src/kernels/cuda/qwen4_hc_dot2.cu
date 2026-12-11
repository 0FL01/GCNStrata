#include "strata/kernels/qwen4_hc_dot2.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::kernels {
namespace {
constexpr int N=2048,D=8192,HC=4,LR=256,Threads=256,Rows=2,Cols=32;
#if defined(STRATA_HIP_GFX906)
__device__ __forceinline__ float sum32(float x) {
    #pragma unroll
    for(int delta=16;delta;delta>>=1)x+=__shfl_xor_sync(0xffffffffu,x,delta);
    return x;
}
__device__ __forceinline__ float sum64(float x) {
    #pragma unroll
    for(int delta=32;delta;delta>>=1)x+=__shfl_xor(x,delta,64);
    return x;
}
__device__ __forceinline__ float sig(float x) { return 1.0f/(1.0f+__expf(-x)); }
__device__ __forceinline__ uint16_t half_bits(float x) {
    union Bits { half h; uint16_t u; } out;out.h=__float2half_rn(x);return out.u;
}
__device__ __forceinline__ float dot2(uint32_t w,uint32_t x,float acc) {
    float out;
    asm("v_dot2_f32_f16 %0, %1, %2, %3" : "=v"(out) : "v"(w),"v"(x),"v"(acc));
    return out;
}
__device__ __forceinline__ float dot8(uint4 w,const uint16_t* x) {
    const uint4 a=*reinterpret_cast<const uint4*>(x);
    float v=dot2(w.x,a.x,0.0f);v=dot2(w.y,a.y,v);
    v=dot2(w.z,a.z,v);return dot2(w.w,a.w,v);
}
struct Window {
    FusedGrArgs a[kFusedGrMaxT];int n;
    __device__ FusedGrArgs row(int k)const{return a[k];}
    __device__ void image(int,int,float)const{}
};
struct Batch {
    FusedGrArgs first;int n;uint16_t* bf;uint16_t* fp;
    __device__ FusedGrArgs row(int k)const {
        FusedGrArgs a=first;
        a.R+=size_t(k)*D;a.R_out+=size_t(k)*D;a.lo+=size_t(k)*LR;
        a.rs+=size_t(k)*HC;a.inject_out+=size_t(k)*HC;a.mixed+=size_t(k)*N;
        return a;
    }
    __device__ void image(int k,int i,float x)const {
        if(bf)bf[size_t(k)*N+i]=bf16_from_f32(x);
        if(fp)fp[size_t(k)*N+i]=half_bits(x);
    }
};
__device__ __forceinline__ float4 residual4(const FusedGrArgs& a,int i,const float* gw) {
    float4 r=*reinterpret_cast<const float4*>(a.R+i);
    if(a.apply) {
        const float4 b=*reinterpret_cast<const float4*>(a.bo_prev+i%N);
        const float g=gw[i/N];
        r.x=fmaf(b.x,g,r.x);r.y=fmaf(b.y,g,r.y);r.z=fmaf(b.z,g,r.z);r.w=fmaf(b.w,g,r.w);
    }
    return r;
}

// Four wave64 output rows per CTA -> 64 down CTAs plus the four injection rows.
// RMS retains the existing 256-thread / eight logical32-warp F32 reduction.
// Re-read R after rs is known, so only packed FP16 X occupies shared memory.
template<class Access>
__global__ __launch_bounds__(Threads) void norm_down(Access rows) {
    __shared__ __align__(16) uint16_t x[Rows][D];
    __shared__ float part[8][HC],rs[HC];
    const int tid=threadIdx.x,lane32=tid&31,warp32=tid>>5;
    const int lane64=tid&63,wave=tid>>6,base=blockIdx.y*Rows;
    const int count=min(Rows,rows.n-base);
    for(int k=0;k<count;++k) {
        const FusedGrArgs a=rows.row(base+k);
        float gw[HC];
        #pragma unroll
        for(int c=0;c<HC;++c)gw[c]=a.apply?2.0f*sig(a.inj_prev[c]/float(HC)):0.0f;
        float ss[HC]={};
        for(int i=tid*4;i<D;i+=Threads*4) {
            const float4 r=residual4(a,i,gw);
            const float sq=r.x*r.x+r.y*r.y+r.z*r.z+r.w*r.w;
            #pragma unroll
            for(int c=0;c<HC;++c)if(c==i/N)ss[c]+=sq;
        }
        #pragma unroll
        for(int c=0;c<HC;++c) {const float v=sum32(ss[c]);if(lane32==0)part[warp32][c]=v;}
        __syncthreads();
        if(tid<HC) {
            float s=0;for(int w=0;w<8;++w)s+=part[w][tid];
            rs[tid]=rsqrtf(s/float(N)+a.eps);
            if(blockIdx.x==0)a.rs[tid]=rs[tid];
        }
        __syncthreads();
        for(int i=tid*4;i<D;i+=Threads*4) {
            const float4 r=residual4(a,i,gw),g=*reinterpret_cast<const float4*>(a.w_norm+i);
            const float scale=rs[i/N];
            x[k][i]=half_bits((r.x*g.x)*scale);x[k][i+1]=half_bits((r.y*g.y)*scale);
            x[k][i+2]=half_bits((r.z*g.z)*scale);x[k][i+3]=half_bits((r.w*g.w)*scale);
        }
        __syncthreads(); // part/rs may be reused by the next token
    }
    const bool injection=blockIdx.x==LR/4;
    const int out=injection?wave:int(blockIdx.x)*4+wave;
    const FusedGrArgs first=rows.row(base);
    if(injection&&!first.w_inject)return;
    const uint16_t* w=(injection?first.w_inject:first.w_down)+size_t(out)*D;
    float acc[Rows]={};
    #pragma unroll 4
    for(int j=lane64;j<D/8;j+=64) {
        const uint4 v=__ldg(reinterpret_cast<const uint4*>(w)+j);
        #pragma unroll
        for(int k=0;k<Rows;++k)if(k<count)acc[k]+=dot8(v,x[k]+j*8);
    }
    #pragma unroll
    for(int k=0;k<Rows;++k)if(k<count) {
        const float s=sum64(acc[k]);
        if(lane64==0) {
            FusedGrArgs a=rows.row(base+k);
            if(injection)a.inject_out[out]=s;
            else {const float v=s/float(HC);a.lo[out]=v/(1.0f+__expf(-v));}
        }
    }
}
struct Q81 {half2 ds;int8_t qs[32];};
static_assert(sizeof(Q81)==36,"native Q8_1 block");
template<class Access>
__global__ __launch_bounds__(Threads) void up_mix(Access rows) {
    __shared__ __align__(16) uint16_t lo[Rows][LR];
    __shared__ float g[Rows][HC][Cols],mixed[Rows][Cols];
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,base=blockIdx.y*Rows;
    const int count=min(Rows,rows.n-base),d0=blockIdx.x*Cols;
    for(int i=tid;i<count*LR;i+=Threads)lo[i/LR][i%LR]=half_bits(rows.row(base+i/LR).lo[i%LR]);
    __syncthreads();
    const FusedGrArgs first=rows.row(base);
    for(int r=warp;r<HC*Cols;r+=8) {
        const int c=r/Cols,d=d0+r%Cols,i=c*N+d;
        const uint4 w=__ldg(reinterpret_cast<const uint4*>(first.w_up+size_t(i)*LR)+lane);
        #pragma unroll
        for(int k=0;k<Rows;++k)if(k<count) {
            const float acc=sum32(dot8(w,lo[k]+lane*8));
            if(lane==0) {
                const FusedGrArgs a=rows.row(base+k);
                float rv=a.R[i];
                if(a.apply) {rv=fmaf(a.bo_prev[d],2.0f*sig(a.inj_prev[c]/float(HC)),rv);a.R_out[i]=rv;}
                g[k][c][r%Cols]=(rv*a.w_norm[i]*a.rs[c])*sig(acc);
            }
        }
    }
    __syncthreads();
    if(tid<count*Cols) {
        const int k=tid/Cols,d=tid%Cols;float v=0;
        #pragma unroll
        for(int c=0;c<HC;++c)v+=g[k][c][d];
        v/=float(HC);mixed[k][d]=v;rows.row(base+k).mixed[d0+d]=v;rows.image(base+k,d0+d,v);
    }
    __syncthreads();
    if(warp<count) {
        const FusedGrArgs a=rows.row(base+warp);
        if(a.q8_mixed) {
            const float xi=mixed[warp][lane];float am=fabsf(xi),sum=xi;
            #pragma unroll
            for(int o=16;o;o>>=1)am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,o));
            #pragma unroll
            for(int o=16;o;o>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,o);
            const float d=q8_1_finite(am/127.0f);
            auto* y=reinterpret_cast<Q81*>(a.q8_mixed)+d0/32;
            y->qs[lane]=q8_1_quant(xi,d,am);if(lane==0)y->ds=q8_1_ds(d,sum);
        }
    }
}
template<class Access>void launch(const Access& a,void* stream) {
    const auto cs=static_cast<cudaStream_t>(stream);
    norm_down<<<dim3(LR/4+1,(a.n+Rows-1)/Rows),Threads,0,cs>>>(a);
    up_mix<<<dim3(N/Cols,(a.n+Rows-1)/Rows),Threads,0,cs>>>(a);
}
#endif
void validate(const FusedGrArgs& a) {
    if(!a.R||!a.R_out||!a.w_norm||!a.w_down||!a.w_up||!a.w_inject||!a.lo||!a.rs||
       !a.inject_out||!a.mixed||a.q8_down||a.q8_up||a.q8_inject||a.s_down||a.s_up||
       (a.apply&&(!a.bo_prev||!a.inj_prev)))throw std::invalid_argument("HC DOT2: main40 FP16 matrix/F32 state contract");
}
} // namespace
bool qwen4_hc_dot2_read_multi(const FusedGrArgs* a,int n,void* stream) {
#if defined(STRATA_HIP_GFX906)
    if(!a||n<1||n>kFusedGrMaxT)throw std::invalid_argument("HC DOT2: window rows1..8 required");
    Window w{};w.n=n;
    for(int k=0;k<n;++k) {
        validate(a[k]);w.a[k]=a[k];
        if(a[k].w_norm!=a[0].w_norm||a[k].w_down!=a[0].w_down||a[k].w_up!=a[0].w_up||
           a[k].w_inject!=a[0].w_inject||bool(a[k].q8_mixed)!=bool(a[0].q8_mixed))
            throw std::invalid_argument("HC DOT2: window matrix/Q8 image mismatch");
    }
    launch(w,stream);return a[0].q8_mixed!=nullptr;
#else
    (void)a;(void)n;(void)stream;throw std::runtime_error("HC DOT2 requires the gfx906 HIP build");
#endif
}
void qwen4_hc_dot2_read_batch(const FusedGrArgs& first,int n,uint16_t* bf,uint16_t* fp,void* stream) {
#if defined(STRATA_HIP_GFX906)
    validate(first);
    if(n<1||first.apply||first.q8_mixed)throw std::invalid_argument("HC DOT2: materialized contiguous prefill rows required");
    launch(Batch{first,n,bf,fp},stream);
#else
    (void)first;(void)n;(void)bf;(void)fp;(void)stream;throw std::runtime_error("HC DOT2 requires the gfx906 HIP build");
#endif
}
} // namespace strata::kernels
