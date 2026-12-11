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
// Pack once per original row/head. The two float4 contributions per thread,
// logical32 XOR reduction and eight-part sum are the retained norm_down order.
template<class Access>
__global__ __launch_bounds__(Threads) void norm_pack_once(Access rows,uint16_t* packed) {
    __shared__ float part[8],scale;
    const int tid=threadIdx.x,c=blockIdx.y,k=blockIdx.x;
    const FusedGrArgs a=rows.row(k);
    const float gw=a.apply?2.0f*sig(a.inj_prev[c]/float(HC)):0.0f;
    float4 r[2],g[2];float ss=0;
    #pragma unroll
    for(int q=0;q<2;++q) {
        const int i=c*N+tid*4+q*Threads*4;
        r[q]=*reinterpret_cast<const float4*>(a.R+i);
        if(a.apply) {
            const float4 b=*reinterpret_cast<const float4*>(a.bo_prev+i%N);
            r[q].x=fmaf(b.x,gw,r[q].x);r[q].y=fmaf(b.y,gw,r[q].y);
            r[q].z=fmaf(b.z,gw,r[q].z);r[q].w=fmaf(b.w,gw,r[q].w);
        }
        g[q]=*reinterpret_cast<const float4*>(a.w_norm+i);
        const float sq=r[q].x*r[q].x+r[q].y*r[q].y+r[q].z*r[q].z+r[q].w*r[q].w;
        ss+=sq;
    }
    const float v=sum32(ss);if((tid&31)==0)part[tid>>5]=v;
    __syncthreads();
    if(tid==0){float s=0;for(int w=0;w<8;++w)s+=part[w];scale=rsqrtf(s/float(N)+a.eps);a.rs[c]=scale;}
    __syncthreads();
    #pragma unroll
    for(int q=0;q<2;++q) {
        const int i=c*N+tid*4+q*Threads*4;
        const uint32_t x=uint32_t(half_bits((r[q].x*g[q].x)*scale))|
                         (uint32_t(half_bits((r[q].y*g[q].y)*scale))<<16);
        const uint32_t y=uint32_t(half_bits((r[q].z*g[q].z)*scale))|
                         (uint32_t(half_bits((r[q].w*g[q].w)*scale))<<16);
        *reinterpret_cast<uint2*>(packed+size_t(k)*D+i)=make_uint2(x,y);
    }
}

// A row keeps the exact lane64 chunk order of the retained entry. Only the
// operand producer/storage changes; no K-split or reassociated partial sum.
template<class Access, int BatchRows=Rows>
__global__ __launch_bounds__(Threads) void down_packed_tiles(Access rows,const uint16_t* packed) {
    constexpr int Tile=2048,Q=Tile/(64*8);
    __shared__ __align__(16) uint16_t x[BatchRows][Tile];
    const int tid=threadIdx.x,lane=tid&63,wave=tid>>6,base=blockIdx.y*BatchRows;
    const int count=min(BatchRows,rows.n-base);
    const bool injection=blockIdx.x==LR/4;
    const int out=injection?wave:int(blockIdx.x)*4+wave;
    const FusedGrArgs first=rows.row(base);
    const uint16_t* w=(injection?first.w_inject:first.w_down)+size_t(out)*D;
    float acc[BatchRows]={};
    for(int kt=0;kt<D;kt+=Tile) {
        uint4 wv[Q];
        #pragma unroll
        for(int q=0;q<Q;++q)wv[q]=__ldg(reinterpret_cast<const uint4*>(w+kt)+lane+q*64);
        for(int i=tid;i<count*(Tile/8);i+=Threads) {
            const int k=i/(Tile/8),chunk=i%(Tile/8);
            const uint4 v=*reinterpret_cast<const uint4*>(packed+size_t(base+k)*D+kt+chunk*8);
            *reinterpret_cast<uint4*>(x[k]+chunk*8)=v;
        }
        __syncthreads();
        #pragma unroll
        for(int q=0;q<Q;++q) {
            #pragma unroll
            for(int k=0;k<BatchRows;++k)if(k<count)acc[k]+=dot8(wv[q],x[k]+(lane+q*64)*8);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int k=0;k<BatchRows;++k)if(k<count) {
        const float s=sum64(acc[k]);
        if(lane==0){const FusedGrArgs a=rows.row(base+k);
            if(injection)a.inject_out[out]=s;
            else {const float v=s/float(HC);a.lo[out]=v/(1.0f+__expf(-v));}}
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
// One eight-lane group owns one complete output row. Four independent weight
// vectors and epilogue operands are issued before the lo dependency is consumed.
// Folding the old XOR16/XOR8 stages locally retains the canonical XOR32 tree;
// XOR4/2/1 are the only cross-lane reductions. There is no serial output loop.
template<class Access, int BatchRows=Rows>
__global__ __launch_bounds__(Threads) void up_rows8(Access rows) {
    constexpr int TileCols=8;
    static_assert(HC*TileCols*8==Threads);
    __shared__ __align__(16) uint16_t lo[BatchRows][LR];
    __shared__ float gates[BatchRows][HC][TileCols];
    const int tid=threadIdx.x,lane=tid&7,group=tid>>3,base=blockIdx.y*BatchRows;
    const int count=min(BatchRows,rows.n-base),d0=blockIdx.x*TileCols;
    const int c=group/TileCols,col=group%TileCols,d=d0+col,i=c*N+d;
    const FusedGrArgs first=rows.row(base);
    const auto* weight=reinterpret_cast<const uint4*>(first.w_up+size_t(i)*LR);
    uint4 w[4];
    #pragma unroll
    for(int q=0;q<4;++q)w[q]=__ldg(weight+lane+8*q);
    float rv=0,wn=0,scale=0,bo=0,previous_gate=0;
    bool apply=false;
    if(lane<count) {
        const FusedGrArgs a=rows.row(base+lane);
        rv=a.R[i];wn=a.w_norm[i];scale=a.rs[c];apply=a.apply;
        if(apply){bo=a.bo_prev[d];previous_gate=2.0f*sig(a.inj_prev[c]/float(HC));}
    }
    for(int j=tid;j<count*LR;j+=Threads)
        lo[j/LR][j%LR]=half_bits(rows.row(base+j/LR).lo[j%LR]);
    __syncthreads();
    float mine=0;
    #pragma unroll
    for(int k=0;k<BatchRows;++k)if(k<count) {
        const float p0=dot8(w[0],lo[k]+lane*8);
        const float p1=dot8(w[1],lo[k]+(lane+8)*8);
        const float p2=dot8(w[2],lo[k]+(lane+16)*8);
        const float p3=dot8(w[3],lo[k]+(lane+24)*8);
        float sum=(p0+p2)+(p1+p3);
        #pragma unroll
        for(int delta=4;delta;delta>>=1)sum+=__shfl_xor(sum,delta,64);
        if(lane==k)mine=sum;
    }
    if(lane<count) {
        const FusedGrArgs a=rows.row(base+lane);
        if(apply){rv=fmaf(bo,previous_gate,rv);a.R_out[i]=rv;}
        gates[lane][c][col]=((rv*wn)*scale)*sig(mine);
    }
    __syncthreads();
    if(tid<count*TileCols) {
        const int k=tid/TileCols,col=tid%TileCols;float sum=0;
        #pragma unroll
        for(int head=0;head<HC;++head)sum+=gates[k][head][col];
        const float out=sum/float(HC);
        rows.row(base+k).mixed[d0+col]=out;rows.image(base+k,d0+col,out);
    }
}

// A TileCols8 producer cannot own a whole Q8_1 group. An explicitly timed
// stream-ordered image node reads completed canonical mixed values; it never
// relies on a cross-CTA last-writer counter or an unowned allocation.
__global__ __launch_bounds__(Threads) void up_rows8_q81(Window rows) {
    const int logical=blockIdx.x*(Threads/32)+(threadIdx.x>>5),lane=threadIdx.x&31;
    if(logical>=rows.n*(N/32))return;
    const int k=logical/(N/32),block=logical%(N/32);
    const FusedGrArgs a=rows.row(k);
    const float xi=a.mixed[block*32+lane];float am=fabsf(xi),sum=xi;
    #pragma unroll
    for(int delta=16;delta;delta>>=1)am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,delta));
    #pragma unroll
    for(int delta=16;delta;delta>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,delta);
    const float d=q8_1_finite(am/127.0f);
    auto* out=reinterpret_cast<Q81*>(a.q8_mixed)+block;
    out->qs[lane]=q8_1_quant(xi,d,am);if(lane==0)out->ds=q8_1_ds(d,sum);
}
void rows8_image(const Window& a,cudaStream_t cs) {
    if(a.a[0].q8_mixed)
        up_rows8_q81<<<(a.n*(N/32)+Threads/32-1)/(Threads/32),Threads,0,cs>>>(a);
}
void rows8_image(const Batch&,cudaStream_t) {}

template<class Access>void probe_launch(const Access& a,uint16_t* scratch,int flow,int phase,void* stream) {
    const auto cs=static_cast<cudaStream_t>(stream);
    if(flow==0){
        if(phase<0||phase==0)norm_down<<<dim3(LR/4+1,(a.n+Rows-1)/Rows),Threads,0,cs>>>(a);
        if(phase<0||phase==1)up_mix<<<dim3(N/Cols,(a.n+Rows-1)/Rows),Threads,0,cs>>>(a);
    }else{
        if(phase<0||phase==0)norm_pack_once<<<dim3(a.n,HC),Threads,0,cs>>>(a,scratch);
        if(phase<0||phase==1) {
            if(flow==3)down_packed_tiles<Access,8><<<dim3(LR/4+1,(a.n+7)/8),Threads,0,cs>>>(a,scratch);
            else down_packed_tiles<<<dim3(LR/4+1,(a.n+Rows-1)/Rows),Threads,0,cs>>>(a,scratch);
        }
        if(phase<0||phase==2) {
            if(flow==2||flow==3){
                if(flow==3)up_rows8<Access,8><<<dim3(N/8,(a.n+7)/8),Threads,0,cs>>>(a);
                else up_rows8<<<dim3(N/8,(a.n+Rows-1)/Rows),Threads,0,cs>>>(a);
                rows8_image(a,cs);
            }else up_mix<<<dim3(N/Cols,(a.n+Rows-1)/Rows),Threads,0,cs>>>(a);
        }
    }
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
void qwen4_hc_dot2_probe_multi(const FusedGrArgs* a,int n,void* scratch,
                             std::size_t bytes,int flow,int phase,void* stream) {
#if defined(STRATA_HIP_GFX906)
    if(!a||n<1||n>kFusedGrMaxT||flow<0||flow>3||phase< -1||phase>(flow?2:1)||
       (flow&&(!scratch||(reinterpret_cast<uintptr_t>(scratch)&15u)||bytes<size_t(n)*D*2)))
        throw std::invalid_argument("HC DOT2 probe: invalid scope/scratch/phase");
    Window w{};w.n=n;
    for(int k=0;k<n;++k){validate(a[k]);w.a[k]=a[k];
        if(a[k].w_norm!=a[0].w_norm||a[k].w_down!=a[0].w_down||a[k].w_up!=a[0].w_up||
           a[k].w_inject!=a[0].w_inject||bool(a[k].q8_mixed)!=bool(a[0].q8_mixed))
            throw std::invalid_argument("HC DOT2 probe: row matrices/image mismatch");}
    probe_launch(w,static_cast<uint16_t*>(scratch),flow,phase,stream);
#else
    (void)a;(void)n;(void)scratch;(void)bytes;(void)flow;(void)phase;(void)stream;
    throw std::runtime_error("HC DOT2 probe requires gfx906 HIP");
#endif
}
void qwen4_hc_dot2_probe_batch(const FusedGrArgs& first,int n,uint16_t* bf,uint16_t* fp,
                             void* scratch,std::size_t bytes,int flow,int phase,void* stream) {
#if defined(STRATA_HIP_GFX906)
    validate(first);
    if(n<1||first.apply||first.q8_mixed||flow<0||flow>3||phase< -1||phase>(flow?2:1)||
       (flow&&(!scratch||(reinterpret_cast<uintptr_t>(scratch)&15u)||bytes<size_t(n)*D*2)))
        throw std::invalid_argument("HC DOT2 probe batch: invalid scope/scratch/phase");
    probe_launch(Batch{first,n,bf,fp},static_cast<uint16_t*>(scratch),flow,phase,stream);
#else
    (void)first;(void)n;(void)bf;(void)fp;(void)scratch;(void)bytes;(void)flow;(void)phase;(void)stream;
    throw std::runtime_error("HC DOT2 probe requires gfx906 HIP");
#endif
}
bool qwen4_hc_dot2_read_packed_multi(const FusedGrArgs* a,int n,void* scratch,
                                    std::size_t bytes,void* stream) {
    // Keep the measured validation and launch sequence as a single authority.
    // Only the complete flow2 path is exposed to model runtime callers.
    qwen4_hc_dot2_probe_multi(a,n,scratch,bytes,2,-1,stream);
    return a[0].q8_mixed!=nullptr;
}
void qwen4_hc_dot2_read_packed_batch(const FusedGrArgs& first,int n,uint16_t* bf,uint16_t* fp,
                                    void* scratch,std::size_t bytes,void* stream) {
    qwen4_hc_dot2_probe_batch(first,n,bf,fp,scratch,bytes,n>=8?3:2,-1,stream);
}
} // namespace strata::kernels
