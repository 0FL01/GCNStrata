#include "strata/kernels/qwen4_hc_w8a8.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::kernels {
namespace {
using namespace hc_w8a8;
constexpr int Threads=256;
#if defined(STRATA_HIP_GFX906)
__device__ __forceinline__ float sum32(float x) {
    #pragma unroll
    for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffffu,x,d);
    return x;
}
__device__ __forceinline__ float sum64(float x) {
    #pragma unroll
    for(int d=32;d;d>>=1)x+=__shfl_xor(x,d,64);
    return x;
}
__device__ __forceinline__ float sig(float x) {return 1.0f/(1.0f+__expf(-x));}
__device__ __forceinline__ uint16_t fp16(float x) {
    union {half h;uint16_t u;} b;b.h=__float2half_rn(x);return b.u;
}
struct Window {
    FusedGrArgs a[kFusedGrMaxT];int n;
    __device__ FusedGrArgs row(int k)const{return a[k];}
    __device__ void image(int,int,float)const{}
};
struct Batch {
    FusedGrArgs first;int n;uint16_t* bf;uint16_t* fp;
    __device__ FusedGrArgs row(int k)const {
        FusedGrArgs a=first;a.R+=size_t(k)*D;a.R_out+=size_t(k)*D;
        a.lo+=size_t(k)*Lr;a.rs+=size_t(k)*Hc;
        a.inject_out+=size_t(k)*Hc;a.mixed+=size_t(k)*N;return a;
    }
    __device__ void image(int k,int i,float x)const {
        if(bf)bf[size_t(k)*N+i]=bf16_from_f32(x);
        if(fp)fp[size_t(k)*N+i]=fp16(x);
    }
};
__device__ __forceinline__ int dot32_cached(const uint32_t (&w)[8],const uint32_t* x) {
    int a=0;
    #pragma unroll
    for(int i=0;i<8;++i)a=__builtin_amdgcn_sdot4(w[i],x[i],a,false);
    return a;
}
__device__ __forceinline__ int8_t* xcodes(uint8_t* scratch,int k) {
    return reinterpret_cast<int8_t*>(scratch+size_t(k)*ScratchRow);
}
__device__ __forceinline__ float* xscales(uint8_t* scratch,int k) {
    return reinterpret_cast<float*>(scratch+size_t(k)*ScratchRow+D);
}
__device__ __forceinline__ int8_t* lcodes(uint8_t* scratch,int k) {
    return reinterpret_cast<int8_t*>(scratch+size_t(k)*ScratchRow+bytes(D));
}
__device__ __forceinline__ float* lscales(uint8_t* scratch,int k) {
    return reinterpret_cast<float*>(scratch+size_t(k)*ScratchRow+bytes(D)+Lr);
}
__device__ __forceinline__ float4 residual4(const FusedGrArgs& a,int i,float gain) {
    float4 r=*reinterpret_cast<const float4*>(a.R+i);
    if(a.apply) {
        const float4 b=*reinterpret_cast<const float4*>(a.bo_prev+i%N);
        r.x=fmaf(b.x,gain,r.x);r.y=fmaf(b.y,gain,r.y);
        r.z=fmaf(b.z,gain,r.z);r.w=fmaf(b.w,gain,r.w);
    }
    return r;
}
// One norm per original row/head; fixed eight logical32 partials. Eight lanes
// each hold four adjacent elements, making one independent symmetric A8 group.
template<class Access>
__global__ __launch_bounds__(Threads) void norm_quant(Access rows,uint8_t* scratch) {
    __shared__ float partial[8],rs;
    const int tid=threadIdx.x,c=blockIdx.y,k=blockIdx.x;
    const FusedGrArgs a=rows.row(k);
    const float gain=a.apply?2.0f*sig(a.inj_prev[c]/float(Hc)):0.0f;
    float4 r[2],g[2];float ss=0;
    #pragma unroll
    for(int j=0;j<2;++j) {
        const int i=c*N+4*tid+j*Threads*4;
        r[j]=residual4(a,i,gain);g[j]=*reinterpret_cast<const float4*>(a.w_norm+i);
        const float s=r[j].x*r[j].x+r[j].y*r[j].y+r[j].z*r[j].z+r[j].w*r[j].w;ss+=s;
    }
    const float s=sum32(ss);if(!(tid&31))partial[tid>>5]=s;
    __syncthreads();
    if(!tid) {float total=0;for(int w=0;w<8;++w)total+=partial[w];rs=rsqrtf(total/float(N)+a.eps);a.rs[c]=rs;}
    __syncthreads();
    #pragma unroll
    for(int j=0;j<2;++j) {
        const int i=c*N+4*tid+j*Threads*4;
        const float x[4]={(r[j].x*g[j].x)*rs,(r[j].y*g[j].y)*rs,(r[j].z*g[j].z)*rs,(r[j].w*g[j].w)*rs};
        float am=fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
        int bad=!finite(x[0])||!finite(x[1])||!finite(x[2])||!finite(x[3]);
        #pragma unroll
        for(int d=4;d;d>>=1) {am=fmaxf(am,__shfl_xor(am,d,8));bad|=__shfl_xor(bad,d,8);}
        const float sd=bad?invalid_scale():scale(am);
        uint32_t q=0;
        #pragma unroll
        for(int v=0;v<4;++v)q|=uint32_t(uint8_t(code(x[v],sd)))<<(v*8);
        *reinterpret_cast<uint32_t*>(xcodes(scratch,k)+i)=q;
        if(!(tid&7))xscales(scratch,k)[i/Group]=sd;
    }
}
// One wave64 per matrix row. Each lane owns complete32-product integer groups;
// the scaled group FMA order is g=lane, lane+64,..., then a fixed XOR64 sum.
template<class Access,int Rows>
__global__ __launch_bounds__(Threads) void down_inject(Access rows,uint8_t* scratch) {
    const int lane=threadIdx.x&63,wave=threadIdx.x>>6,base=blockIdx.y*Rows;
    const int count=min(Rows,rows.n-base);const bool injection=blockIdx.x==Lr/4;
    const int out=injection?wave:int(blockIdx.x)*4+wave;
    const auto first=rows.row(base);
    const auto* bank=reinterpret_cast<const uint8_t*>(injection?first.w_inject:first.w_down);
    const int outputs=injection?Hc:Lr;
    const auto* ws=reinterpret_cast<const float*>(bank+size_t(outputs)*D)+size_t(out)*(D/Group);
    const auto* w=reinterpret_cast<const uint32_t*>(bank+size_t(out)*D);
    float acc[Rows]={};
    for(int group=lane;group<D/Group;group+=64) {
        uint32_t codes[8];
        #pragma unroll
        for(int j=0;j<8;++j)codes[j]=__ldg(w+group*8+j);
        const float wd=__ldg(ws+group);
        #pragma unroll
        for(int r=0;r<Rows;++r)if(r<count) {
            const int v=dot32_cached(codes,reinterpret_cast<const uint32_t*>(xcodes(scratch,base+r))+group*8);
            const float ds=wd*xscales(scratch,base+r)[group];acc[r]=fmaf(float(v),ds,acc[r]);
        }
    }
    #pragma unroll
    for(int r=0;r<Rows;++r)if(r<count) {
        const float total=sum64(acc[r]);
        if(!lane) {auto a=rows.row(base+r);if(injection)a.inject_out[out]=total;
            else {const float v=total/float(Hc);a.lo[out]=v*sig(v);}}
    }
}
template<class Access>
__global__ __launch_bounds__(Threads) void quant_low(Access rows,uint8_t* scratch) {
    const int k=blockIdx.x,i=threadIdx.x;const float x=rows.row(k).lo[i];
    float am=fabsf(x);int bad=!finite(x);
    #pragma unroll
    for(int d=16;d;d>>=1) {am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,d));bad|=__shfl_xor_sync(0xffffffffu,bad,d);}
    const float sd=bad?invalid_scale():scale(am);lcodes(scratch,k)[i]=code(x,sd);
    if(!(i&31))lscales(scratch,k)[i/Group]=sd;
}
// Eight-lane groups own one up output. All8 integer groups reduce in the same
// XOR4/2/1 order for T1, verifier and bulk; row reuse changes only weight loads.
template<class Access,int Rows>
__global__ __launch_bounds__(Threads) void up_mix(Access rows,uint8_t* scratch) {
    __shared__ float gates[Rows][Hc][8];
    const int tid=threadIdx.x,lane=tid&7,group=tid>>3,c=group/8,di=group%8;
    const int d=blockIdx.x*8+di,out=c*N+d,base=blockIdx.y*Rows,count=min(Rows,rows.n-base);
    const auto* bank=reinterpret_cast<const uint8_t*>(rows.row(base).w_up);
    const auto* w=reinterpret_cast<const uint32_t*>(bank+size_t(out)*Lr)+lane*8;
    const float wd=__ldg(reinterpret_cast<const float*>(bank+size_t(D)*Lr)+size_t(out)*(Lr/Group)+lane);
    uint32_t codes[8];
    #pragma unroll
    for(int j=0;j<8;++j)codes[j]=__ldg(w+j);
    #pragma unroll
    for(int r=0;r<Rows;++r)if(r<count) {
        const int dot=dot32_cached(codes,reinterpret_cast<const uint32_t*>(lcodes(scratch,base+r))+lane*8);
        const float ds=wd*lscales(scratch,base+r)[lane];float acc=float(dot)*ds;
        #pragma unroll
        for(int delta=4;delta;delta>>=1)acc+=__shfl_xor(acc,delta,8);
        if(!lane)gates[r][c][di]=sig(acc);
    }
    __syncthreads();
    if(tid<8)for(int r=0;r<count;++r) {
        const auto a=rows.row(base+r);const int feature=blockIdx.x*8+tid;float total=0;
        #pragma unroll
        for(int head=0;head<Hc;++head) {
            const int i=head*N+feature;float residual=a.R[i];
            if(a.apply)residual=fmaf(a.bo_prev[feature],2.0f*sig(a.inj_prev[head]/float(Hc)),residual);
            if(a.apply || a.R_out!=a.R)a.R_out[i]=residual;
            const float normalized=(residual*a.w_norm[i])*a.rs[head];total+=normalized*gates[r][head][tid];
        }
        const float mixed=total/float(Hc);a.mixed[feature]=mixed;rows.image(base+r,feature,mixed);
    }
}
template<class Access,int Rows>void launch(const Access& a,uint8_t* scratch,cudaStream_t cs) {
    norm_quant<<<dim3(a.n,Hc),Threads,0,cs>>>(a,scratch);
    down_inject<Access,Rows><<<dim3(Lr/4+1,(a.n+Rows-1)/Rows),Threads,0,cs>>>(a,scratch);
    quant_low<<<a.n,Threads,0,cs>>>(a,scratch);
    up_mix<Access,Rows><<<dim3(N/8,(a.n+Rows-1)/Rows),Threads,0,cs>>>(a,scratch);
}
#endif
void validate(const FusedGrArgs& a,int n,void* scratch,std::size_t cap) {
    if(n<1 || size_t(n)>SIZE_MAX/ScratchRow || !scratch ||
       (reinterpret_cast<uintptr_t>(scratch)&15u) || cap<size_t(n)*ScratchRow ||
       !a.R||!a.R_out||!a.w_norm||!a.w_down||!a.w_up||!a.w_inject||!a.lo||!a.rs||!a.inject_out||!a.mixed||
       a.q8_down||a.q8_up||a.q8_inject||a.s_down||a.s_up||
       (a.apply&&(!a.bo_prev||!a.inj_prev)) || (a.inj_prev==a.inject_out && a.apply))
        throw std::invalid_argument("HC W8A8: typed planar weights, disjoint pending injection and owned scratch required");
}
} // namespace
template<int Rows>
static bool read_multi_rows(const FusedGrArgs* a,int n,void* scratch,std::size_t cap,void* stream) {
#if defined(STRATA_HIP_GFX906)
    if(!a||n<1||n>kFusedGrMaxT)throw std::invalid_argument("HC W8A8: window rows1..8 required");
    Window w{};w.n=n;
    for(int r=0;r<n;++r) {validate(a[r],n,scratch,cap);w.a[r]=a[r];
        if(a[r].w_norm!=a[0].w_norm||a[r].w_down!=a[0].w_down||a[r].w_up!=a[0].w_up||
           a[r].w_inject!=a[0].w_inject||bool(a[r].q8_mixed)!=bool(a[0].q8_mixed))
            throw std::invalid_argument("HC W8A8: shared bank/image contract mismatch");}
    const auto cs=static_cast<cudaStream_t>(stream);
    launch<Window,Rows>(w,static_cast<uint8_t*>(scratch),cs);
    if(a[0].q8_mixed) {
        // Reuse the consumer's quantizer and its compilation arithmetic. Normal
        // verifier rows are contiguous; the public component API also accepts
        // disjoint row buffers without inventing a second Q8_1 conversion.
        bool contiguous=true;
        for(int r=1;r<n;++r)contiguous=contiguous && a[r].mixed==a[0].mixed+size_t(r)*N &&
            a[r].q8_mixed==a[0].q8_mixed+size_t(r)*(N/32)*36;
        if(contiguous)native_quantize_q8_1(a[0].mixed,a[0].q8_mixed,N,n,stream);
        else for(int r=0;r<n;++r)native_quantize_q8_1(a[r].mixed,a[r].q8_mixed,N,1,stream);
    }
    return a[0].q8_mixed!=nullptr;
#else
    (void)a;(void)n;(void)scratch;(void)cap;(void)stream;throw std::runtime_error("HC W8A8 requires gfx906 HIP");
#endif
}
bool qwen4_hc_w8a8_read_multi(const FusedGrArgs* a,int n,void* scratch,std::size_t cap,void* stream) {
    return read_multi_rows<2>(a,n,scratch,cap,stream);
}
// Explicit component entry point, intentionally absent from the runtime API.
// Three/four rows share one down/up weight tile; all other widths keep Rows2.
// Per-row arithmetic, scratch, consumers and ordinary runtime dispatch remain unchanged.
bool qwen4_hc_w8a8_read_multi_rows4_probe(const FusedGrArgs* a,int n,void* scratch,std::size_t cap,void* stream) {
    if(n==3 || n==4)return read_multi_rows<4>(a,n,scratch,cap,stream);
    return read_multi_rows<2>(a,n,scratch,cap,stream);
}
void qwen4_hc_w8a8_read_batch(const FusedGrArgs& a,int n,uint16_t* bf,uint16_t* fp,void* scratch,std::size_t cap,void* stream) {
#if defined(STRATA_HIP_GFX906)
    validate(a,n,scratch,cap);if(a.apply||a.q8_mixed)throw std::invalid_argument("HC W8A8: prefill must own materialized rows");
    const Batch b{a,n,bf,fp};const auto cs=static_cast<cudaStream_t>(stream);
    if(n>=8)launch<Batch,8>(b,static_cast<uint8_t*>(scratch),cs);
    else launch<Batch,2>(b,static_cast<uint8_t*>(scratch),cs);
#else
    (void)a;(void)n;(void)bf;(void)fp;(void)scratch;(void)cap;(void)stream;
    throw std::runtime_error("HC W8A8 requires gfx906 HIP");
#endif
}
} // namespace strata::kernels
