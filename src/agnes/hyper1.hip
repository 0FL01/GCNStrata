#include "hyper1.hpp"

namespace agnes {
namespace {
using I4 = int __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
constexpr int Streams=4, Rank=320, UpGroups=Rank/64, DownGroups=HC/64;
static_assert(HC==Streams*H && H==2560 && DownGroups==160 && UpGroups==5);

__device__ __forceinline__ float sigmoid(float v) { return 1.f/(1.f+__expf(-v)); }
__device__ __forceinline__ float silu(float v) { return v*sigmoid(v); }

template<int Move>
__device__ __forceinline__ float move(float x) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),Move,15,15,false));
}
template<int Mask>
__device__ __forceinline__ float swizzle(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x),(Mask<<10)|31));
}
__device__ __forceinline__ int dot(I4 w,I4 a,int z=0) {
#pragma unroll
    for(int i=0;i<4;++i) z=__builtin_amdgcn_sdot4(w[i],a[i],z,false);
    return z;
}
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for(int d=32;d;d>>=1) v+=__shfl_xor(v,d,64);
    return v;
}

// Must remain identical to linear.hip pack(): one DPP row is one G64 group.
__device__ __forceinline__ void pack(F4 v,int* words,float* scales,int i) {
    float m=fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3])));
    m=fmaxf(m,move<0xb1>(m));
    m=fmaxf(m,move<0x4e>(m));
    m=fmaxf(m,move<0x141>(m));
    m=fmaxf(m,move<0x140>(m));
    const float inv=m>0.f?127.f/m:0.f;
    unsigned q[4];
#pragma unroll
    for(int j=0;j<4;++j) {
        float scaled=v[j]*inv;
        asm("" : "+v"(scaled));
        q[j]=__float_as_int(scaled+12582912.f);
    }
    const unsigned lo=__builtin_amdgcn_perm(q[1],q[0],0x0400u);
    const unsigned hi=__builtin_amdgcn_perm(q[3],q[2],0x0400u);
    words[i]=__builtin_amdgcn_perm(hi,lo,0x05040100u);
    if(!(i&15)) scales[i/16]=m/127.f;
}

// One group per stream. Lane ownership of the RMS partials is unchanged;
// LDS only transposes the result into the four-float words pack() needs.
template<bool Commit>
__global__ void __launch_bounds__(256) norm_encode(const float* hc,const float* weight,
        float* norm,float* residual,const float* update,const float* inject,
        int* words,float* scales) {
    __shared__ F4 line[H/4];
    __shared__ float sums[4];
    const int s=blockIdx.x, t=threadIdx.x;
    float a[H/256], ss=0;
#pragma unroll
    for(int i=0;i<H/256;++i) {
        const int j=t+i*256, p=s*H+j;
        float v=hc[p];
        if constexpr(Commit) {
            v=fmaf(update[j],inject[s],v);
            residual[p]=v;
        }
        a[i]=v;
        ss=fmaf(v,v,ss);
    }
    ss=wave_sum(ss);
    if(!(t&63)) sums[t>>6]=ss;
    __syncthreads();
    ss=(sums[0]+sums[1])+(sums[2]+sums[3]);
    const float inv=rsqrtf(ss*(1.f/H)+1.e-6f);
    float* flat=reinterpret_cast<float*>(line);
#pragma unroll
    for(int i=0;i<H/256;++i) {
        const int j=t+i*256;
        const float v=(a[i]*inv)*(1.f+weight[s*H+j]);
        norm[s*H+j]=v;
        flat[j]=v;
    }
    __syncthreads();
    // 640 words: the last pass is exactly waves 0 and 1, so DPP rows stay full.
    for(int i=t;i<H/4;i+=256) pack(line[i],words+s*(H/4),scales+s*(H/64),i);
}

// Injection rows come first because they have the longest serial chain.
// Remaining groups are hc_down<1>, with SiLU applied before the only store.
template<bool Inject>
__global__ void __launch_bounds__(320) down_inject(const I4* __restrict__ w,
        const float* __restrict__ ws,const I4* __restrict__ act,const float* __restrict__ as,
        float* low,const unsigned* bw,const float2* norm,float* inject) {
    __shared__ float2 terms[DownGroups];
    __shared__ float slots[5];
    const int id=threadIdx.x;
    int row=blockIdx.x;
    if constexpr(Inject) {
        if(row<Streams) {
            float sum=0;
            if(id<256) {
#pragma unroll
                for(int i=0;i<HC/2;i+=256) {
                    const unsigned b=bw[row*(HC/2)+i+id];
                    const float2 a=norm[i+id];
                    sum=fmaf(__uint_as_float(b<<16),a.x,sum);
                    sum=fmaf(__uint_as_float(b&0xffff0000u),a.y,sum);
                }
            }
            sum=wave_sum(sum);
            if(!(id&63)) slots[id>>6]=sum;
            __syncthreads(); // the fifth wave only participates in the barrier
            if(!id) {
                const float v=(slots[0]+slots[1])+(slots[2]+slots[3]);
                inject[row]=2.f*sigmoid(v*0.25f);
            }
            return;
        }
        row-=Streams;
    }
    const int g=id/2, k=4*g+id%2, j=row*(4*DownGroups)+k;
    int z=dot(w[j+2],act[k+2],dot(w[j],act[k]));
    z+=__builtin_amdgcn_mov_dpp(z,0xb1,15,15,false);
    const float scale=ws[row*DownGroups+g]*as[g];
    if(!(id&1)) terms[g]=make_float2(float(z),scale);
    __syncthreads();
    if(id<8) {
        float sum=0;
#pragma unroll
        for(int b=0;b<DownGroups;b+=8) {
            const float2 v=terms[b+id];
            sum=fmaf(v.x,v.y,sum);
        }
#pragma unroll
        for(int d=4;d;d>>=1) sum+=__shfl_xor(sum,d,64);
        if(!id) low[row]=silu(sum*0.25f);
    }
}

// Each half-wave owns one output channel and evaluates its four stream rows
// together. The 10240 logits therefore never leave registers.
__global__ void __launch_bounds__(256) up_combine(const I4* __restrict__ w,
        const float* __restrict__ ws,const F4* __restrict__ low,
        const float* __restrict__ norm,float* __restrict__ x) {
    __shared__ I4 act[4*UpGroups];
    __shared__ float scale[UpGroups];
    const int id=threadIdx.x;
    if(id<Rank/4) pack(low[id],reinterpret_cast<int*>(act),scale,id);
    __syncthreads();
    const int lane=id%32, g=lane/4, part=lane%4, j=blockIdx.x*8+id/32;
    float sum[Streams]={};
    if(g<UpGroups) {
        const I4 v=act[4*g+part];
        const float da=scale[g];
#pragma unroll
        for(int s=0;s<Streams;++s) {
            const int q=(s*H+j)*UpGroups+g;
            int z=dot(w[4*q+part],v);
            z+=__builtin_amdgcn_mov_dpp(z,0xb1,15,15,false);
            z+=__builtin_amdgcn_mov_dpp(z,0x4e,15,15,false);
            sum[s]=fmaf(float(z),ws[q]*da,0.f);
        }
    }
#pragma unroll
    for(int s=0;s<Streams;++s) { // stripe XOR 4,2,1 at four-lane spacing
        sum[s]+=swizzle<16>(sum[s]);
        sum[s]+=swizzle<8>(sum[s]);
        sum[s]+=swizzle<4>(sum[s]);
    }
    if(!lane) {
        float v=0;
#pragma unroll
        for(int s=0;s<Streams;++s) v=fmaf(norm[s*H+j],sigmoid(sum[s]),v);
        x[j]=v*0.25f;
    }
}
} // namespace

void hyper1(Run r,Weights w,const float* hc,float* x,float* inject,float* commit) {
    const Mat down=w.mat("input_mix_weight_down.weight");
    const Mat up=w.mat("input_mix_weight_up.weight");
    if(r.n!=1 || down.bits!=8 || down.in!=HC || down.out!=Rank ||
       up.bits!=8 || up.in!=Rank || up.out!=HC || (commit && !inject))
        throw std::invalid_argument("invalid fused HyperConnection");
    auto* norm=r.tmp.take(HC);
    auto* act=r.tmp.take<I4>(HC/16);
    auto* as=r.tmp.take(DownGroups);
    auto* low=r.tmp.take(Rank);
    const auto* weight=w.vec("hc_norm.weight");
    auto* words=reinterpret_cast<int*>(act);
    if(commit)
        norm_encode<true><<<Streams,256,0,r.stream>>>(hc,weight,norm,commit,x,inject,words,as);
    else
        norm_encode<false><<<Streams,256,0,r.stream>>>(hc,weight,norm,nullptr,nullptr,nullptr,words,as);

    const auto* dw=static_cast<const I4*>(down.data);
    const auto* ds=reinterpret_cast<const float*>(dw+4*DownGroups*Rank);
    if(inject) {
        const Mat b=w.mat("block_inject_weight.weight");
        if(b.bits!=16 || b.in!=HC || b.out!=Streams) throw std::invalid_argument("invalid injection matrix");
        down_inject<true><<<Rank+Streams,320,0,r.stream>>>(dw,ds,act,as,low,
            static_cast<const unsigned*>(b.data),reinterpret_cast<const float2*>(norm),inject);
    } else {
        down_inject<false><<<Rank,320,0,r.stream>>>(dw,ds,act,as,low,nullptr,nullptr,nullptr);
    }
    const auto* uw=static_cast<const I4*>(up.data);
    const auto* us=reinterpret_cast<const float*>(uw+4*UpGroups*HC);
    up_combine<<<H/8,256,0,r.stream>>>(uw,us,reinterpret_cast<const F4*>(low),norm,x);
    check(hipGetLastError());
}
} // namespace agnes
