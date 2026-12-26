#pragma once
// Included inside nemo after plane_detail. One 256-weight stripe per
// wave/row. Keep four independent FP32 chains and reuse the FP32 input.
#include "bf16_head_pack.hpp"
namespace bf16_detail {
using Words = uint32_t __attribute__((ext_vector_type(2)));
using Input = float __attribute__((ext_vector_type(4)));
constexpr int groups=width/256;
static_assert(width==3072);
struct Packed {
    const uint32_t *low=nullptr,*descriptor=nullptr,*exceptions=nullptr,*code=nullptr;
    Packed offset(int rows) const {
        return {low+rows*(width/4),descriptor+rows*groups,exceptions,code+rows*(width/8)};
    }
};
// One dwordx2 and one dword per lane per pair. The two replicated bases
// are wave-uniform. Only an escaped pair needs a dependent VMEM read.
struct Encoded {
    Words low,base;
    uint32_t code;
    template<bool Quad> __device__ __forceinline__ void decode(const uint32_t* exceptions,int lane,Words* out) const {
        uint32_t hi0,hi1;
        if(__builtin_expect(base[0]!=head_pack::Bank::escape,1)) {
            hi0=(code&0x87878787u)+base[0];
            hi1=(((code>>4)|(code<<28))&0x87878787u)+base[1];
        } else {
            hi0=code;
            hi1=exceptions[base[1]+lane];
        }
        if constexpr(Quad) {out[0]={low[0],hi0};out[1]={low[1],hi1};return;}
        out[0]=Words{__builtin_amdgcn_perm(hi0,low[0],0x05010400u),
                     __builtin_amdgcn_perm(hi0,low[0],0x07030602u)};
        out[1]=Words{__builtin_amdgcn_perm(hi1,low[1],0x05010400u),
                     __builtin_amdgcn_perm(hi1,low[1],0x07030602u)};
    }
};
struct CompressedStripe {
    Input a;
    Encoded pair[2];
};
inline bool stripe() {static const bool flag=std::getenv("NEMO_D17_STRIPE")!=nullptr;return flag;}
template<bool Quad>
__device__ __forceinline__ CompressedStripe fetch(Packed w,const Input* x,int row,int g,int lane) {
    CompressedStripe s;
    s.a=x[g*64+lane];
    if constexpr(Quad) {
        // Two pairs of four adjacent rows, coalesced within a 64-lane stripe.
        using Vec = uint32_t __attribute__((ext_vector_type(4)));
        const int group=row/4*groups+g;
        const int k=group*64+lane;
        Vec low=reinterpret_cast<const Vec*>(w.low)[k];
        Vec base=reinterpret_cast<const Vec*>(w.descriptor)[group];
        Words code=reinterpret_cast<const Words*>(w.code)[k];
        s.pair[0]={{low[0],low[1]},{base[0],base[1]},code[0]};
        s.pair[1]={{low[2],low[3]},{base[2],base[3]},code[1]};
        return s;
    }
#pragma unroll
    for(int r=0;r<2;++r) {
        const int group=(row/2+r)*groups+g;
        const int k=group*64+lane;
        s.pair[r]={reinterpret_cast<const Words*>(w.low)[k],
                   reinterpret_cast<const Words*>(w.descriptor)[group],w.code[k]};
    }
    return s;
}
template<bool Indexed,bool Quad=false>
__global__ void __launch_bounds__(256) project_packed(Packed w,
        const Input* __restrict__ x,float* __restrict__ y,const uint16_t* order) {
    const int lane=threadIdx.x%64;
    const int row=blockIdx.x*16+4*__builtin_amdgcn_readfirstlane(threadIdx.x/64);
    uint16_t dst[4];
    if constexpr(Indexed) __builtin_memcpy(dst,order+row,sizeof(dst));
    float acc[4]={};
    auto current=fetch<Quad>(w,x,row,0,lane);
#pragma unroll 2
    for(int g=0;g<groups;++g) {
        decltype(current) next;
        if(g+1<groups) next=fetch<Quad>(w,x,row,g+1,lane);
        __builtin_amdgcn_sched_barrier(0);
        Words decoded[4];
#pragma unroll
        for(int r=0;r<2;++r) current.pair[r].template decode<Quad>(w.exceptions,lane,decoded+2*r);
#pragma unroll
        for(int j=0;j<4;++j) {
#pragma unroll
            for(int r=0;r<4;++r) {
                const uint32_t pair=decoded[r][j/2];
                // On gfx906 0x0c selects a zero byte, then copy BF16 into bits 16:31.
                const uint32_t bits=Quad ? __builtin_amdgcn_perm(decoded[r][1],decoded[r][0],
                                                                  0x04000c0cu+j*0x01010000u)
                                         : j%2 ? pair&0xffff0000u : pair<<16;
                acc[r]=fmaf(__int_as_float(bits),current.a[j],acc[r]);
            }
        }
        if(g+2<groups) __builtin_amdgcn_sched_barrier(0);
        if(g+1<groups) current=next;
    }
    if constexpr(Indexed) {
#pragma unroll
        for(int r=0;r<4;++r) acc[r]=plane_detail::reduce_first(acc[r]);
        if(!lane) {
#pragma unroll
            for(int r=0;r<4;++r) y[dst[r]]=acc[r];
        }
    } else plane_detail::store_tile(acc,y,row,lane);
}
inline void run(Packed weights,const float* x,float* y,int n,hipStream_t stream,
                      const uint16_t* order=nullptr) {
    auto* a=reinterpret_cast<const Input*>(x);
    if(stripe()) {
        if(order || n!=65536) throw std::runtime_error("quad only for raw target shards");
        project_packed<false,true><<<n/16,256,0,stream>>>(weights,a,y,nullptr);
    } else if(order) project_packed<true><<<n/16,256,0,stream>>>(weights,a,y,order);
    else project_packed<false><<<n/16,256,0,stream>>>(weights,a,y,nullptr);
}

struct Stripe {
    Input a;
    Words w[4];
};
__device__ __forceinline__ Stripe fetch(const Words* w,const Input* x,int k) {
    Stripe s;
    s.a=x[k];
#pragma unroll
    for(int r=0;r<4;++r) s.w[r]=w[r*(width/4)+k];
    return s;
}
template<bool Indexed>
__global__ void __launch_bounds__(256) project(const Words* __restrict__ w,
        const Input* __restrict__ x,float* __restrict__ y,const uint16_t* order) {
    const int lane=threadIdx.x%64;
    const int row=blockIdx.x*16+4*__builtin_amdgcn_readfirstlane(threadIdx.x/64);
    uint16_t dst[4];
    if constexpr(Indexed) __builtin_memcpy(dst,order+row,sizeof(dst));
    w+=row*(width/4);
    float acc[4]={};
    Stripe current=fetch(w,x,lane);
#pragma unroll
    for(int g=0;g<groups;++g) {
        Stripe next;
        if(g+1<groups) next=fetch(w,x,lane+(g+1)*64);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for(int j=0;j<4;++j) {
#pragma unroll
            for(int r=0;r<4;++r) {
                const uint32_t pair=current.w[r][j/2];
                const uint32_t bits=j%2 ? pair&0xffff0000u : pair<<16;
                acc[r]=fmaf(__int_as_float(bits),current.a[j],acc[r]);
            }
        }
        if(g+2<groups) __builtin_amdgcn_sched_barrier(0);
        if(g+1<groups) current=next;
    }
    if constexpr(Indexed) {
#pragma unroll
        for(int r=0;r<4;++r) acc[r]=plane_detail::reduce_first(acc[r]);
        if(!lane) {
#pragma unroll
            for(int r=0;r<4;++r) y[dst[r]]=acc[r];
        }
    } else plane_detail::store_tile(acc,y,row,lane);
}
} // namespace bf16_detail

inline void bf16_head(const void* w,const float* x,float* y,int n,hipStream_t stream,
                      const uint16_t* order=nullptr) {
    using namespace bf16_detail;
    auto* weights=static_cast<const Words*>(w);
    auto* a=reinterpret_cast<const Input*>(x);
    if(order) project<true><<<n/16,256,0,stream>>>(weights,a,y,order);
    else project<false><<<n/16,256,0,stream>>>(weights,a,y,nullptr);
}
