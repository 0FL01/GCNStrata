#pragma once
#include "agnes.hpp"

namespace agnes {
namespace select_detail {
constexpr int Experts=512, Regs=Experts/64;
static_assert(K<=64);

template<int Ctrl>
__device__ __forceinline__ unsigned dpp_max(unsigned v) {
    unsigned o=__builtin_amdgcn_mov_dpp(v,Ctrl,0xf,0xf,true);
    return v>o?v:o;
}

// Requires all 64 lanes active. The result is uniform (SGPR).
__device__ __forceinline__ unsigned wave_max(unsigned v) {
    v=dpp_max<0xB1>(v);   // quad_perm 1,0,3,2
    v=dpp_max<0x4E>(v);   // quad_perm 2,3,0,1
    v=dpp_max<0x141>(v);  // row_half_mirror
    v=dpp_max<0x140>(v);  // row_mirror
    unsigned a=__builtin_amdgcn_readlane(v,0);
    unsigned b=__builtin_amdgcn_readlane(v,16);
    unsigned c=__builtin_amdgcn_readlane(v,32);
    unsigned d=__builtin_amdgcn_readlane(v,48);
    a=a>b?a:b; c=c>d?c:d;
    return a>c?a:c;
}

// Monotonic for finite floats; -0 and +0 share a key. 0 means removed.
__device__ __forceinline__ unsigned encode(float f) {
    unsigned u=__float_as_uint(f);
    if(u==0x80000000u) u=0;
    return (u>>31)?~u:u^0x80000000u;
}
__device__ __forceinline__ float decode(unsigned k) {
    return __uint_as_float((k>>31)?k^0x80000000u:~k);
}
} // namespace select_detail

template<bool Grouped>
__global__ void select_routes_dpp(const float* __restrict__ logits,
                                  int* __restrict__ routes,
                                  float* __restrict__ scores) {
    using namespace select_detail;
    const int row=blockIdx.x, lane=threadIdx.x;
    unsigned a[Regs];
    auto id=[&](int i){ return Grouped ? (i/4)*256+lane*4+i%4 : 64*i+lane; };
#pragma unroll
    for(int i=0;i<Regs;i++) a[i]=encode(logits[row*Experts+id(i)]);

    float peak=0, total=0, mine=0;
    int route=0;
#pragma unroll
    for(int k=0;k<K;k++) {
        unsigned best=a[0];
#pragma unroll
        for(int i=1;i<Regs;i++) best=best>a[i]?best:a[i];
        const unsigned key=wave_max(best);

        int winner=0;
        if constexpr(Grouped) {
            // Two aligned vector loads per lane. Choose the earlier half,
            // then lowest winning lane and finally lowest winning offset.
            int candidate=512;
#pragma unroll
            for(int i=Regs-1;i>=0;--i) if(a[i]==key) candidate=id(i);
            auto lo=__ballot(candidate<256), hi=__ballot(candidate<512);
            int src=__ffsll(lo?lo:hi)-1;
            winner=__builtin_amdgcn_readlane(candidate,src);
        } else {
#pragma unroll
            for(int i=Regs-1;i>=0;--i) {
                auto m=__ballot(a[i]==key);
                winner=m?64*i+__ffsll(m)-1:winner;
            }
        }
#pragma unroll
        for(int i=0;i<Regs;i++) a[i]=id(i)==winner?0u:a[i];
        const float top=decode(key);
        if(!k) peak=top;
        float p=__expf(top-peak);
        total+=p;
        route=lane==k?winner:route;
        mine=lane==k?p:mine;
    }
    if(lane<K) {
        routes[row*K+lane]=route;
        scores[row*K+lane]=mine/total;
    }
}
} // namespace agnes
