#pragma once
#include "agnes.hpp"

namespace agnes {
namespace router_detail {
constexpr int Rows=512, Pairs=H/2;
static_assert(Pairs==20*64);

// Reduce-scatter a power-of-two register tile. Split the remaining outputs
// in half at each XOR: low lanes keep the first half, high lanes the second.
// Even in high lanes form low + high (the operand order seen by lane zero).
template<int D, int Count>
__device__ __forceinline__ float fold(float* sum, int lane) {
    constexpr int half=Count>1 ? Count/2 : 1;
#pragma unroll
    for(int i=0;i<half;i++) {
        float lo=sum[i], hi=sum[i+Count/2];
        float send=(lane&D) ? lo : hi;
        float other;
        if constexpr(D==32) other=__shfl_xor(send,32,64);
        else other=__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(send),(D<<10)|31));
        if constexpr(Count==1) sum[i]=lo+other;
        else sum[i]=(lane&D) ? other+hi : lo+other;
    }
    if constexpr(D>1) return fold<D/2,half>(sum,lane);
    else return sum[0];
}

// A wave owns R adjacent experts x T tokens. No K split: every accumulator
// visits the very same 20 pairs, low then high, as linear.hip::bf16.
template<int R, int T, int Unroll>
__global__ void project(const unsigned* __restrict__ w, const float2* __restrict__ x,
                        float* y, int n) {
    constexpr int stride=64/(R*T);
    const int lane=threadIdx.x%64, row=(blockIdx.x*4+threadIdx.x/64)*R;
    const int first=blockIdx.y*T;
    float sum[T*R]={};
#pragma unroll Unroll
    for(int step=0;step<Pairs/64;step++) {
        int k=lane+step*64;
        float2 a[T];
#pragma unroll
        for(int t=0;t<T;t++) {
            int token=first+t<n ? first+t : first;
            a[t]=x[token*Pairs+k];
        }
#pragma unroll
        for(int i=0;i<R;i++) {
            unsigned u=w[(row+i)*Pairs+k];
            float lo=__uint_as_float(u<<16), hi=__uint_as_float(u&0xffff0000u);
#pragma unroll
            for(int t=0;t<T;t++) {
                float& v=sum[t*R+i];
                v=fmaf(hi,a[t].y,fmaf(lo,a[t].x,v));
            }
        }
    }
    float v=fold<32,R*T>(sum,lane);
    int index=lane/stride, token=first+index/R;
    if(!(lane%stride) && token<n) y[token*Rows+row+index%R]=v;
}

template<int R, int T, int Unroll>
inline void launch(Run r, Mat w, const float* x, float* y) {
    static_assert(Rows%(4*R)==0 && 64%(R*T)==0);
    dim3 grid(Rows/(4*R),(r.n+T-1)/T);
    project<R,T,Unroll><<<grid,256,0,r.stream>>>(static_cast<const unsigned*>(w.data),
        reinterpret_cast<const float2*>(x),y,r.n);
}
} // namespace router_detail

inline void router_fast(Run r, Mat w, const float* x, float* y) {
    if(w.bits!=16 || w.in!=H || w.out!=router_detail::Rows || r.n<1 || r.n>MAX_BATCH)
        throw std::invalid_argument("invalid Agnes BF16 router shape");
    // Keep at least 512 independent waves for short batches. For prefill,
    // reuse each FP32 pair eight times and each BF16 pair four times.
    using router_detail::launch;
    if(r.n==1) launch<1,1,20>(r,w,x,y);
    else if(r.n<=8) launch<1,2,20>(r,w,x,y);
    else if(r.n<=32) launch<2,4,4>(r,w,x,y);
    else launch<8,4,2>(r,w,x,y);
}
} // namespace agnes
