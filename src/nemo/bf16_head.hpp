#pragma once
// Included inside nemo after plane_detail. One 256-weight stripe per
// wave/row. Keep four independent FP32 chains and reuse the FP32 input.
namespace bf16_detail {
using Words = uint32_t __attribute__((ext_vector_type(2)));
using Input = float __attribute__((ext_vector_type(4)));
constexpr int groups=width/256;
static_assert(width==3072);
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
