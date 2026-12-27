#pragma once
// Included inside nemo::lex_detail. Share a 512-column stripe of X
// while rotating paired Q8 reads through the wave. Unlike keeping all of X
// resident, this keeps eight accumulators and at most two input stripes.
namespace xproj {
constexpr int rows=8, tile=4*rows, n=width/8;
static_assert(n==384);

// Select and sign-extend one byte directly at the conversion. Every int8
// (including -128) is exactly representable, no offset correction to the dot.
template<int B>
__device__ __forceinline__ float unpack(unsigned word) {
    static_assert(B>=0 && B<4);
    float f;
#define XBYTE(I) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_" #I : "=v"(f) : "v"(word))
    if constexpr (B==0) XBYTE(0);
    if constexpr (B==1) XBYTE(1);
    if constexpr (B==2) XBYTE(2);
    if constexpr (B==3) XBYTE(3);
#undef XBYTE
    return f;
}
struct Codes { Pair bytes; uint32_t scales; };
__device__ __forceinline__ Codes fetch(const Pair* q,const uint32_t* d,int r,int k) {
    return {q[r*n+k],d[r*(n/4)+k/4]};
}
__device__ __forceinline__ void apply(Codes c,Inputs a,float* acc) {
    unsigned w[4];
    __half scale[2];
    __builtin_memcpy(w,&c.bytes,sizeof(w));
    __builtin_memcpy(scale,&c.scales,sizeof(scale));
#pragma unroll
    for(int r=0;r<2;++r) {
        float dot=0;
#pragma unroll
        for(int j=0;j<8;j+=4) {
            unsigned u=w[2*r+j/4];
            dot=fmaf(unpack<0>(u),a[j],dot);
            dot=fmaf(unpack<1>(u),a[j+1],dot);
            dot=fmaf(unpack<2>(u),a[j+2],dot);
            dot=fmaf(unpack<3>(u),a[j+3],dot);
        }
        acc[r]=fmaf(__half2float(scale[r]),dot,acc[r]);
    }
}
// A null right view denotes a contiguous bank (including the entire cold
// half). Joined restart views have separate bases and a common score space:
// direct writes on GPU 0, indices already spanning both halves on GPU 3.
__global__ void __launch_bounds__(256) project(View left,View right,const Inputs* __restrict__ x,
                                              float* __restrict__ y) {
    constexpr int half_rows=32768;
    // The left view selects the layout for BOTH halves. GPU 0 borrows
    // Q1's full view on the right, but its quarter map only applies when
    // projecting Q1 alone, never to the appended lexical half.
    const bool indexed=left.order!=nullptr;
    int base=blockIdx.x*tile;
    if(right.q && base>=half_rows) {
        left=right;
        base-=half_rows;
        if(!indexed) y+=half_rows;
    }
    const int lane=threadIdx.x%64;
    const int row=base+rows*__builtin_amdgcn_readfirstlane(threadIdx.x/64);
    uint16_t dst[rows];
    if(indexed) __builtin_memcpy(dst,left.order+row,sizeof(dst));
    const Pair* q=left.q+(row/2)*n;
    const uint32_t* d=left.scales+(row/2)*(n/4);
    // Stay three pairs ahead even across stripe boundaries. Issue X for
    // the next stripe with its first pair, then drain without overreading.
    float acc[rows]={};
    Inputs a=x[lane];
    Codes a0=fetch(q,d,0,lane), a1=fetch(q,d,1,lane), a2=fetch(q,d,2,lane);
#pragma unroll
    for(int i=0;i<n;i+=64) {
        int k=i+lane;
        Inputs following={};
#pragma unroll
        for(int r=0;r<rows/2;++r) {
            Codes next={};
            if(r+3<rows/2) next=fetch(q,d,r+3,k);
            else if(i+64<n) {
                if(r+3==rows/2) following=x[k+64];
                next=fetch(q,d,r+3-rows/2,k+64);
            }
            __builtin_amdgcn_sched_barrier(0);
            apply(a0,a,acc+2*r);
            __builtin_amdgcn_sched_barrier(0);
            a0=a1; a1=a2; a2=next;
        }
        a=following;
    }
#pragma unroll
    for(int r=0;r<rows;++r) acc[r]=reduce_first(acc[r]);
    if(!lane) {
#pragma unroll
        for(int r=0;r<rows;++r) y[indexed ? int(dst[r]) : row+r]=acc[r];
    }
}
} // namespace xproj
