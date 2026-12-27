#pragma once

// Included inside nemo::lex_detail.
// A lane sees the same six octets of x for every row quartet. Reuse
// them across four quartets in registers, or across eight waves in LDS.
// D13 octet's signed SDWA conversion preserves the int8 -> float value.
template<int B>
__device__ __forceinline__ float signed_byte(unsigned word) {
#if defined(__HIP_DEVICE_COMPILE__)
    float f;
#define BYTE_CVT(I) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_" #I : "=v"(f) : "v"(word))
    if constexpr (B==0) BYTE_CVT(0);
    if constexpr (B==1) BYTE_CVT(1);
    if constexpr (B==2) BYTE_CVT(2);
    if constexpr (B==3) BYTE_CVT(3);
#undef BYTE_CVT
    return f;
#else
    return float(static_cast<signed char>(word>>(8*B)));
#endif
}

struct Codes { Octet w[4]; __half d[4]; };
template<int B>
__device__ __forceinline__ void step_byte(const unsigned (&w)[4], float a, float (&dot)[4]) {
#pragma unroll
    for (int r=0;r<4;++r) dot[r]=fmaf(signed_byte<B>(w[r]),a,dot[r]);
}
__device__ __forceinline__ void accumulate(const Codes& c, Inputs x, float (&acc)[4]) {
    float dot[4]={};
#pragma unroll
    for (int j=0;j<8;j+=4) {
        unsigned w[4];
#pragma unroll
        for (int r=0;r<4;++r)
            __builtin_memcpy(w+r,reinterpret_cast<const char*>(&c.w[r])+j,4);
        step_byte<0>(w,x[j],dot);
        step_byte<1>(w,x[j+1],dot);
        step_byte<2>(w,x[j+2],dot);
        step_byte<3>(w,x[j+3],dot);
    }
#pragma unroll
    for (int r=0;r<4;++r) acc[r]=fmaf(__half2float(c.d[r]),dot[r],acc[r]);
}

// Keep the row loop rolled. Only codes and scales advance; the original
// six ordered 512-column stripes and reduce_first tree never change.
template<bool Shared, bool Indexed>
__global__ void __launch_bounds__(Shared ? 512 : 256) resident(
        const Pair* __restrict__ q, const uint32_t* __restrict__ d,
        const Inputs* __restrict__ x, float* __restrict__ y, const uint16_t* order) {
    constexpr int n=width/8, stripes=n/64, waves=Shared ? 8 : 4;
    static_assert(n==384);
    const int t=threadIdx.x, lane=t%64;
    const int wave=blockIdx.x*waves+__builtin_amdgcn_readfirstlane(t/64);
    // Two float4 planes. Offset the high half by four vectors (16 banks)
    // so the interleaved writes of each eight lanes occupy distinct banks.
    __shared__ float4 tile[Shared ? 2*n+4 : 1];
    Inputs reg[stripes];
    if constexpr (Shared) {
        const auto* src=reinterpret_cast<const float4*>(x);
#pragma unroll
        for (int i=t;i<2*n;i+=512) tile[(i%2)*(n+4)+i/2]=src[i];
        __syncthreads();
    } else {
#pragma unroll
        for (int k=0;k<stripes;++k) reg[k]=x[64*k+lane];
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
    for (int iter=0;iter<4;++iter) {
        // Do not let LICM turn the shared variant into 48 live VGPRs.
        if constexpr (Shared) asm volatile("" ::: "memory");
        const int row=4*(wave+iter*int(gridDim.x)*waves);
        uint16_t dst[4];
        if constexpr (Indexed) __builtin_memcpy(dst,order+row,sizeof(dst));
        const Pair* qr=q+(row/2)*n;
        const uint32_t* dr=d+(row/2)*(n/4);
        Codes cur;
        load_pairs(qr,dr,n,0,lane,cur.w,cur.d);
        float acc[4]={};
#pragma unroll
        for (int k=0;k<stripes;++k) {
            Codes next;
            if (k+1<stripes) load_pairs(qr,dr,n,0,lane+64*(k+1),next.w,next.d);
            Inputs a;
            if constexpr (Shared) {
                __builtin_memcpy(&a,tile+64*k+lane,16);
                __builtin_memcpy(reinterpret_cast<char*>(&a)+16,tile+n+4+64*k+lane,16);
            } else a=reg[k];
            __builtin_amdgcn_sched_barrier(0);
            accumulate(cur,a,acc);
            if (k+1<stripes) {
                __builtin_amdgcn_sched_barrier(0);
                cur=next;
            }
        }
#pragma unroll
        for (int r=0;r<4;++r) acc[r]=reduce_first(acc[r]);
        if (!lane) {
#pragma unroll
            for (int r=0;r<4;++r) y[Indexed ? int(dst[r]) : row+r]=acc[r];
        }
    }
}
