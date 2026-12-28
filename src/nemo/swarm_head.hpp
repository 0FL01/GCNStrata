#pragma once

// Included inside nemo after Session. One grid on each edge, using exactly
// the two physical views of the fold (including after a full-depth loan).
namespace swarm_head {
using namespace plane_detail;

// Select and sign-extend directly in the conversion, without changing
// the FP32 octet, scale or wave reduction order of stream_four_rows.
template<int B>
__device__ __forceinline__ float byte_float(uint32_t word) {
    static_assert(B>=0 && B<4);
#if defined(__HIP_DEVICE_COMPILE__)
    float out;
    if constexpr (B==0) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0" : "=v"(out) : "v"(word));
    if constexpr (B==1) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1" : "=v"(out) : "v"(word));
    if constexpr (B==2) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2" : "=v"(out) : "v"(word));
    if constexpr (B==3) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3" : "=v"(out) : "v"(word));
    return out;
#else
    return float(static_cast<signed char>(word>>(8*B)));
#endif
}

template<int B>
__device__ __forceinline__ void apply(const Stripe& stripe,float (&dot)[4]) {
#pragma unroll
    for (int r=0;r<4;++r) {
        uint32_t words[2];
        __builtin_memcpy(words,&stripe.v[r],sizeof(words));
        dot[r]=fmaf(byte_float<B%4>(words[B/4]),stripe.a[B],dot[r]);
    }
}

// Split grids write linear physical intervals. The host restores token IDs
// only for surviving receipts (or all rows for a dense/terminal gather).
template<bool physical=false>
__global__ void __launch_bounds__(256) project(lex_detail::View local,lex_detail::View replica,
        const Inputs* x,float* home,float* away) {
    constexpr int n=width/8, rows=SplitHead::rows;
    static_assert(n==384 && rows==65536);
    const bool remote=blockIdx.x>=rows/16;
    const auto view=remote ? replica : local;
    float* y=remote ? away : home;
    const int row=(blockIdx.x*16)%rows+4*__builtin_amdgcn_readfirstlane(threadIdx.x/64);
    const int lane=threadIdx.x%64;
    uint16_t dst[4];
    if constexpr (!physical) __builtin_memcpy(dst,view.order+row,sizeof(dst));
    const auto* q=view.q+(row/2)*n;
    const auto* scales=view.scales+(row/2)*(n/4);
    float acc[4]={};
    Stripe current=fetch_stripe<n>(q,scales,x,lane);
#pragma unroll
    for (int k=0;k<n;k+=64) {
        Stripe next;
        if (k+64<n) next=fetch_stripe<n>(q,scales,x,lane+k+64);
        __builtin_amdgcn_sched_barrier(0);
        float dot[4]={};
        apply<0>(current,dot); apply<1>(current,dot); apply<2>(current,dot); apply<3>(current,dot);
        apply<4>(current,dot); apply<5>(current,dot); apply<6>(current,dot); apply<7>(current,dot);
#pragma unroll
        for (int r=0;r<4;++r) acc[r]=fmaf(__half2float(current.scale[r]),dot[r],acc[r]);
        if (k+128<n) __builtin_amdgcn_sched_barrier(0);
        if (k+64<n) current=next;
    }
#pragma unroll
    for (int r=0;r<4;++r) acc[r]=reduce_first(acc[r]);
    if (!lane) {
#pragma unroll
        for (int r=0;r<4;++r) y[physical ? row+r : dst[r]]=acc[r];
    }
}

inline lex_detail::View slice(lex_detail::View v,int offset) {
    v.q+=offset*(width/16);
    v.scales+=offset*(width/64);
    v.order+=offset;
    return v;
}
} // namespace swarm_head
