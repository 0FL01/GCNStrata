#pragma once
// Deferred .005 only. Split each stock striped tile into two CTAs, keeping
// the same 4 x 8192 stride. No cross-CTA election, atomics or host stores.
namespace shiftq {
using plane_detail::Inputs;
using plane_detail::Octet;
using plane_detail::Pair;
using plane_detail::load_pairs;
using plane_detail::store_tile;
using top_detail::Best;
constexpr int rows=32768, tile=128, count=rows/tile*topk_detail::keep;
static_assert(width==3072 && topk_detail::keep==4);

// gfx906 SDWA signed-byte conversion: the same exact int8 -> float as
// stream_four_rows, without materialising a sign-extended integer VGPR.
template<int B>
__device__ __forceinline__ float unpack(uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    float f;
    if constexpr (B==0) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0" : "=v"(f) : "v"(w));
    if constexpr (B==1) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1" : "=v"(f) : "v"(w));
    if constexpr (B==2) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2" : "=v"(f) : "v"(w));
    if constexpr (B==3) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3" : "=v"(f) : "v"(w));
    return f;
#else
    return float(static_cast<signed char>(w>>(8*B)));
#endif
}
struct Codes { Octet v[4]; __half scale[4]; };
__device__ __forceinline__ void step(const Codes& c, Inputs x, float (&acc)[4]) {
#pragma unroll
    for (int r=0;r<4;++r) {
        float dot=0;
#pragma unroll
        for (int j=0;j<8;j+=4) {
            uint32_t w;
            __builtin_memcpy(&w,reinterpret_cast<const char*>(&c.v[r])+j,4);
            dot=fmaf(unpack<0>(w),x[j],dot);
            dot=fmaf(unpack<1>(w),x[j+1],dot);
            dot=fmaf(unpack<2>(w),x[j+2],dot);
            dot=fmaf(unpack<3>(w),x[j+3],dot);
        }
        acc[r]=fmaf(__half2float(c.scale[r]),dot,acc[r]);
    }
}

__global__ void __launch_bounds__(512) project(const Pair* q,const uint32_t* d,
        const float* input,float* scores,Best* out,int base) {
    constexpr int n=width/8, stride=rows/4;
    const int t=threadIdx.x, lane=t%64, first=blockIdx.x*32;
    const int offset=4*__builtin_amdgcn_readfirstlane(t/64);
    // Share one hidden row across 32 wave quartets. Skew the high half
    // by 16 banks to keep the interleaved writes conflict-free.
    __shared__ float4 x[2*n+4];
    __shared__ float logits[tile];
    const auto* src=reinterpret_cast<const float4*>(input);
#pragma unroll
    for (int i=t;i<2*n;i+=512) x[(i%2)*(n+4)+i/2]=src[i];
    __syncthreads();
#pragma unroll 1
    for (int j=0;j<4;++j) {
        asm volatile("" ::: "memory"); // don't hoist six LDS stripes into 48 VGPRs
        const int row=first+offset+j*stride;
        Codes cur;
        load_pairs(q,d,n,row,lane,cur.v,cur.scale);
        float acc[4]={};
#pragma unroll
        for (int k=0;k<n;k+=64) {
            Codes next;
            if (k+64<n) load_pairs(q,d,n,row,lane+k+64,next.v,next.scale);
            Inputs a;
            __builtin_memcpy(&a,x+k+lane,16);
            __builtin_memcpy(reinterpret_cast<char*>(&a)+16,x+n+4+k+lane,16);
            __builtin_amdgcn_sched_barrier(0);
            step(cur,a,acc);
            if (k+64<n) {
                __builtin_amdgcn_sched_barrier(0);
                cur=next;
            }
        }
        store_tile(acc,logits,j*32+offset,lane);
    }
    __syncthreads();
    if (t>=64) return;
    Best items[2];
    bool special=false;
#pragma unroll
    for (int j=0;j<2;++j) {
        const int i=first+lane%32+(lane/32+2*j)*stride;
        float f=logits[lane+64*j];
        scores[i]=f; // coalesced, retained for the inclusive crowded-shard retry
        items[j]={f,base+i};
        unsigned bits=__float_as_uint(f)&0x7fffffffu;
        special|=bits>=0x7f800000u || (bits && bits<0x00800000u);
    }
    out+=blockIdx.x*topk_detail::keep;
    if (__any(special)) {
        if (!lane) out->id=-1;
        return;
    }
#pragma unroll
    for (int r=0;r<topk_detail::keep;++r) {
        // LDS order is strictly increasing by row. Pick the first matching
        // bit, not an arbitrary max lane, and return its original score.
        float peak=moe_detail::gate_detail::wave_max(fmaxf(items[0].score,items[1].score));
        auto lo=__ballot(items[0].score==peak), hi=__ballot(items[1].score==peak);
        int winner=lo ? __ffsll(lo)-1 : 64+__ffsll(hi)-1;
#pragma unroll
        for (int j=0;j<2;++j) if (lane+64*j==winner) {
            out[r]=items[j];
            items[j].score=-__builtin_inff();
        }
    }
}
} // namespace shiftq
