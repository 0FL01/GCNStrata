// CPU execution scaffold for the literal pinned Q6 loader bodies. This is
// neither a HIP substitute nor a performance model. The test generator adds
// the unedited GGML scalar dequant functions and original/candidate loaders.
#pragma once
#include "native_planar_layout.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

#define __host__
#define __device__
#define __forceinline__ inline
#define GGML_RESTRICT __restrict__
#define QK_K 256
#define QI6_K 32
#define QR6_K 2
#define MMQ_ITER_K 256
#define MMQ_TILE_NE_K 32

inline float fp16(uint16_t h) {
    const uint32_t sign=uint32_t(h&0x8000)<<16;
    uint32_t exponent=(h>>10)&31, mantissa=h&1023, bits;
    if(exponent==31) bits=sign|0x7f800000u|(mantissa<<13);
    else if(exponent) bits=sign|((exponent+112)<<23)|(mantissa<<13);
    else if(mantissa) {
        int e=-14;
        while(!(mantissa&1024)) {mantissa<<=1;--e;}
        bits=sign|(uint32_t(e+127)<<23)|((mantissa&1023)<<13);
    } else bits=sign;
    float f;std::memcpy(&f,&bits,4);return f;
}
struct half {uint16_t bits;operator float() const {return fp16(bits);}};
#define GGML_FP16_TO_FP32(h) float(h)
struct block_q5_K {half d,dmin;uint8_t scales[12],qh[32],qs[128];};
struct block_q6_K {uint8_t ql[128],qh[64];int8_t scales[16];half d;};
static_assert(sizeof(block_q5_K)==176 && sizeof(block_q6_K)==210);
enum ggml_type {GGML_TYPE_Q6_K=14};
struct {int x=0,y=0;} threadIdx;
struct tile_x_sizes {int qs,dm,sc;};
using std::min;
constexpr int ggml_cuda_get_physical_warp_size(){return 64;}
constexpr int ggml_cuda_mmq_get_nthreads(ggml_type,int,bool){return 256;}
constexpr int ggml_cuda_mmq_get_I(ggml_type,int,bool){return 64;}
constexpr int ggml_cuda_mmq_get_sram_stride(ggml_type,int,bool){return 72;}
constexpr tile_x_sizes mmq_get_dp4a_tile_x_sizes(ggml_type,int I) {
    return {I*MMQ_TILE_NE_K*2+I,I*MMQ_TILE_NE_K/QI6_K+I/QI6_K,I*MMQ_TILE_NE_K/8+I/8};
}
inline int __vsubss4(int x,int y) {
    uint32_t out=0;
    for(int i=0;i<4;++i) {
        const int a=int8_t(uint32_t(x)>>(8*i)), b=int8_t(uint32_t(y)>>(8*i));
        const int v=std::max(-128,std::min(127,a-b));
        out|=uint32_t(uint8_t(v))<<(8*i);
    }
    return int(out);
}

extern "C" int layout_pack(int type,const void* src,size_t sn,void* dst,size_t dn) {
    namespace p=strata::prefill::mmq::probe::planar;
    return type==14?p::pack_q6_expert(src,sn,dst,dn):type==13?p::pack_q5_expert(src,sn,dst,dn):0;
}
extern "C" int layout_unpack(int type,const void* src,size_t sn,void* dst,size_t dn) {
    namespace p=strata::prefill::mmq::probe::planar;
    return type==14?p::unpack_q6_expert(src,sn,dst,dn):type==13?p::unpack_q5_expert(src,sn,dst,dn):0;
}
