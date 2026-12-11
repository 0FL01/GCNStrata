#pragma once
#include "strata/kernels/iq_kernels.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::kernels::qwen4_split32 {
inline constexpr int N=2048,Neurons=128,Top=8,Experts=256,GuRow=1152,OriginalDownRow=352;
struct alignas(16) Down128 {
    uint16_t d,minimum;
    uint8_t scale[4],mins[4],low[64],high[16];
    uint32_t padding;
};
static_assert(sizeof(Down128)==96&&offsetof(Down128,low)==12&&offsetof(Down128,high)==76);
inline constexpr size_t UpOff=Neurons*GuRow,DownOff=2*UpOff;
inline constexpr size_t ExpertBytes=DownOff+N*sizeof(Down128),BankBytes=Experts*ExpertBytes;

inline bool supported(const NativeExpertLayout& l){
    return l.gu_type==12&&l.d_type==13&&l.n_embd==N&&l.n_ff==4*Neurons&&
        l.gu_row==GuRow&&l.d_row==OriginalDownRow&&l.up_off==4*UpOff&&l.down_off==4*DownOff&&
        !l.tail_off&&l.bytes==4*DownOff+N*OriginalDownRow;
}

// Original GGUF Q5_K has two 256-value blocks per row. Retain all symbols,
// scales and min factors for this rank's original 128-neuron half-block.
inline Down128 pack_down128(const uint8_t* row,int rank){
    const int half=rank%2;
    const auto* src=row+(rank/2)*176;
    const auto* scales=src+4;
    Down128 b{};
    std::memcpy(&b.d,src,2);std::memcpy(&b.minimum,src+2,2);
    for(int g=0;g<4;++g){const int i=half*4+g;
        b.scale[g]=i<4?scales[i]&63:(scales[i+4]&15)|((scales[i-4]>>6)<<4);
        b.mins[g]=i<4?scales[i+4]&63:(scales[i+4]>>4)|((scales[i]>>6)<<4);
    }
    std::memcpy(b.low,src+48+half*64,64);
    for(int j=0;j<16;++j)b.high[j]=uint8_t(((src[16+j]>>(half*4))&15)|(((src[32+j]>>(half*4))&15)<<4));
    return b;
}
}
