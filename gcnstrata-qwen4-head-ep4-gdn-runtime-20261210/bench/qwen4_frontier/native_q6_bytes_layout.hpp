// Bench-only persistent signed Q6 codes. Scales/d and native reduction stay
// unchanged. Conversion is lossless integer decoding, not requantization.
#pragma once
#include "native_planar_layout.hpp"

namespace strata::prefill::mmq::probe::native_bytes {
constexpr std::size_t rows=2048,cols=512,experts=256,blocks_per_row=2;
constexpr std::size_t q6_native_expert=planar::q6_native_expert;
constexpr std::size_t code_stride=528; // 512 codes plus the same 16-byte row pad.
constexpr std::size_t scale_offset=rows*code_stride;
constexpr std::size_t d_offset=scale_offset+rows*32;
constexpr std::size_t q6_expert_bytes=d_offset+rows*4;
constexpr std::size_t q6_layer_bytes=q6_expert_bytes*experts;
static_assert(scale_offset==1081344 && d_offset==1146880);
static_assert(q6_expert_bytes==1155072 && q6_layer_bytes==295698432);

inline bool pack_q6_expert(const void* source,std::size_t source_bytes,
                           void* destination,std::size_t destination_bytes) {
    if(source_bytes!=q6_native_expert || destination_bytes!=q6_expert_bytes ||
       !planar::disjoint(source,source_bytes,destination,destination_bytes)) return false;
    const auto* src=static_cast<const std::uint8_t*>(source);
    auto* dst=static_cast<std::uint8_t*>(destination);
    std::memset(dst,0,destination_bytes);
    for(std::size_t row=0;row<rows;++row) for(std::size_t block=0;block<2;++block) {
        const auto* p=src+(row*2+block)*210;
        auto* codes=dst+row*code_stride+block*256;
        for(int k=0;k<256;++k) {
            const int section=k/128,quarter=(k%128)/32,lane=k%32;
            const int low=(p[section*64+(quarter%2)*32+lane]>>(4*(quarter/2)))&15;
            const int high=(p[128+section*32+lane]>>(2*quarter))&3;
            codes[k]=std::uint8_t((low|(high<<4))-32);
        }
        std::memcpy(dst+scale_offset+row*32+block*16,p+192,16);
        std::memcpy(dst+d_offset+row*4+block*2,p+208,2);
    }
    return true;
}

inline bool unpack_q6_expert(const void* source,std::size_t source_bytes,
                             void* destination,std::size_t destination_bytes) {
    if(source_bytes!=q6_expert_bytes || destination_bytes!=q6_native_expert ||
       !planar::disjoint(source,source_bytes,destination,destination_bytes)) return false;
    const auto* src=static_cast<const std::uint8_t*>(source);
    auto* dst=static_cast<std::uint8_t*>(destination);
    // Refuse invalid signed codes before changing the output.
    for(std::size_t row=0;row<rows;++row) for(int k=0;k<512;++k) {
        const int code=std::int8_t(src[row*code_stride+k]);
        if(code < -32 || code > 31) return false;
    }
    std::memset(dst,0,destination_bytes);
    for(std::size_t row=0;row<rows;++row) for(std::size_t block=0;block<2;++block) {
        auto* p=dst+(row*2+block)*210;
        const auto* codes=src+row*code_stride+block*256;
        for(int k=0;k<256;++k) {
            const int code=int(std::int8_t(codes[k]))+32;
            const int section=k/128,quarter=(k%128)/32,lane=k%32;
            p[section*64+(quarter%2)*32+lane]|=std::uint8_t((code&15)<<(4*(quarter/2)));
            p[128+section*32+lane]|=std::uint8_t((code>>4)<<(2*quarter));
        }
        std::memcpy(p+192,src+scale_offset+row*32+block*16,16);
        std::memcpy(p+208,src+d_offset+row*4+block*2,2);
    }
    return true;
}
} // namespace strata::prefill::mmq::probe::native_bytes
