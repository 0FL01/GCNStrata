// Bench-only compressed native-code planes. No quantization or float arithmetic.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::prefill::mmq::probe::planar {
constexpr std::size_t rows = 2048, cols = 512, experts = 256, blocks_per_row = 2;
constexpr std::size_t ql_stride = 272; // Native 256 code bytes plus 16-byte row pad.
constexpr std::size_t q6_block_bytes = 210, q5_block_bytes = 176;
constexpr std::size_t q6_native_expert = rows*blocks_per_row*q6_block_bytes;
constexpr std::size_t q5_native_expert = rows*blocks_per_row*q5_block_bytes;
constexpr std::size_t q6_qh_offset = rows*ql_stride;
constexpr std::size_t q6_sc_offset = q6_qh_offset + rows*128;
constexpr std::size_t q6_d_offset = q6_sc_offset + rows*32;
constexpr std::size_t q6_expert_bytes = q6_d_offset + rows*4;
constexpr std::size_t q6_layer_bytes = experts*q6_expert_bytes;
constexpr std::size_t q5_qh_offset = rows*ql_stride;
constexpr std::size_t q5_sc_offset = q5_qh_offset + rows*64;
constexpr std::size_t q5_dm_offset = q5_sc_offset + rows*24;
constexpr std::size_t q5_expert_bytes = q5_dm_offset + rows*8;
constexpr std::size_t q5_layer_bytes = experts*q5_expert_bytes;
static_assert(q6_expert_bytes == 892928 && q6_layer_bytes == 228589568);
static_assert(q5_expert_bytes == 753664 && q5_layer_bytes == 192937984);

inline bool disjoint(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto x=reinterpret_cast<std::uintptr_t>(a), y=reinterpret_cast<std::uintptr_t>(b);
    return a && b && x<=UINTPTR_MAX-an && y<=UINTPTR_MAX-bn && (x+an<=y || y+bn<=x);
}

inline bool pack_q6_expert(const void* source, std::size_t source_bytes,
                           void* destination, std::size_t destination_bytes) {
    if(source_bytes!=q6_native_expert || destination_bytes!=q6_expert_bytes ||
       !disjoint(source,source_bytes,destination,destination_bytes)) return false;
    const auto* src=static_cast<const std::uint8_t*>(source);
    auto* dst=static_cast<std::uint8_t*>(destination);
    std::memset(dst,0,destination_bytes);
    for(std::size_t r=0;r<rows;++r) for(std::size_t b=0;b<2;++b) {
        const auto* p=src+(2*r+b)*q6_block_bytes;
        std::memcpy(dst+r*ql_stride+b*128,p,128);
        std::memcpy(dst+q6_qh_offset+r*128+b*64,p+128,64);
        std::memcpy(dst+q6_sc_offset+r*32+b*16,p+192,16);
        std::memcpy(dst+q6_d_offset+r*4+b*2,p+208,2);
    }
    return true;
}

inline bool unpack_q6_expert(const void* source, std::size_t source_bytes,
                             void* destination, std::size_t destination_bytes) {
    if(source_bytes!=q6_expert_bytes || destination_bytes!=q6_native_expert ||
       !disjoint(source,source_bytes,destination,destination_bytes)) return false;
    const auto* src=static_cast<const std::uint8_t*>(source);
    auto* dst=static_cast<std::uint8_t*>(destination);
    for(std::size_t r=0;r<rows;++r) for(std::size_t b=0;b<2;++b) {
        auto* p=dst+(2*r+b)*q6_block_bytes;
        std::memcpy(p,src+r*ql_stride+b*128,128);
        std::memcpy(p+128,src+q6_qh_offset+r*128+b*64,64);
        std::memcpy(p+192,src+q6_sc_offset+r*32+b*16,16);
        std::memcpy(p+208,src+q6_d_offset+r*4+b*2,2);
    }
    return true;
}

// Q5 is representation/CPU-proof only in this experiment. Its HIP consumer
// is deliberately not added until Q6 full-chain measurements justify it.
inline bool pack_q5_expert(const void* source, std::size_t source_bytes,
                           void* destination, std::size_t destination_bytes) {
    if(source_bytes!=q5_native_expert || destination_bytes!=q5_expert_bytes ||
       !disjoint(source,source_bytes,destination,destination_bytes)) return false;
    const auto* src=static_cast<const std::uint8_t*>(source);
    auto* dst=static_cast<std::uint8_t*>(destination);
    std::memset(dst,0,destination_bytes);
    for(std::size_t r=0;r<rows;++r) for(std::size_t b=0;b<2;++b) {
        const auto* p=src+(2*r+b)*q5_block_bytes;
        std::memcpy(dst+r*ql_stride+b*128,p+48,128);
        std::memcpy(dst+q5_qh_offset+r*64+b*32,p+16,32);
        std::memcpy(dst+q5_sc_offset+r*24+b*12,p+4,12);
        std::memcpy(dst+q5_dm_offset+r*8+b*4,p,4);
    }
    return true;
}

inline bool unpack_q5_expert(const void* source, std::size_t source_bytes,
                             void* destination, std::size_t destination_bytes) {
    if(source_bytes!=q5_expert_bytes || destination_bytes!=q5_native_expert ||
       !disjoint(source,source_bytes,destination,destination_bytes)) return false;
    const auto* src=static_cast<const std::uint8_t*>(source);
    auto* dst=static_cast<std::uint8_t*>(destination);
    for(std::size_t r=0;r<rows;++r) for(std::size_t b=0;b<2;++b) {
        auto* p=dst+(2*r+b)*q5_block_bytes;
        std::memcpy(p,src+q5_dm_offset+r*8+b*4,4);
        std::memcpy(p+4,src+q5_sc_offset+r*24+b*12,12);
        std::memcpy(p+16,src+q5_qh_offset+r*64+b*32,32);
        std::memcpy(p+48,src+r*ql_stride+b*128,128);
    }
    return true;
}
} // namespace strata::prefill::mmq::probe::planar
