#pragma once
// t2-credit lab policy: one random write strength per steered thought.
// P(+1)=P(-1)=1/2, and the T2 gain is .5*(1+strength*sign) on every row of the
// thought above age 64. The sign is a PRF of the thought's absolute opening
// position, so it is recomputed anywhere and never stored: decode, proposals,
// prefill tiles, rewind and RAM restore cannot disagree.
//
// The file is exactly 32 bytes, little-endian, in place of a gate:
//   0  8  "D13OPT01"     8  4  FP32 strength, 0..1 (0 is plain T2)
//  12  4  zero          16 16  random salt, new for every rollout
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
namespace nemo::credit_option {
// SipHash-2-4 of one 8-byte little-endian message.
constexpr uint64_t prf(uint64_t k0,uint64_t k1,uint64_t m) {
    uint64_t a=k0^0x736f6d6570736575u, b=k1^0x646f72616e646f6du;
    uint64_t c=k0^0x6c7967656e657261u, d=k1^0x7465646279746573u;
    const uint64_t last=uint64_t(8)<<56;
    for(int r=0;r<8;++r) {
        if(r==0) d^=m;
        if(r==2) { a^=m; d^=last; }
        if(r==4) { a^=last; c^=0xff; }
        a+=b; b=(b<<13)|(b>>51); b^=a; a=(a<<32)|(a>>32);
        c+=d; d=(d<<16)|(d>>48); d^=c;
        a+=d; d=(d<<21)|(d>>43); d^=a;
        c+=b; b=(b<<17)|(b>>47); b^=c; c=(c<<32)|(c>>32);
    }
    return a^b^c^d;
}
// Reference vector: key 00..0f, message 00..07.
static_assert(prf(0x0706050403020100u,0x0f0e0d0c0b0a0908u,0x0706050403020100u)==0x93f5f5799a932462u);

struct Policy {
    std::array<unsigned char,32> raw{};
    float strength=0;
    uint64_t key[2]={};
    int sign(int opening) const { return prf(key[0],key[1],uint64_t(opening))>>63 ? 1 : -1; }
    float gain(int opening) const { return 0.5f*(1.f+strength*float(sign(opening))); }
};
// Empty for any other file. As a gate, the magic would be a limit above 1.
inline std::optional<Policy> load(const char* path) {
    Policy p;
    std::ifstream input(path?path:"",std::ios::binary);
    if(!input.read(reinterpret_cast<char*>(p.raw.data()),p.raw.size()) || std::memcmp(p.raw.data(),"D13OPT01",8))
        return std::nullopt;
    uint32_t zero;
    std::memcpy(&p.strength,p.raw.data()+8,4);
    std::memcpy(&zero,p.raw.data()+12,4);
    std::memcpy(p.key,p.raw.data()+16,16);
    if(input.peek()!=std::ifstream::traits_type::eof() || input.bad() || zero ||
       !(p.strength>=0 && p.strength<=1) || std::signbit(p.strength))
        throw std::runtime_error("invalid t2-credit option policy");
    return p;
}
} // namespace nemo::credit_option
