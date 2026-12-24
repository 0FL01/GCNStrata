#pragma once
// t2-credit: one learned write strength per steered thought. Host code only.
// The T2 gain is .5*(1+strength*sign) on every row of a thought from age 65.
// sign=+1 with probability sigmoid(z), z=clamp(offset+v.x,-limit,limit), chosen
// once at age 65. x is the normalized block-12 probe shortcut (entry,
// two ramp shifts), not the single-shift primary. Both training and serving
// read this row before the sign has acted anywhere in the thought.
// The uniform number is a PRF of the thought's absolute opening position. It
// never touches the sampling RNG.
//
// Policy file, little-endian, exactly 12336 bytes:
//   0  8  "D13OPT02"     8  4  FP32 strength, exactly 0.5
//  12  4  zero          16 16  salt
//  32  8  FP64 offset   40  8  FP64 limit, 0<limit<=32   48  FP32 v[3072]
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace nemo::credit {
inline constexpr int inputs=3072, decision_age=65;
inline constexpr size_t file_bytes=48+inputs*sizeof(float);
static_assert(file_bytes==12336);

// The pin is checked on the bytes this process loaded, not on a path. Do not
// use snapshot::sha here: serving must not depend on AF_ALG being permitted.
inline std::string sha256(const unsigned char* data,size_t n) {
    static constexpr uint32_t k[64]={
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    const auto rotr=[](uint32_t x,int r){return (x>>r)|(x<<(32-r));};
    std::vector<unsigned char> m(data,data+n);
    m.push_back(0x80);
    while(m.size()%64!=56) m.push_back(0);
    for(int shift=56;shift>=0;shift-=8) m.push_back((unsigned char)((uint64_t(n)*8)>>shift));
    for(size_t at=0;at<m.size();at+=64) {
        uint32_t w[64], s[8];
        for(int i=0;i<16;++i) {
            const unsigned char* p=m.data()+at+4*i;
            w[i]=uint32_t(p[0])<<24|uint32_t(p[1])<<16|uint32_t(p[2])<<8|uint32_t(p[3]);
        }
        for(int i=16;i<64;++i) {
            const uint32_t a=w[i-15], b=w[i-2];
            w[i]=w[i-16]+(rotr(a,7)^rotr(a,18)^(a>>3))+w[i-7]+(rotr(b,17)^rotr(b,19)^(b>>10));
        }
        std::copy_n(h,8,s);
        for(int i=0;i<64;++i) {
            const uint32_t e=s[4], a=s[0];
            const uint32_t t=s[7]+(rotr(e,6)^rotr(e,11)^rotr(e,25))+((e&s[5])^(~e&s[6]))+k[i]+w[i];
            const uint32_t u=(rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&s[1])^(a&s[2])^(s[1]&s[2]));
            for(int j=7;j>0;--j) s[j]=s[j-1];
            s[4]+=t;
            s[0]=t+u;
        }
        for(int j=0;j<8;++j) h[j]+=s[j];
    }
    std::string hex;
    for(uint32_t x:h) for(int shift=28;shift>=0;shift-=4) hex+="0123456789abcdef"[(x>>shift)&15];
    return hex;
}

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

// Top 53 bits only, so the conversion is exact and z=0 is the highest bit.
inline int draw(uint64_t h,double z) {
    return double(h>>11)*0x1p-53>=1/(1+std::exp(z)) ? 1 : -1;
}

// row is the absolute position of the ID with age 65.
struct Choice {
    int row, sign;
    double z;
    bool operator==(const Choice& o) const { return row==o.row && sign==o.sign && z==o.z; }
};
static_assert(sizeof(Choice)==16); // hashed as bytes by the RAM seal
using Choices=std::vector<Choice>;
inline size_t before(const Choices& all,int row) {
    return size_t(std::lower_bound(all.begin(),all.end(),row,[](const Choice& c,int r){return c.row<r;})-all.begin());
}

struct Policy {
    std::string sha;
    float strength=0;
    uint64_t key[2]={};
    double offset=0, limit=0;
    std::array<float,inputs> v{};
    uint64_t noise(int row) const { return prf(key[0],key[1],uint64_t(row-(decision_age-1))); }
    // What the same noise would choose at z=0. Telemetry only.
    int uniform(int row) const { return noise(row)>>63 ? 1 : -1; }
    float gain(int sign) const { return 0.5f*(1.f+strength*float(sign)); }
    // One order, no tiles or threads. FP32 products are exact in FP64, so a
    // fused multiply-add gives the same sum.
    double logit(const float* x) const {
        double z=offset;
        for(int j=0;j<inputs;++j) z+=double(v[j])*double(x[j]);
        if(!std::isfinite(z)) throw std::runtime_error("nonfinite t2-credit logit");
        return std::clamp(z,-limit,limit);
    }
    Choice choose(int row,const float* x) const {
        const double z=logit(x);
        return {row,draw(noise(row),z),z};
    }
};

inline Policy load(const char* path,const std::string& pin) {
    std::array<unsigned char,file_bytes> raw;
    std::ifstream input(path?path:"",std::ios::binary);
    if(!input.read(reinterpret_cast<char*>(raw.data()),std::streamsize(raw.size())) ||
       input.peek()!=std::ifstream::traits_type::eof() || input.bad())
        throw std::runtime_error("expected a 12336-byte t2-credit policy");
    Policy p;
    p.sha=sha256(raw.data(),raw.size());
    if(p.sha!=pin) throw std::runtime_error("t2-credit policy SHA mismatch");
    uint32_t zero;
    std::memcpy(&p.strength,raw.data()+8,4);
    std::memcpy(&zero,raw.data()+12,4);
    std::memcpy(p.key,raw.data()+16,16);
    std::memcpy(&p.offset,raw.data()+32,8);
    std::memcpy(&p.limit,raw.data()+40,8);
    std::memcpy(p.v.data(),raw.data()+48,sizeof(p.v));
    if(std::memcmp(raw.data(),"D13OPT02",8) || zero || p.strength!=0.5f || !std::isfinite(p.offset) ||
       !(p.limit>0 && p.limit<=32) ||
       !std::all_of(p.v.begin(),p.v.end(),[](float a){return std::isfinite(a);}) ||
       std::all_of(p.v.begin(),p.v.end(),[](float a){return a==0;}))
        throw std::runtime_error("invalid t2-credit policy");
    return p;
}

// A sign outlives the row that chose it, so it is part of the prefix, like a KV
// row: addressed by position, valid below the token cursor and overwritten by
// the next pass from any earlier position. It is never looked up by IDs. A
// rejected proposal, another image under the same IDs or a different suffix
// therefore cannot supply one, and no entry survives its prefix.
struct Option {
    Policy policy;
    Choices choices; // ascending rows
    std::array<float,inputs> x;
    explicit Option(Policy p): policy(std::move(p)) {}
    void truncate(int row) { while(!choices.empty() && choices.back().row>=row) choices.pop_back(); }
    const Choice& at(int row) const {
        const size_t i=before(choices,row);
        if(i==choices.size() || choices[i].row!=row) throw std::runtime_error("t2-credit decision is missing");
        return choices[i];
    }
    // Gain of a run that starts at this row and age and stays in one thought.
    // read(x) fetches the shortcut input of the first row, once per thought.
    template<class Read> float gain(int row,int age,Read read) {
        const int decided=row-(age-decision_age);
        if(age==decision_age) {
            read(x.data());
            truncate(row);
            choices.push_back(policy.choose(row,x.data()));
        }
        return policy.gain(at(decided).sign);
    }
};
} // namespace nemo::credit
