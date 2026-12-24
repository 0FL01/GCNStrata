#pragma once
// t2-credit lab policy: one random write strength per steered thought.
// The T2 gain is .5*(1+strength*sign) on every row of the thought above age 64.
// sign=+1 with probability sigmoid(z), z chosen once, at the row of age 65:
//   D13OPT01  z=0
//   D13OPT02  z=clamp(offset+v.x,-limit,limit), x = block 12's normalized
//             shortcut input at that row, after the steering ramp
// The uniform number behind the sign is a PRF of the thought's absolute opening
// position. It never touches the sampling RNG, and equal salts give policies
// common random numbers: at z=0 both formats draw the same signs.
//
// The file replaces a gate. Little-endian, exactly 32 or 12336 bytes:
//   0  8  magic          8  4  FP32 strength, 0..1 (0 is plain T2)
//  12  4  zero          16 16  random salt, new for every rollout
//  32  8  FP64 offset   40  8  FP64 limit, 0..32   48  FP32 v[3072]
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>
namespace nemo::credit_option {
inline constexpr int inputs=3072;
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

struct Policy {
    std::vector<unsigned char> raw;
    float strength=0;
    uint64_t key[2]={};
    bool learned=false;
    double offset=0, limit=0;
    std::array<float,inputs> v{};
    int sign(int opening) const { return prf(key[0],key[1],uint64_t(opening))>>63 ? 1 : -1; }
    int sign(int opening,double z) const { return draw(prf(key[0],key[1],uint64_t(opening)),z); }
    float gain(int sign) const { return 0.5f*(1.f+strength*float(sign)); }
    // One order, no tiles or threads. FP32 products are exact in FP64, so a
    // fused multiply-add gives the same sum.
    double logit(const float* x) const {
        double z=offset;
        for(int j=0;j<inputs;++j) z+=double(v[j])*double(x[j]);
        if(!std::isfinite(z)) throw std::runtime_error("nonfinite option logit");
        return std::clamp(z,-limit,limit);
    }
    // False if z is 0 for every x: the policy is then D13OPT01 with this
    // strength and salt, whose file is uniform().
    bool active() const {
        return learned && limit && (offset || std::any_of(v.begin(),v.end(),[](float a){return a!=0;}));
    }
    std::array<unsigned char,32> uniform() const {
        std::array<unsigned char,32> out;
        std::copy_n(raw.begin(),out.size(),out.begin());
        std::memcpy(out.data(),"D13OPT01",8);
        return out;
    }
};
// Empty for any other file. As a gate, either magic would be a limit above 1.
inline std::optional<Policy> load(const char* path) {
    Policy p;
    p.raw.resize(32);
    std::ifstream input(path?path:"",std::ios::binary);
    if(!input.read(reinterpret_cast<char*>(p.raw.data()),32)) return std::nullopt;
    p.learned=!std::memcmp(p.raw.data(),"D13OPT02",8);
    if(!p.learned && std::memcmp(p.raw.data(),"D13OPT01",8)) return std::nullopt;
    uint32_t zero;
    std::memcpy(&p.strength,p.raw.data()+8,4);
    std::memcpy(&zero,p.raw.data()+12,4);
    std::memcpy(p.key,p.raw.data()+16,16);
    bool ok=!zero && p.strength>=0 && p.strength<=1 && !std::signbit(p.strength);
    if(ok && p.learned) {
        p.raw.resize(48+sizeof(p.v));
        ok=bool(input.read(reinterpret_cast<char*>(p.raw.data())+32,std::streamsize(p.raw.size()-32)));
        std::memcpy(&p.offset,p.raw.data()+32,8);
        std::memcpy(&p.limit,p.raw.data()+40,8);
        std::memcpy(p.v.data(),p.raw.data()+48,sizeof(p.v));
        ok=ok && std::isfinite(p.offset) && p.limit>=0 && p.limit<=32 && !std::signbit(p.limit) &&
           std::all_of(p.v.begin(),p.v.end(),[](float a){return std::isfinite(a);});
    }
    if(!ok || input.peek()!=std::ifstream::traits_type::eof() || input.bad())
        throw std::runtime_error("invalid t2-credit option policy");
    return p;
}

// A learned sign depends on one earlier row, so rows after it must look it up.
// The key is every ID through that row, as a chained 128-bit hash. Phase holds
// it, and is always derived from committed IDs plus a pass's own: a rewind, a
// restore or a rejected proposal cannot leave a stale one.
struct Key {
    uint64_t a=0, b=0;
    bool operator<(const Key& o) const { return a!=o.a ? a<o.a : b<o.b; }
};
struct Phase {
    int age=0;
    bool keyed=false;       // learned policy or live capture; otherwise only age
    Key history, decision;  // through the last ID; through this thought's age 65
    void push(int next,int id) {
        age=next;
        if(!keyed) return;
        const uint64_t m=uint64_t(uint32_t(id))<<1;
        history=Key{prf(history.a,history.b,m),prf(history.a,history.b,m|1)};
        if(age==65) decision=history;
    }
};
// Not state: a pure function of (policy, IDs), kept for the process because
// every state it can restore was computed here, after its decision. Therefore
// a miss, or another z for the same IDs, is a broken contract and is fatal.
struct Decisions {
    struct Choice { double z; int sign; };
    std::map<Key,Choice> made;
    int choose(const Policy& policy,const Key& key,int opening,const float* x) {
        const double z=policy.logit(x);
        const auto [at,fresh]=made.emplace(key,Choice{z,policy.sign(opening,z)});
        if(!fresh && at->second.z!=z) throw std::runtime_error("option input differs between passes");
        return at->second.sign;
    }
    int recall(const Key& key) const {
        const auto at=made.find(key);
        if(at==made.end()) throw std::runtime_error("option decision is missing for this history");
        return at->second.sign;
    }
};

// What one pass read at a row of age 65. key is zero unless Phase is keyed.
struct Row { int opening, sign; Key key; std::array<float,inputs> x; };
// Live capture. rows holds every such pass since the last call, rejected
// proposals included; phase is that of all committed IDs after one sampled ID.
// Returns the row that this ID committed, if it is a decision. Only an ID of
// age 64 can leave a pass, its proposed child's, that a later call may commit.
inline std::optional<Row> take(std::deque<Row>& rows,const Phase& phase) {
    std::optional<Row> out;
    if(phase.age==65) {
        const auto at=std::find_if(rows.rbegin(),rows.rend(),[&](const Row& r) {
            return r.key.a==phase.decision.a && r.key.b==phase.decision.b;
        });
        if(!phase.keyed || at==rows.rend()) throw std::runtime_error("a sampled option decision was not captured");
        out=*at;
    }
    if(phase.age!=64) rows.clear();
    return out;
}
} // namespace nemo::credit_option
