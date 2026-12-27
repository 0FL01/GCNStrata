#pragma once
#include <array>
// Stage 0 only. A text ID determines its embedding and all six raw GDP
// projections. Neither the convolution nor any later state belongs here.
namespace nemo::first {
constexpr int slots=512;
struct Tags {
    std::array<int,slots> id{};
    static unsigned index(int token) { return (unsigned(token)*2654435761u) >> 23; }
    bool hit(int token) const { return id[index(token)]==token+1; }
    void evict(int token) { id[index(token)]=0; }
    void publish(int token) { id[index(token)]=token+1; }
    void clear() { id.fill(0); }
};
static_assert(sizeof(unsigned)==4 && slots==(1<<9));
// Each access publishes its replacement only after enqueue succeeds. Empty
// slots precede all accessed slots, including an aborted replacement.
template<int Size> struct Eight {
    static_assert(Size>=16 && !(Size&(Size-1)) && Size<=32768);
    struct Entry { int tag=0; unsigned long long at=0; };
    std::array<Entry,Size> entries{};
    unsigned long long clock=0;
    int find(int token) const {
        constexpr int sets=Size/8;
        int base=int((unsigned(token)*2654435761u / ((1u<<31)/sets*2u)) * 8);
        int oldest=base;
        for (int j=base;j<base+8;++j) {
            if (entries[j].tag==token+1) return j;
            if (entries[j].at<entries[oldest].at) oldest=j;
        }
        return oldest;
    }
    bool hit(int token,int slot) const {return entries[slot].tag==token+1;}
    void publish(int token,int slot) {entries[slot]={token+1,++clock};}
    void clear() {entries.fill({}); clock=0;}
};
} // namespace nemo::first
