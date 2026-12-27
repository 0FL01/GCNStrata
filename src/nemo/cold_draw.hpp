#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "sampling.hpp"

// Host half of the time-split target head (cold_head.hpp). T=p=1, k=0 with a
// relative floor depends only on the logits within log(min_p) of the peak.
// A draw from half the vocabulary is therefore THE draw once every other
// logit is known to miss that floor. No probability mass is estimated.
namespace nemo::cold_draw {
constexpr int limit=4096;

// Rank order and serial FP64 CDF of sample_cpu. Sorts items in place.
template<class Best>
int draw(Best* items,int n,uint64_t seed) {
    if (n<1 || n>limit) return -1;
    if (n==1) return items[0].id;
    std::sort(items,items+n,[](Best a,Best b){
        return a.score!=b.score ? a.score>b.score : a.id<b.id;
    });
    // Each weight is at least the floor, so the prefix strictly increases
    // and p=1 includes all n.
    double cdf[limit], mass=0;
    for (int i=0;i<n;++i) cdf[i]=mass+=std::exp(double(items[i].score)-items[0].score);
    const double target=sampling_detail::uniform(seed)*mass;
    return items[std::min(n-1,int(std::upper_bound(cdf,cdf+n,target)-cdf))].id;
}

// A prefix of Transit receipts covers disjoint whole tiles. Rebuild at
// each horizon: a later peak can move the floor, never lower it. The last
// rank of each tile is a bound only, not a known complete set of ties.
template<int Keep,class Best>
int unpack(const Best* receipt,int entries,const int* ids,double floor,Best* items,int capacity) {
    float peak=-__builtin_inff();
    for (int i=0;i<entries;i+=Keep) {
        if (receipt[i].id<0) return -1;
        peak=std::max(peak,receipt[i].score);
    }
    int n=0;
    for (int i=0;i<entries;i+=Keep) {
        if (double(receipt[i].score)-peak<floor) continue;
        if (double(receipt[i+Keep-1].score)-peak>=floor) return -1;
        for (int j=0;j<Keep-1 && double(receipt[i+j].score)-peak>=floor;++j) {
            if (n>=capacity) return -1;
            items[n++]={receipt[i+j].score,ids[receipt[i+j].id]};
        }
    }
    return n;
}

struct Verdict {
    int id=-1;        // exact draw, or -1 when only a full projection can tell
    bool clear=false; // no cold logit reaches the floor
};

// hot: all n survivors of the hot half with global IDs, sorted by draw().
// cold: the best Keep of every cold tile, descending, IDs local to the cold
// half; ids maps them to the vocabulary. A negative ID marks a special tile.
template<int Keep,class Best>
Verdict settle(const Best* hot,int n,int drawn,const Best* cold,int entries,const int* ids,
               double floor,uint64_t seed) {
    if (n<1 || drawn<0) return {};
    float top=cold[0].score;
    for (int i=0;i<entries;i+=Keep) {
        if (cold[i].id<0) return {};
        top=std::max(top,cold[i].score);
    }
    if (double(top)-hot[0].score<floor) return {drawn,true};
    // The peak itself may be cold. Apply the same subtraction as the device
    // and host filters to both halves, never a rounded peak+floor.
    const float peak=std::max(top,hot[0].score);
    std::vector<Best> items;
    for (int i=0;i<n;++i) if (double(hot[i].score)-peak>=floor) items.push_back(hot[i]);
    for (int i=0;i<entries;i+=Keep) {
        // The last kept item passes: the tile may hide another survivor.
        if (double(cold[i+Keep-1].score)-peak>=floor) return {};
        for (int j=0;j<Keep-1 && double(cold[i+j].score)-peak>=floor;++j)
            items.push_back({cold[i+j].score,ids[cold[i+j].id]});
    }
    return {draw(items.data(),int(items.size()),seed),false};
}
} // namespace nemo::cold_draw
