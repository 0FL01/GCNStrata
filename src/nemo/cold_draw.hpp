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

// Probe only on the command thread. Clear uses the exact hot mass; merge
// replaces it. Mark dense fallbacks unavailable rather than imputing.
struct Interval {
    static constexpr int seats=8;
    int id[seats]={},rank[seats]={};
    double lo[seats]={}, hi[seats]={};
    double lower[seats]={}, upper[seats]={}, total=1.;
    void reset(double x) {
        total=1.;
        for (int i=0;i<seats;++i) rank[i]=0, lo[i]=hi[i]=x, lower[i]=upper[i]=0;
    }
    bool inside(int k,double u) const {
        const double t=u*total;
        return upper[k]>lower[k] && t>=lower[k] && (t<upper[k] || upper[k]==total);
    }
};
inline thread_local Interval* measure=nullptr;

// Rank order and serial FP64 CDF of sample_cpu. Sorts items in place.
template<class Best>
int draw(Best* items,int n,uint64_t seed) {
    if (measure) measure->reset(-1);
    if (n<1 || n>limit) return -1;
    if (n==1) {
        if (measure) {
            measure->reset(0);
            for (int k=0;k<Interval::seats;++k) if (measure->id[k]==items[0].id) {
                measure->rank[k]=1;
                measure->upper[k]=measure->hi[k]=1.;
            }
        }
        return items[0].id;
    }
    std::sort(items,items+n,[](Best a,Best b){
        return a.score!=b.score ? a.score>b.score : a.id<b.id;
    });
    // Each weight is at least the floor, so the prefix strictly increases
    // and p=1 includes all n.
    double cdf[limit], mass=0;
    for (int i=0;i<n;++i) cdf[i]=mass+=std::exp(double(items[i].score)-items[0].score);
    if (measure) {
        measure->reset(0);
        measure->total=mass;
        for (int i=0;i<n;++i) for (int k=0;k<Interval::seats;++k) if (measure->id[k]==items[i].id) {
            measure->rank[k]=i+1;
            measure->lower[k]=i?cdf[i-1]:0.;
            measure->upper[k]=cdf[i];
            measure->lo[k]=measure->lower[k]/mass;
            measure->hi[k]=measure->upper[k]/mass;
        }
    }
    const double target=sampling_detail::uniform(seed)*mass;
    return items[std::min(n-1,int(std::upper_bound(cdf,cdf+n,target)-cdf))].id;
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
