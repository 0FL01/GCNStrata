#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace nemo {
namespace sampling_detail {
// Ascending unsigned keys for descending finite IEEE floats. Both zeros tie.
inline uint32_t key(float score) {
    uint32_t bits;
    std::memcpy(&bits,&score,sizeof(bits));
    if (score==0) bits=0;
    return bits & 0x80000000u ? bits : bits ^ 0x7fffffffu;
}

// Dense, uncapped sampling needs the exact sorted summation order for top-p.
// Four stable byte passes preserve the input's ascending token-ID tie break.
inline void radix_order(const std::vector<float>& scores, std::vector<int>& order) {
    struct Entry { uint32_t key; int id; };
    std::vector<Entry> rows, scratch(order.size());
    rows.reserve(order.size());
    for (int id:order) rows.push_back({key(scores[id]),id});
    for (int shift=0;shift<32;shift+=8) {
        auto byte=[shift](Entry e){return (e.key>>shift)&255u;};
        int offsets[257]={};
        for (auto e:rows) ++offsets[byte(e)+1];
        std::partial_sum(offsets,offsets+257,offsets);
        for (auto e:rows) scratch[offsets[byte(e)]++]=e;
        rows.swap(scratch);
    }
    for (size_t i=0;i<rows.size();++i) order[i]=rows[i].id;
}
} // namespace sampling_detail

// Nonempty finite logits and validated Session::sample arguments.
inline int sample_cpu(const std::vector<float>& scores, double temp, double p, int k,
                      uint64_t seed, double min_p) {
    if (!temp || k==1) return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    const int n=int(scores.size());
    if (!k) k=n;
    auto better=[&](int a,int b){return scores[a]!=scores[b]?scores[a]>scores[b]:a<b;};
    std::vector<int> order;
    // A relative floor selects a prefix, so it commutes with top-k. For small
    // caps first find the prefix by heap, then test only those k logits.
    if (k<=256 || (!min_p && k<=1024 && n>=65536)) {
        order.resize(n);
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+k,order.end(),better);
        if (min_p>0) {
            const double peak=scores[order[0]], floor=std::log(min_p);
            while (k>1 && (double(scores[order[k-1]])-peak)/temp<floor) --k;
        }
    } else {
        if (min_p>0) {
            const double peak=*std::max_element(scores.begin(),scores.end()), floor=std::log(min_p);
            for (int i=0;i<n;++i)
                if ((double(scores[i])-peak)/temp>=floor) order.push_back(i);
            k=std::min(k,int(order.size()));
        } else {
            order.resize(n);
            std::iota(order.begin(),order.end(),0);
        }
        if (k==int(order.size()) && k>=4096) {
            sampling_detail::radix_order(scores,order);
        } else {
            if (k<int(order.size())) std::nth_element(order.begin(),order.begin()+k,order.end(),better);
            std::sort(order.begin(),order.begin()+k,better);
        }
    }
    if (k==1) return order[0];
    std::vector<double> cdf(k);
    double mass=0;
    for (int i=0;i<k;++i) cdf[i]=mass+=std::exp((double(scores[order[i]])-scores[order[0]])/temp);
    int last=int(std::lower_bound(cdf.begin(),cdf.end(),p*mass)-cdf.begin());
    double u=double(std::mt19937_64(seed)()>>11)*0x1.0p-53;
    return order[std::min(last,int(std::upper_bound(cdf.begin(),cdf.begin()+last+1,u*cdf[last])-cdf.begin()))];
}
} // namespace nemo
