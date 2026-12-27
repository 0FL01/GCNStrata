#pragma once
#include "hot96-public.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace nemo::lexical {
// Draft uses the original half. A shorter target prefix uses the same key.
inline std::vector<int> shortlist(const std::vector<uint8_t>& ascii, int count=0) {
    std::vector<int> ids(ascii.size());
    std::iota(ids.begin(),ids.end(),0);
    auto key=[&](int i){ return ascii[i] ? int64_t(i) : int64_t(i)*8; };
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){ return key(a)<key(b); });
    ids.resize(count ? count : ids.size()/2);
    std::sort(ids.begin(),ids.end());
    return ids;
}

// H5: both early quarters have a surplus, both late ones a deficit.
// A single paired bank per card: [other hot | local hot | local cold].
// Draft reads the first half-quarter, target reads the last quarter.
// Keep the overlapping boundaries even so no Q8 pair straddles either.
struct Bank {
    std::vector<int> tokens;  // physical order, global IDs
    int spill=0;
};
inline std::array<Bank,4> plan(int n,const std::vector<int>& ids) {
    if (n<=0 || n%16 || int(ids.size())!=n/2 || !std::is_sorted(ids.begin(),ids.end()) ||
        ids.front()<0 || ids.back()>=n || std::adjacent_find(ids.begin(),ids.end())!=ids.end())
        throw std::runtime_error("invalid lexical half");
    const int rows=n/4, small=rows/2;
    std::array<Bank,4> result;
    std::vector<int> spare;
    auto it=ids.begin();
    for (int d=0;d<4;++d) {
        auto end=std::lower_bound(it,ids.end(),(d+1)*rows);
        int local=std::min(small,int(end-it)) & ~1;
        auto& b=result[d];
        b.spill=small-local;
        b.tokens.insert(b.tokens.end(),it,it+local);
        spare.insert(spare.end(),it+local,end);
        it=end;
    }
    auto next=spare.begin();
    for (int d=0;d<4;++d) {
        auto& b=result[d];
        auto& v=b.tokens;
        // Sort order inside each draft shard is part of the tie policy.
        if (b.spill && !v.empty() && next[b.spill-1]>=v.front())
            throw std::runtime_error("unsupported lexical distribution");
        v.insert(v.begin(),next,next+b.spill);
        next+=b.spill;
        std::vector<bool> used(rows);
        for (int i=b.spill;i<small;++i) used[v[i]-d*rows]=true;
        for (int i=0;i<rows;++i) if (!used[i]) v.push_back(d*rows+i);
    }
    return result;
}
// GPU 3: [draft | Q3 cold | Q0/Q1 cold | Q2 cold | Q2 hot]. The cold
// projection and the restart replica both read contiguous row intervals.
// Extend the bank from plan() without changing the existing target view.
inline std::vector<int> place_cold(int n,const std::vector<int>& ids,Bank& bank) {
    const int rows=n/4;
    auto& v=bank.tokens;
    std::vector<bool> hot(n);
    for (int id:ids) hot[id]=true;
    for (int id=0;id<3*rows;++id) if (!hot[id]) v.push_back(id);
    std::vector<int> cold(v.begin()+rows/2,v.end());
    if (int(cold.size())!=n/2) throw std::runtime_error("unexpected lexical Q3 tail");
    for (int id=2*rows;id<3*rows;++id) if (hot[id]) v.push_back(id);
    // Rotate one row if needed to align the Q8 restart view to a pair.
    if (v.size()%2) v.push_back(v[v.size()-rows]);
    return cold;
}
inline std::vector<int> public_prior(const std::vector<int>& ids) {
    std::array<int,4> counts{};
    std::vector<int> hot;
    for (int id:ids) if (hot96_public::contains(id)) {
        ++counts[id/65536];
        hot.push_back(id);
    }
    if (counts!=std::array<int,4>{43130,27680,12036,15458})
        throw std::runtime_error("unexpected public prior membership");
    return hot;
}
// D19: keep all original draft and full-quarter offsets. Append one compact
// target shard on each receiver. GPU 3 starts cold at the existing Q3 view,
// then reads missing Q0/Q1/Q2; finish Q2 for the contiguous restart replica.
inline std::vector<int> splice(int n,const std::vector<int>& hot,int receivers,std::array<Bank,4>& banks) {
    if (receivers!=3 && receivers!=4) throw std::runtime_error("invalid target receivers");
    const int rows=n/4, shard=int(hot.size())/receivers;
    if (!shard || shard%2048 || shard>rows/2 || int(hot.size())!=receivers*shard ||
        hot.front()<0 || hot.back()>=n || !std::is_sorted(hot.begin(),hot.end()) ||
        std::adjacent_find(hot.begin(),hot.end())!=hot.end())
        throw std::runtime_error("unsupported target splice");
    auto& b=banks.back();
    auto& v=b.tokens;
    const auto q3=std::lower_bound(hot.begin(),hot.end(),3*rows);
    // Only the public prior can reuse the entire local Q3 draft prefix.
    if (q3!=hot.end() && (n!=262144 || receivers!=4 || shard!=24576 ||
        !std::equal(q3,hot.end(),v.begin()+b.spill,v.begin()+rows/2)))
        throw std::runtime_error("unsupported target Q3 overlap");
    for (int d=0;d<3;++d) {
        auto first=hot.begin()+d*shard;
        auto& v=banks[d].tokens;
        v.insert(v.end(),first,first+shard);
    }
    std::vector<bool> early(n);
    for (int id:hot) early[id]=true;
    for (int id=0;id<3*rows;++id) if (!early[id]) v.push_back(id);
    std::vector<int> cold(v.begin()+(q3==hot.end() ? b.spill : rows/2),v.end());
    for (int id:hot) if (id>=2*rows && id<3*rows) v.push_back(id);
    if (v.size()%2) v.push_back(v[v.size()-rows]);
    if (receivers==4) v.insert(v.end(),hot.end()-shard,hot.end());
    return cold;
}
// Each sorted shard returns its local winner and optionally runner-up.
// A spill can move low IDs to later cards: resolve BOTH ties by global ID.
template<class Best>
inline int merge(const Best* best,int n,const int* lex,bool pair,int& runner,float& gap) {
    auto token=[&](int k) {
        if (best[k].id<0 || best[k].id>=n) throw std::runtime_error("invalid draft scores");
        int index=k/2*n+best[k].id;
        return lex ? lex[index] : index;
    };
    auto better=[&](int a,int b) {
        return best[a].score>best[b].score ||
               (best[a].score==best[b].score && token(a)<token(b));
    };
    int winner=0;
    for (int i=0;i<8;i+=2) {
        if (best[i].id<0 || best[i].id>=n) throw std::runtime_error("invalid draft scores");
        if (better(i,winner)) winner=i;
    }
    if (pair) {
        int second=winner+1;
        for (int i=0;i<8;i+=2) if (i!=winner && better(i,second)) second=i;
        runner=token(second);
        gap=best[winner].score-best[second].score;
    }
    return token(winner);
}
} // namespace nemo::lexical
