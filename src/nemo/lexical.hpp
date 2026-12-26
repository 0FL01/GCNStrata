#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace nemo::lexical {
// No new vocabulary heuristic: keep the original ASCII-priority half.
inline std::vector<int> shortlist(const std::vector<uint8_t>& ascii) {
    std::vector<int> ids(ascii.size());
    std::iota(ids.begin(),ids.end(),0);
    auto key=[&](int i){ return ascii[i] ? int64_t(i) : int64_t(i)*8; };
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){ return key(a)<key(b); });
    ids.resize(ids.size()*3/8);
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
    if (n<=0 || n%16 || int(ids.size())!=n*3/8 || !std::is_sorted(ids.begin(),ids.end()) ||
        ids.front()<0 || ids.back()>=n || std::adjacent_find(ids.begin(),ids.end())!=ids.end())
        throw std::runtime_error("invalid lexical half");
    const int rows=n/4, small=rows*3/8;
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
