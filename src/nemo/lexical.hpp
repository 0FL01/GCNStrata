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
    ids.resize(ids.size()/2);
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
// Restore canonical score slots before reducing either a target quarter
// or its restart replica (including Forecast's exact runner-up).
inline std::vector<uint16_t> quarter_map(const Bank& bank,int offset,int quarter,int rows) {
    std::vector<uint16_t> dst(rows);
    for (int j=0;j<rows;++j) {
        const int row=bank.tokens.at(offset+j)-quarter*rows;
        if (row<0 || row>=rows) throw std::runtime_error("invalid head row");
        dst[j]=uint16_t(row);
    }
    return dst;
}
// Extend only the restart end of GPU 3 after place_cold(). The last local
// hot rows of Q2 already exist; complete the half with its spill (194 H5).
// Return the physical-to-sorted output map for [Q3 draft | Q2 draft].
// Sorting before reduction preserves lower-ID ties, including the runner-up.
inline std::vector<uint16_t> fold_restart(int n,std::array<Bank,4>& banks) {
    const auto& q2=banks[2];
    auto& q3=banks[3];
    const int rows=n/4, half=rows/2;
    auto& v=q3.tokens;
    if (rows!=65536 || banks[0].spill || banks[1].spill ||
        int(v.size())<rows*2+half || v.size()%2)
        throw std::runtime_error("invalid restart bank");
    // place_cold rotated a leading cold row to the end for odd Q2 hot
    // counts. Move it and the unpaired last hot row before the paired
    // suffix. That last hot ID already belongs to the Q3 spill.
    auto hot=v.begin()+rows*2+half;
    if (v.end()-hot==half-q2.spill+2) {
        std::rotate(hot,v.end()-2,v.end());
    }
    if (!std::equal(q2.tokens.begin()+q2.spill,q2.tokens.begin()+half,v.end()-(half-q2.spill)))
        throw std::runtime_error("unexpected restart suffix");
    v.insert(v.end(),q2.tokens.begin(),q2.tokens.begin()+q2.spill);
    std::vector<int> physical(v.begin(),v.begin()+half);
    physical.insert(physical.end(),v.end()-half,v.end());
    auto sorted=physical;
    std::sort(sorted.begin(),sorted.end());
    if (std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end())
        throw std::runtime_error("duplicate restart token");
    std::vector<uint16_t> order(rows);
    for (int j=0;j<rows;++j)
        order[j]=uint16_t(std::lower_bound(sorted.begin(),sorted.end(),physical[j])-sorted.begin());
    return order;
}
// A restart can only narrow from a certified, already masked prefix.
// A positive Engram control exits the mask. Never re-open it within B/C.
enum class Pick { steady, full, masked, compact };
inline Pick restart(bool defer,bool masked,int foreign,const std::vector<unsigned char>& inlex,
                    const std::array<int8_t,1000>* controls,int id,int b=-1) {
    auto eligible=[&](int token) {
        return inlex[token] && (token>=int(controls->size()) || (*controls)[token]<=0);
    };
    return defer && masked && !foreign && controls && eligible(id) && (b<0 || eligible(b))
        ? Pick::masked : Pick::full;
}
// A compact disagreement is meaningful only if the existing child also
// competed. The two MINI shards are sorted independently (lexical spill).
inline bool competes(const std::vector<int>& mini,int child) {
    auto mid=mini.begin()+mini.size()/2;
    return std::binary_search(mini.begin(),mid,child) || std::binary_search(mid,mini.end(),child);
}
// Each sorted shard returns its local winner and optionally runner-up.
// A spill can move low IDs to later cards: resolve BOTH ties by global ID.
template<int Shards=4,class Best>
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
    for (int i=0;i<2*Shards;i+=2) {
        if (best[i].id<0 || best[i].id>=n) throw std::runtime_error("invalid draft scores");
        if (better(i,winner)) winner=i;
    }
    if (pair) {
        int second=winner+1;
        for (int i=0;i<2*Shards;i+=2) if (i!=winner && better(i,second)) second=i;
        runner=token(second);
        gap=best[winner].score-best[second].score;
    }
    return token(winner);
}
// Each host returns [fresh pair, child pair]. B is the proposed parent
// of C; a strong C only matters if that B survives the target draw.
struct Ballots {
    int fresh, child;
    float fresh_gap, child_gap;
    bool fork(int parent,bool recheck) const {
        // Retain AMBER's disputed checks. Outside that gate don't spend
        // a confident continuation on a weak fresh disagreement.
        return fresh!=parent && (recheck || fresh_gap>=1.f || child_gap<1.f);
    }
};
template<class Best>
inline Ballots ballots(const Best* hosts,int n,const int* ids) {
    Ballots result;
    auto pick=[&](int offset,float& gap) {
        const Best shards[]={hosts[offset],hosts[offset+1],hosts[offset+4],hosts[offset+5]};
        int runner;
        return merge<2>(shards,n,ids,true,runner,gap);
    };
    result.fresh=pick(0,result.fresh_gap);
    result.child=pick(2,result.child_gap);
    return result;
}
} // namespace nemo::lexical
