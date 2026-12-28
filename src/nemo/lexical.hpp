#pragma once
#include "mini_c64.hpp"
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
// Use only with Simplex + Helix2: late target entirely on ranks 1 and 2.
// First 32768 draft rows of each quarter stay immutable. Quarter remaps
// restore full canonical order. Pack real Q1/Q2 cold rows first, and add
// only what is missing. Both cuts must be Q8 pairs and complete cold tiles.
struct Duet {
    static constexpr int half=65536, first=44*1024, second=2*half-first;
    static_assert(first%2048==0 && second%2048==0 && first>0 && second>0);
    static constexpr int rows(int d) { return d==1?first:d==2?second:0; }
    static void plan(std::array<Bank,4>& banks, std::vector<int>& cold) {
        if (cold.size()!=2*half) throw std::runtime_error("Duet expected cold half");
        std::vector<unsigned char> used(4*half);
        for (int id:cold) used.at(id)=1;
        int resident[3]={};
        for (int d:{1,2}) {
            auto& v=banks[d].tokens;
            if (v.size()!=size_t(half+banks[d].spill) || v.size()%2) throw std::runtime_error("Duet quarter");
            // Unpaired last lexical row may overlap a spill on another rank.
            auto tail=std::stable_partition(v.begin()+half/2,v.end(),[&](int i){return !used[i];});
            const int count=std::min(int(v.end()-tail)&~1,rows(d));
            resident[d]=count;
            for (auto it=v.end()-count;it!=v.end();++it) used[*it]=0;
        }
        // Drop the old cold-only stripe, not Q3.full, Q2 restart, or the two hot banks.
        auto& v=banks[3].tokens;
        const int lo=half+banks[3].spill, hi=int(v.size())-half-banks[2].spill;
        if (hi<lo || (lo|hi)%2) throw std::runtime_error("Duet restart");
        v.erase(v.begin()+lo,v.begin()+hi);
        std::vector<int> order;
        size_t k=0;
        for (int d:{1,2}) {
            auto& local=banks[d].tokens;
            for (int left=rows(d)-resident[d];left;--left) {
                while (!used.at(cold.at(k))) ++k;
                local.push_back(cold[k++]);
            }
            order.insert(order.end(),local.end()-rows(d),local.end());
        }
        auto check=order;
        std::sort(check.begin(),check.end());
        std::sort(cold.begin(),cold.end());
        if (check!=cold) throw std::runtime_error("Duet row cover");
        cold.swap(order);
    }
};

namespace simplex64 {
constexpr int V=262144,H=65536,keep=4;
struct Segment { int device,base,rows,tile,first; };
// first: index in the HOT-THEN-MIDDLE receipt. Cold has its own receipt starting at zero.
constexpr Segment spans[]={{0,0,22528,128,0},{2,22528,22528,128,704},{3,45056,20480,128,1408},{1,H,H,256,2048}};
constexpr int fast=2048,through_middle=3072,cold_count=1024;
constexpr auto part(int d){return spans[d==0 ? 0 : d==1 ? 3 : d-1];}
inline std::vector<int> layout(const std::vector<int>& sorted){
    if(sorted.size()!=2*H || sorted.front()<0 || sorted.back()>=V || !std::is_sorted(sorted.begin(),sorted.end()) || std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end())throw std::runtime_error("unexpected hot list");
    std::array<std::vector<int>,2> halves;
    for (unsigned i=0;i<sorted.size();++i) halves[!mini_c64::rank(i)].push_back(sorted[i]);
    std::vector<int> order;order.reserve(2*H);
    for(const auto& part:halves){
        if(part.size()!=H)throw std::runtime_error("unexpected early size");
        for(unsigned j=0;j<H;++j)order.push_back(part[(j*40503u)&65535u]);
    }
    return order;
}
}
// Sail moves whole Simplex tiles, not individual high-frequency tokens.
// Keep tile order AND lane order (including ties and the fourth-rank bound).
// After the shared 16 Ki horizon the interior cards each owe 96 Ki:
// 52+44 and 12+84. The cold stripes and all restart aliases stay in place.
namespace sail {
using simplex64::Segment;
constexpr int hot=16384;
constexpr Segment spans[]={{0,0,hot,128,0},{1,hot,hot,128,512},
                           {2,2*hot,hot,128,1024},{3,3*hot,hot,128,1536},
                           {1,65536,53248,256,2048},{2,118784,12288,256,2880}};
constexpr int rows(int d) { return hot+((d==1 || d==2) ? spans[d+3].rows : 0); }
static_assert(rows(1)+Duet::first==rows(2)+Duet::second);
inline std::vector<int> plan(const std::vector<int>& sorted,std::array<Bank,4>& banks) {
    const auto old=simplex64::layout(sorted);
    std::vector<int> order(old.size());
    for (auto part:spans) {
        const int tiles=part.rows/part.tile;
        for (int t=0;t<tiles;++t) {
            const int first=part.first+t*simplex64::keep;
            const auto* src=simplex64::spans;
            while (first>=src->first+src->rows/src->tile*simplex64::keep) ++src;
            const int tile=(first-src->first)/simplex64::keep;
            for (int j=0;j<part.tile/64;++j)
                std::copy_n(old.begin()+src->base+64*(tile+j*(src->rows/src->tile)),64,
                            order.begin()+part.base+64*(t+j*tiles));
        }
        auto& dst=banks[part.device].tokens;
        if (dst.size()%2) throw std::runtime_error("unaligned Sail bank");
        dst.insert(dst.end(),order.begin()+part.base,order.begin()+part.base+part.rows);
    }
    return order;
}
// The four early shards are a permutation of the exact 64K compact
// draft. Restore local scores in ascending *token* order, not physical
// order: otherwise even a pair of finite equal logits can change a fork.
inline std::vector<uint16_t> compact_index(const std::vector<int>& transit,
        const std::vector<int>& sorted,std::vector<int>& ids) {
    if (transit.size()!=8*hot || sorted.size()!=8*hot || !ids.empty())
        throw std::runtime_error("invalid deck extent");
    std::vector<int> expected;
    for (size_t i=0;i<sorted.size();++i) if (mini_c64::rank(i)) expected.push_back(sorted[i]);
    auto got=std::vector<int>(transit.begin(),transit.begin()+4*hot);
    std::sort(got.begin(),got.end());
    if (expected!=got || std::adjacent_find(got.begin(),got.end())!=got.end())
        throw std::runtime_error("incomplete deck");
    std::vector<uint16_t> dst(4*hot);
    for (int d=0;d<4;++d) {
        std::vector<int> local(hot);
        std::iota(local.begin(),local.end(),d*hot);
        std::sort(local.begin(),local.end(),[&](int a,int b){return transit[a]<transit[b];});
        for (int r=0;r<hot;++r) {
            dst[local[r]]=uint16_t(r);
            ids.push_back(transit[local[r]]);
        }
    }
    return dst;
}
} // namespace sail
inline std::vector<int> simplex_order(const std::vector<int>& sorted,std::array<Bank,4>& banks) {
    auto order = simplex64::layout(sorted);
    for (auto part : simplex64::spans) {
        auto& dst=banks[part.device].tokens;
        if (dst.size()%2) throw std::runtime_error("unaligned transit bank");
        dst.insert(dst.end(),order.begin()+part.base,order.begin()+part.base+part.rows);
    }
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
} // namespace nemo::lexical
