#pragma once
// Profile t2-renew: shipped T2, plus a second sparse read in DSA blocks 14 and 19.
// No HIP here: tests/nemo_renew.cpp runs the same rules on the host.
//
// A THINK query past the dense window asks twice: once as shipped, once with the rows
// of earlier thoughts withheld before the selection. The result is
//   first + gain*(again-first)
// but only if earlier thoughts took more of the first selection than the current
// thought did, and more than their share of the context. Otherwise the first read
// keeps its bits. The current thought is never withheld.
//
// Only IDs enter. One int per position is committed data in block 12's append-only
// cache, treated like a KV row by digests, RAM donors and rewind.
#include <cstddef>
#include <vector>
#include "think.hpp"
#ifdef __HIPCC__
#define NEMO_RENEW_FN __host__ __device__
#else
#define NEMO_RENEW_FN
#endif

namespace nemo::renew {
constexpr char recipe[]="renew1:14,19:2048:0.5"; // version : blocks : reads : gain
constexpr int reads=2048; // rows one sparse attention query keeps
constexpr float gain=0.5f;
constexpr int current_vote=4096;
static_assert(reads<current_vote);
// The blocks named in the recipe, one telemetry bit each; 0 for any other.
constexpr int bit(int block) { return block==14 ? 1 : block==19 ? 2 : 0; }

// known[i]: how many rows up to and including i are outside THINK. A row is private
// if it did not raise the count. before belongs to the row in front of a segment.
NEMO_RENEW_FN inline int tally(int before,int age,int i) { return age>0 ? before : before+i+1; }
NEMO_RENEW_FN inline bool withheld(const int* known,int i) { return known[i]==(i ? known[i-1] : 0); }
// For a query of causal length n and THINK age age, itself included: a row in front of
// the current thought. The opening ID belongs to it even on a nested restart.
NEMO_RENEW_FN inline bool past(int i,int n,int age) { return i<n-age; }
// A private row of the first selection casts one vote for its side; past and current
// share an int. Past support counts only if it beats current support.
NEMO_RENEW_FN inline int leading(int votes) {
    const int old=votes%current_vote;
    return old>votes/current_vote ? old : 0;
}
// Do not treat volume as preference: a full selection's worth of history must be
// available, and it must win more seats than its context share.
NEMO_RENEW_FN inline bool renews(int count,int n,int prior) {
    return prior>=reads && count*1LL*n>reads*1LL*prior;
}
// The whole gate. kept rows remain for the second read, which must be a full one.
NEMO_RENEW_FN inline bool opens(int known,int age,int n,int crowd) {
    const int kept=known+age;
    return kept>=reads && renews(crowd,n,n-kept);
}

// Rows of a tile that share a launch: all outside THINK, or THINK at consecutive ages
// from age on. The parent's age enters.
struct Segment { int at, count, age; };
inline std::vector<Segment> segments(const ThinkTokens& ids,const int* tokens,int n,int age) {
    std::vector<Segment> out;
    for(int i=0;i<n;++i) {
        const int next=ids.age(age,tokens[i]);
        if(i && (next ? age && next==age+1 : !age)) ++out.back().count;
        else out.push_back({i,1,next});
        age=next;
    }
    return out;
}

// What the attention blocks of the stage need. runs are the THINK rows of the tile.
// fired is telemetry, not state: one bit per block, rewritten whenever a row is.
struct Reread {
    int *known=nullptr, *fired=nullptr;
    std::vector<Segment> runs;
};
// Activated query x layer reads in these rows.
inline long activated(const int* fired,size_t count) {
    long total=0;
    for(size_t i=0;i<count;++i) total+=(fired[i]&1)+(fired[i]>>1&1);
    return total;
}
} // namespace nemo::renew
