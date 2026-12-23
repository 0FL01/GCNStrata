#pragma once
// Host-only bookkeeping for the t2-echo profile. Hypothesis: N copies of the
// same reasoning offer similar keys, multiplying their attention mass and taking
// slots from tool evidence. Once a turn ends, the parts of its thoughts that
// were copied from earlier thoughts rank last for slots. First copies, novel
// details, all actions and all tool results stay eligible. KV, index, GDP and
// prompt IDs are never changed.
#include "think.hpp"
#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nemo {
// Rows [lo,lo+rows) rank last for every sparse query at position >= from.
struct EchoSpan { int lo, rows, from, pad; };
struct Veil { const EchoSpan* spans=nullptr; int count=0; };

// A pure function of the token prefix, so chunking, speculation and restores
// cannot change it. Without a table (every other profile) it does nothing.
struct EchoHistory {
    // A copy is a run of at least one DSA attention tile of equal IDs, at any
    // offset. A thought shorter than that must repeat as a whole.
    static constexpr int window=32;
    static constexpr int block=256, eos=2;
    // Every copied run has at least two rows and runs are disjoint, so spans
    // never exceed half the context.
    static int capacity_for(int ctx) { return ctx/2+1; }

    void bind(const ThinkTokens& tokens,EchoSpan* storage,int limit) {
        ids=tokens; table=storage; capacity=limit;
        // At most one entry per context position: never more than half full.
        size_t slots=1;
        while(slots<4*size_t(limit)) slots*=2;
        first.assign(slots,0);
        reset();
    }
    void reset() {
        n=size=0; open=-1;
        thought.clear(); pending.clear(); brief.clear();
        if(!seen.empty()) std::fill(first.begin(),first.end(),0);
        seen.clear();
    }
    // tokens[0] sits at position base. Positions already consumed are skipped.
    void extend(const int* tokens,int base,int count) {
        if(!table) return;
        if(base>n) throw std::runtime_error("echo history gap");
        for(int i=n-base;i<count;++i) push(tokens[i]);
    }
    // Spans that apply to at least one query at or before pos.
    Veil at(int pos) const {
        if(!table) return {};
        auto end=std::partition_point(table,table+size,[&](const EchoSpan& s){return s.from<=pos;});
        return {table,int(end-table)};
    }
    // Veil for the query at n+1 if the unverified ID next lands at n. Writes
    // only past size: concurrent at() readers and their kernels never see it.
    Veil preview(int next) const {
        if(!table) return {};
        int end=size;
        if(next==eos) {
            for(auto& p:pending) end=emit(end,p.first,p.second,n+1);
            if(open>=0) for(auto& r:copies()) end=emit(end,open+r.first,open+r.second,n+1);
        }
        return {table,end};
    }

private:
    using Runs=std::vector<std::pair<int,int>>;
    ThinkTokens ids;
    EchoSpan* table=nullptr;
    int capacity=0, n=0, size=0, open=-1;
    std::vector<int> thought;         // unfinished, from its opening marker
    Runs pending;                     // copies in the unfinished turn
    std::set<std::vector<int>> brief; // finished thoughts below one window
    std::vector<int> seen;            // the others, concatenated
    std::vector<int> first;           // open addressing: 1+offset in seen of
                                      // the first copy of each distinct window

    // Visit each window of the unfinished thought with its slot, which is empty
    // if no window in seen equals it. The hash only picks where to look: IDs
    // are always compared, so a collision cannot veil anything.
    template<class F> void windows(F visit) const {
        constexpr uint64_t mul=0x9e3779b97f4a7c15ull;
        uint64_t oldest=1, h=0;
        for(int i=0;i<window;++i) oldest*=mul;
        const size_t mask=first.size()-1;
        for(int i=0;i<int(thought.size());++i) {
            h=h*mul+uint32_t(thought[i]);
            if(i>=window) h-=uint32_t(thought[i-window])*oldest;
            const int lo=i+1-window;
            if(lo<0) continue;
            const auto ids=thought.begin()+lo;
            size_t slot=size_t((h*0xd6e8feb86659fd93ull)>>32)&mask;
            while(first[slot] && !std::equal(ids,ids+window,seen.begin()+first[slot]-1)) slot=(slot+1)&mask;
            visit(lo,slot);
        }
    }
    // Maximal runs of the unfinished thought covered by earlier windows.
    // A repeat within one thought is not a copy of finished reasoning.
    Runs copies() const {
        const int length=int(thought.size());
        Runs runs;
        if(length<window) {
            if(brief.count(thought)) runs.emplace_back(0,length);
            return runs;
        }
        windows([&](int lo,size_t slot) {
            if(!first[slot]) return;
            if(!runs.empty() && lo<=runs.back().second) runs.back().second=lo+window;
            else runs.emplace_back(lo,lo+window);
        });
        return runs;
    }
    void learn() {
        if(int(thought.size())<window) {
            if(thought.size()>1) brief.insert(thought); // not an empty thought
            return;
        }
        const int base=int(seen.size());
        seen.insert(seen.end(),thought.begin(),thought.end());
        windows([&](int lo,size_t slot) { if(!first[slot]) first[slot]=base+lo+1; });
    }
    int emit(int at,int lo,int hi,int from) const {
        for(;lo<hi;lo+=block) {
            if(at>=capacity) throw std::runtime_error("echo table overflow");
            table[at++]={lo,std::min(block,hi-lo),from,0};
        }
        return at;
    }
    void push(int id) {
        const int pos=n++;
        if(open>=0 && !ids.active(true,id)) { // the terminator is never hidden
            for(auto& r:copies()) pending.emplace_back(open+r.first,open+r.second);
            learn();
            open=-1;
        }
        if(id==ids.open) { open=pos; thought.assign(1,id); }
        else if(open>=0) thought.push_back(id);
        // The current turn always keeps its own reasoning, through its action.
        if(id==eos) {
            for(auto& p:pending) size=emit(size,p.first,p.second,pos+1);
            pending.clear();
        }
    }
};
} // namespace nemo
