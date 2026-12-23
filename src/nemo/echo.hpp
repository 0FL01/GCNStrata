#pragma once
// Host-only bookkeeping for the t2-echo profile. Hypothesis: N equal
// thoughts can offer similar keys, multiplying their attention mass and taking
// slots from tool evidence. Once a turn ends, a thought that exactly repeats an
// earlier one ranks last for slots. The first copy, all actions and all
// tool results stay eligible. KV, index, GDP and prompt IDs are never changed.
#include "think.hpp"
#include <algorithm>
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
    static constexpr int block=256, eos=2;
    // A thought has at least two rows, so spans never exceed half the context.
    static int capacity_for(int ctx) { return ctx/2+1; }

    void bind(const ThinkTokens& tokens,EchoSpan* storage,int limit) {
        ids=tokens; table=storage; capacity=limit;
        reset();
    }
    void reset() {
        n=size=0; open=-1;
        thought.clear(); pending.clear(); thoughts.clear();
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
            if(open>=0 && thoughts.count(thought)) end=emit(end,open,n,n+1);
        }
        return {table,end};
    }

private:
    ThinkTokens ids;
    EchoSpan* table=nullptr;
    int capacity=0, n=0, size=0, open=-1;
    std::vector<int> thought;
    std::vector<std::pair<int,int>> pending; // repeats in the unfinished turn
    std::set<std::vector<int>> thoughts;     // exact content, never a hash

    int emit(int at,int lo,int hi,int from) const {
        for(;lo<hi;lo+=block) {
            if(at>=capacity) throw std::runtime_error("echo table overflow");
            table[at++]={lo,std::min(block,hi-lo),from,0};
        }
        return at;
    }
    void push(int id) {
        const int pos=n++;
        if(open>=0 && !ids.active(true,id)) {
            // Hide the opening marker and content, not the terminator.
            if(!thought.empty() && !thoughts.insert(thought).second) pending.emplace_back(open,pos);
            open=-1;
        }
        if(id==ids.open) { open=pos; thought.clear(); }
        else if(open>=0) thought.push_back(id);
        // The current turn always keeps its own reasoning, through its action.
        if(id==eos) {
            for(auto& p:pending) size=emit(size,p.first,p.second,pos+1);
            pending.clear();
        }
    }
};
} // namespace nemo
