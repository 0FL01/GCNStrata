#pragma once
// Host-only bookkeeping for the t2-echo profile. Shared text between thoughts
// is ordinary work. A stall is stricter: two turns in a row, each a verbatim
// repeat (reasoning and tool call) of some earlier turn. The result of the
// first repeat then changed nothing. From there on every copy of the repeated
// thoughts, including the original, ranks last for DSA slots. All other
// thoughts, all actions and all tool results stay eligible. Until a stall this
// is plain T2. KV, index, GDP and prompt IDs are never changed.
#include "think.hpp"
#include <algorithm>
#include <map>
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
    // Decode has queries in flight up to two rows past the verified ID. Acting
    // two rows after EOS keeps their veils independent of unverified guesses.
    static constexpr int delay=2;
    // A thought has at least two rows, so spans never exceed half the context.
    static int capacity_for(int ctx) { return ctx/2+1; }

    void bind(const ThinkTokens& tokens,EchoSpan* storage,int limit) {
        ids=tokens; table=storage; capacity=limit;
        reset();
    }
    void reset() {
        n=size=0; open=-1; last=nullptr;
        output.clear(); thoughts.clear(); turns.clear();
    }
    // tokens[0] sits at position base. Positions already consumed are skipped.
    void extend(const int* tokens,int base,int count) {
        if(!table) return;
        if(base>n) throw std::runtime_error("echo history gap");
        for(int i=n-base;i<count;++i) push(tokens[i]);
    }
    // Spans that apply to at least one query at or before pos. Final once the
    // IDs through pos-delay are known.
    Veil at(int pos) const {
        if(!table) return {};
        auto end=std::partition_point(table,table+size,[&](const EchoSpan& s){return s.from<=pos;});
        return {table,int(end-table)};
    }

private:
    using Runs=std::vector<std::pair<int,int>>;
    struct Turn { Runs thoughts; size_t hidden=0; }; // every copy, in order
    ThinkTokens ids;
    EchoSpan* table=nullptr;
    int capacity=0, n=0, size=0, open=-1;
    std::vector<int> output;               // this turn, from its first THINK
    Runs thoughts;                         // this turn's finished thoughts
    std::map<std::vector<int>,Turn> turns; // exact output, never a hash
    Turn* last=nullptr;                    // the previous turn, if a repeat

    void hide(Turn& turn,int from) {
        while(turn.hidden<turn.thoughts.size()) {
            auto [lo,hi]=turn.thoughts[turn.hidden++];
            for(;lo<hi;lo+=block) {
                if(size>=capacity) throw std::runtime_error("echo table overflow");
                table[size++]={lo,std::min(block,hi-lo),from,0};
            }
        }
    }
    void finish(int from) {
        Turn* repeat=nullptr;
        // A turn without both a thought and a call never counts as a repeat.
        if(!thoughts.empty() && std::find(output.begin(),output.end(),ids.tools)!=output.end()) {
            Turn& turn=turns[output];
            if(!turn.thoughts.empty()) repeat=&turn;
            turn.thoughts.insert(turn.thoughts.end(),thoughts.begin(),thoughts.end());
        }
        if(repeat && last) { hide(*last,from); hide(*repeat,from); }
        last=repeat; // any novel turn, such as an edit before a rerun, resets
        output.clear(); thoughts.clear();
    }
    void push(int id) {
        const int pos=n++;
        if(open>=0 && !ids.active(true,id)) {
            // Hide the opening marker and content, not the terminator.
            if(pos>open+1) thoughts.emplace_back(open,pos);
            open=-1;
        }
        if(id==ids.open) open=pos;
        if(id==eos) finish(pos+delay);
        else if(id==ids.open || !output.empty()) output.push_back(id);
    }
};
} // namespace nemo
