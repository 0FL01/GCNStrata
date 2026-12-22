#pragma once
// NEMO_LOOP=ready: a second chance to act, taken only where the model proposes it.
// No HIP here: tests/nemo_loop.cpp compiles the same rule and the same audit.
//
// Inside THINK every ID is drawn as usual. If that draw goes on thinking, a second
// independent draw is taken from the same scores with the same parameters. Only if
// that one is [/THINK] has the model proposed to act here; then, and only then, a
// second pass decodes what it would do. [/THINK] is appended and its own next IDs
// are followed for up to window rows while at each one a stock draw agrees with the
// first choice. If they all agree and a tool call was opened, the thought closes.
// Otherwise the first draw stands. With p the stock probability of [/THINK] and s
// that of drawing exactly that opening,
//   P([/THINK]) = p + P(stays)*p*s
// Ordinary continuation IDs keep their relative odds; control IDs stand. Hence
//   - where stock would not close (p=0) nothing can happen, however long the thought;
//   - stock closes always stand, and no closing chance is more than doubled;
//   - nothing counts IDs, looks at tool output or keeps state between draws: for
//     given IDs, seeds and parameters the outcome is the same after any rewind;
//   - a stock thought contains one stock close, so the expected number of
//     proposals, and so of second passes, is at most one per thought.
// The action that follows is sampled afresh by the stock sampler, not replayed.
// A final answer is never supported: only an opened call is, so finishing keeps
// the stock odds. Agreement says the model is settled, not that it is right.
//
// ready-shadow runs all of it but never closes a thought: same IDs as shipped t2
// for the same seeds, while the audit records what ready would have done.
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace nemo::proposal {
constexpr int window=16;
struct Controls { int open, close, tools, args, eos=2; };
inline bool stays(int id,const Controls& c) {
    return id!=c.open && id!=c.close && id!=c.tools && id!=c.eos;
}
// SplitMix64 of the request's seed for this draw. 1 is the second draw, the
// rehearsal uses 2 onwards. The first draw keeps the seed itself.
inline uint64_t reseed(uint64_t seed,uint64_t i) {
    uint64_t x=seed+i*0x9e3779b97f4a7c15u;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9u;
    x=(x^(x>>27))*0x94d049bb133111ebu;
    return x^(x>>31);
}

struct Opening { std::array<int,window> ids{}; int size=0, rows=0; bool supported=false; };
struct Choice { int first, draw; }; // argmax and stock draw of the same scores
// step(id,seed) decodes id on a branch and returns the choice after it.
template<class Step>
Opening rehearse(const Controls& c,uint64_t seed,Step step) {
    Opening out;
    int call=-1;
    bool args=false;
    for(int id=c.close;out.size<window;) {
        ++out.rows;
        const Choice next=step(id,reseed(seed,2+out.size));
        if(next.first!=next.draw) return out;
        out.ids[out.size++]=id=next.first;
        if(id==c.tools && call<0) call=out.size;
        if(id==c.args && call>0 && out.size>call+1) args=true;
        if(id==c.eos || id==c.open || id==c.close) break;
    }
    out.supported=args;
    return out;
}

// Counters since the last P/K, no IDs or text. The held opening is audit data
// only; no decision reads it.
struct Audit {
    long draws=0;                      // sampled inside THINK
    long proposals=0, supported=0, accepted=0;
    long after=0;                      // IDs a thought went on for past its first supported proposal
    long compared=0, same_tool=0, same_action=0; // that opening against the action then taken
    long rows=0;                       // decoded by second passes
    double us=0;
    Opening held;
    int at=-1;                         // IDs of held already matched, -1 before the thought ends

    void match(int id,const Controls& c) {
        const bool same=id==held.ids[at];
        if(same && ++at<held.size) return;
        bool tool=same;
        for(int i=0;i<at;++i) tool|=held.ids[i]==c.args;
        ++compared;
        same_tool+=tool;
        same_action+=same;
        held={};
        at=-1;
    }
    // Every committed draw, inside as it was before the draw.
    void follow(int id,bool inside,const Controls& c) {
        if(at>=0) return match(id,c);
        if(!held.supported) return;
        if(inside && stays(id,c)) { ++after; return; }
        if(inside && id==c.close) { at=0; return; }
        if(inside && id==c.tools) { // a call can end a thought by itself
            at=0;
            while(held.ids[at]!=id) ++at;
            return match(id,c);
        }
        held={};
    }
};

// again() is the second draw, second() the rehearsal. id is the first draw.
template<class Again,class Second>
int decide(int id,bool inside,bool act,const Controls& c,Audit& audit,Again again,Second second) {
    if(inside) {
        ++audit.draws;
        if(stays(id,c) && again()==c.close) {
            ++audit.proposals;
            const Opening opening=second();
            audit.rows+=opening.rows;
            if(opening.supported) {
                ++audit.supported;
                if(!audit.held.supported) audit.held=opening;
                if(act) { ++audit.accepted; id=c.close; }
            }
        }
    }
    audit.follow(id,inside,c);
    return id;
}

// Teacher-forced ceiling of all this, without a single draw. Along a recorded
// thought a gate on the second draw closes at row t with chance p(t)*s(t), s<=1.
// With every proposal accepted (s=1) the thought is still open after t with chance
// prod(1-p), so the recorded IDs it would not have generated number at most
//   saved = sum over t of 1-prod(1-p(i), i<=t)
// in expectation. For a constant s the saving lies between s*saved and saved.
inline double uniform(uint64_t x) { return double(x>>11)*0x1.0p-53; }
inline float half(uint16_t x) { // binary16; Q8 block scales are finite
    const int e=(x>>10)&31, m=x&1023;
    const float v=e ? std::ldexp(float(1024+m),e-25) : std::ldexp(float(m),-24);
    return x>>15 ? -v : v;
}
struct Chance { double p; bool exact; }; // of [/THINK]; an upper bound unless exact
struct Thought {
    int from=0, rows=0, exact=0;       // position of the opening ID; IDs that went on
    double hazard=0, loose=0;          // sum of p, and its part that is only bounded
    double saved=0, closed=0;          // closed: chance that s=1 has ended it by now
    double last=0;                     // p where the recording did end
    // Four independent positions distributed as the s=1 close: P the prefix of
    // this length to stand where the gate would have run its second pass.
    std::array<int,4> cuts{};
    void go_on(int pos,Chance x) {
        ++rows;
        exact+=x.exact;
        hazard+=x.p;
        if(!x.exact) loose+=x.p;
        const double w=(1-closed)*x.p;
        closed+=w;
        saved+=closed;
        for(int i=0;i<int(cuts.size());++i)
            if(uniform(reseed(uint64_t(pos),100+i))*closed<w) cuts[i]=pos;
    }
};
struct Tape {
    std::vector<Thought> done;         // thoughts seen from their opening ID to their end
    Thought now;
    bool open=false;
    // Every ID in order. chance(exact) describes the scores id was drawn from.
    template<class F> void row(int pos,int id,const Controls& c,F chance) {
        if(open) {
            if(stays(id,c)) now.go_on(pos,chance(false));
            else {
                now.last=chance(true).p;
                done.push_back(now);
                open=false;
            }
        }
        if(id==c.open) { now={}; now.from=pos; open=true; }
    }
};
} // namespace nemo::proposal
