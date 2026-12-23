#pragma once
// NEMO_LOOP=firm: shipped T2, and what the model writes outside THINK is drawn twice.
// No HIP here: tests/nemo_loop.cpp compiles the same rule and the same accounting.
//
// At temperature 1 without filters, an ID with chance p is written with chance p however
// clear the alternative was, in a path or a command as in a thought. Here a second
// independent draw is taken from the same scores, and the more probable of the two IDs
// stands. With above and below the chances of the more and less probable IDs,
//   P(id) = p*(1-above) + p*below
// so a rare ID needs two rare draws, about p*p, while equal alternatives stay equal.
// There is no threshold, and no tool, text or result is looked at.
//   - THINK, its end included, is drawn as before.
//   - EOS and [THINK] keep exactly their stock chance at every prefix: neither replaces a
//     draw nor is replaced. The rule itself favours neither stopping nor thinking again.
//   - It keeps no state: equal IDs and seeds decide equally after any rewind.
//   - Until a draw is replaced, the IDs are those of t2 with the same seeds.
// More probable is not more correct: a mistake that the model prefers gets likelier.
#include <algorithm>
#include <cmath>
#include <vector>

namespace nemo::firm {
struct Controls { int open, close, tools, args, eos=2; };
inline bool stock(int id,const Controls& c) { return id==c.open || id==c.eos; }

// Counters since the last P/K, no IDs or text.
struct Audit {
    long draws=0;                      // sampled outside THINK
    long second=0;                     // of these, not the first choice: drawn again
    long changed=0, selected=0;        // replaced; through the reply's first [ARGS]
    double us=0;                       // of second draws
    bool args=false;
};

// id is the first draw, winner the first choice if known (else -1), again() the second
// draw and score(id) its score: the draws may move the scores, so it is asked last.
template<class Again,class Score>
int decide(int id,bool inside,int winner,const Controls& c,Audit& audit,Again again,Score score) {
    if(inside) return id;
    ++audit.draws;
    if(id!=winner && !stock(id,c)) {
        ++audit.second;
        const int other=again();
        if(other!=id && !stock(other,c) && score(other)>score(id)) {
            id=other;
            ++audit.changed;
            audit.selected+=!audit.args;
        }
    }
    audit.args|=id==c.args;
    return id;
}

// The chance that decide replaces a first draw id, at temperature 1 without filters.
inline double beaten(const float* scores,int n,int id,const Controls& c) {
    if(stock(id,c)) return 0;
    const double peak=*std::max_element(scores,scores+n);
    double mass=0, above=0;
    for(int j=0;j<n;++j) {
        const double w=std::exp(scores[j]-peak);
        mass+=w;
        if(scores[j]>scores[id] && !stock(j,c)) above+=w;
    }
    return above/mass;
}

// The same along recorded IDs, without a draw: which actions firm could have altered, and
// where. An action runs from the end of a thought, or from a call without one, to EOS.
struct Action {
    int from=0, rows=0, other=0;       // first position; IDs; those that could be replaced
    double kept=1;                     // chance that all IDs through the first [ARGS] stand
    double content=0;                  // expected replacements after it
    double worst=0;                    // the largest single chance, and its position
    int at=0;
    bool args=false;
};
struct Tape {
    std::vector<Action> done;
    Action now;
    bool writing=false;
    // Every ID in order; inside: it was drawn in THINK. chance() is beaten for it.
    template<class F> void row(int pos,int id,bool inside,const Controls& c,F chance) {
        if(!writing) {
            const bool call=id==c.tools;
            if(id!=c.close && !call) return;
            writing=true;
            now={};
            now.from=pos+1;
            if(!call || inside) return; // the thought's own last draw
            now.from=pos;
        }
        const double x=chance();
        ++now.rows;
        now.other+=x>0;
        if(x>now.worst) { now.worst=x; now.at=pos; }
        if(now.args) now.content+=x;
        else now.kept*=1-x;
        now.args|=id==c.args;
        if(stock(id,c)) { done.push_back(now); writing=false; }
    }
    std::vector<Action> all() const {
        auto out=done;
        if(writing && now.rows) out.push_back(now); // the recording ends inside it
        return out;
    }
};
} // namespace nemo::firm
