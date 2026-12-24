#pragma once
// Profile t2-brief: ordered T2, plus a bounded prior on the opening brief in the sparse
// attention of blocks 14 and 19. No HIP here: tests/nemo_brief.cpp runs the same rules.
//
// Softmax adds up rows. The brief has a fixed number of them, so every selected row of
// evidence or of the model's own text takes mass from it, however little each one weighs.
// For THINK queries with a tool result behind them, a selected brief row counts as
// min(2, others/brief) rows, never less than one: no prior while the brief holds half of
// the selection, and never more than one extra vote per row. Selection is untouched, so a
// brief that no query selected gets nothing. A head's brief share p becomes at most
// 2p/(1+p), which moves no more than 3-2*sqrt(2) = 17.2% of its mass.
//
// Everything follows from committed IDs. There is no state beyond T2's.
#include <cmath>
#include <vector>
#ifdef __HIPCC__
#define NEMO_BRIEF_FN __host__ __device__
#else
#define NEMO_BRIEF_FN
#endif

namespace nemo::brief {
constexpr char recipe[]="brief1:14,19:2"; // version : blocks : most votes per row
constexpr bool covers(int block) { return block==14 || block==19; }
constexpr int specials=1000, spans=4;

// Added to the logits of selected brief rows; kept is how many of total they are.
NEMO_BRIEF_FN inline float prior(int kept,int total) {
    const int others=total-kept;
    if(!kept || others<=kept) return 0.f;
    return logf(others>=2*kept ? 2.f : float(others)/float(kept));
}

struct Span { int from=0, to=0; };
struct Rows {
    Span span[spans];
    NEMO_BRIEF_FN bool has(int row) const {
        bool in=false;
        for(int i=0;i<spans;++i) in|=row>=span[i].from && row<span[i].to;
        return in;
    }
};
struct Controls { int system=-1, system_end=-1, inst=-1, inst_end=-1, tool_end=-1; };

// The brief: ordinary rows of system prompts and of the first request, up to the first
// [/INST]. BOS, delimiters, image rows, tool schemas and settings are not part of it.
struct Opening {
    Rows rows;
    int count=0;
    bool reading=false, joined=false, closed=false, overflow=false, evidence=false;
    void step(const Controls& c,int id,int pos) {
        if(closed) { evidence|=id==c.tool_end; return; }
        if(id==c.inst_end) { closed=true; return; }
        if(id<specials) {
            if(id==c.system || id==c.inst) reading=true;
            else if(id==c.system_end) reading=false;
            joined=false;
        } else if(reading) {
            if(!joined) {
                if(count==spans) overflow=true; // e.g. images: leave this prompt to T2
                else rows.span[count++].from=pos;
                joined=true;
            }
            if(!overflow) rows.span[count-1].to=pos+1;
        }
    }
    bool applies(int age) const { return age>0 && evidence && count && !overflow; }
};

// Query rows [from,to) of the current tile that carry the prior.
struct Focus {
    Rows rows;
    std::vector<Span> runs;
    // age and opening belong to the parent of the first row; opening leaves as the last's.
    template<class Think>
    void mark(const Think& think,const Controls& c,Opening& opening,const int* tokens,int pos,int n,int age) {
        runs.clear();
        for(int i=0;i<n;++i) {
            opening.step(c,tokens[i],pos+i);
            age=think.age(age,tokens[i]);
            if(!opening.applies(age)) continue;
            if(!runs.empty() && runs.back().to==i) ++runs.back().to;
            else runs.push_back({i,i+1});
        }
        rows=opening.rows; // final before any row applies
    }
    // The stretch of [at,end) from at on whose rows all carry the prior, or none does.
    Span stretch(int at,int end,bool& on) const {
        on=false;
        for(const Span& run:runs) {
            if(run.to<=at) continue;
            on=run.from<=at;
            const int stop=on ? run.to : run.from;
            return {at,stop<end ? stop : end};
        }
        return {at,end};
    }
};
} // namespace nemo::brief
