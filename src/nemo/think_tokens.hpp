#pragma once

namespace nemo {
// Tekken controls are resolved from GGUF, not text in user messages. EOS
// is pinned to 2 by Model. A positive phase includes the current input row.
struct ThinkTokens {
    int open=-1, close=-1, tools=-1, inst=-1, tool=-1;
    static constexpr int window=9; // seed and eight following inputs
    bool seed(int id,bool step) const {
        return id==open || (step && (id==inst || id==tool));
    }
    int advance(int parent,int id,bool step) const {
        if(seed(id,step)) return step ? window : 1;
        if(!parent || id==close || id==tools || id==2) return 0;
        return step ? parent-1 : parent;
    }
    // Only the last window inputs can influence the next step, even after
    // rewind, a RAM branch change or a disk restore with proposals in flight.
    int tail(const int* tokens,int n) const {
        int phase=0;
        for(int i=n>window?n-window:0;i<n;++i) phase=advance(phase,tokens[i],true);
        return phase;
    }
    // A seed always starts a fresh GDP history, even inside another window.
    // Return the exclusive end and the phase of the last consumed row.
    int run_end(const int* tokens,int t,int n,int& phase,bool step) const {
        phase=advance(phase,tokens[t],step);
        int end=t+1;
        while(end<n && !seed(tokens[end],step)) {
            int next=advance(phase,tokens[end],step);
            if(bool(next)!=bool(phase)) break;
            phase=next;
            ++end;
        }
        return end;
    }
};
} // namespace nemo
