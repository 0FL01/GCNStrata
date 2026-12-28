#pragma once
// Inside nemo. A view, not a manifest: ring commits change GDP pointers.
// Session is also the boundary used by the host-only RAM planner test.
using StateHash=uint64_t(*)(const void*,size_t);
inline StateHash state_hash() {
    static auto lib=dlopen("libxxhash.so.0",RTLD_NOW|RTLD_LOCAL);
    static auto hash=lib?reinterpret_cast<StateHash>(dlsym(lib,"XXH3_64bits")):nullptr;
    return hash;
}

template<class S> struct StateLayout {
    S& s;
    // Layer::states follows the committed history/matrix pair, never the
    // speculative banks. Visit in logical block order, selecting each owner.
    template<class Layer,class F> static void recurrent(Layer& l,F f) {
        for(Span h:l.states) f(h);
    }
    template<class F> void history(F f) const {
        for(auto& stage:s.stages) {
            if (stage->echo) {
                stage->echo->select();
                for(auto& b:stage->echo->blocks) recurrent(b->l,f);
            }
            stage->select();
            for(auto& b:stage->blocks) recurrent(b->l,f);
        }
    }
    size_t words() const {
        size_t n=0;
        s.history([&](Span h){n+=h.count;});
        return n;
    }

    // Target coordinates [lo,hi). MTP row t-1 pairs hidden[t-1] with
    // embed[t], so there is no BOS row. Clip both slab and copy identically.
    struct Rows {
        Span row;
        int shift;
        int index(int t) const {return std::max(0,t-shift);}
        float* at(int t) const {return row.ptr+index(t)*row.count;}
        size_t bytes(int lo,int hi) const {return (index(hi)-index(lo))*row.count*sizeof(float);}
    };
    template<class Layer,class F> static void target(Layer& l,F f) {
        for(Span h:l.caches) f(Rows{h,0}); // KV then index
    }
    template<class F> void mtp(F f) const {
        for(Span h:s.draft->layer.caches) f(Rows{h,1});
    }
    template<class F> void rows(int d,F f) const {
        for(auto& b:s.stages[d]->blocks) target(b->l,f);
        if(!d && s.draft) mtp(f);
    }

    Span hidden() const {return {s.previous,s.previous?size_t(width):0};}
    Span scores() const {return {s.scores.data(),vocab};}
    static bool device_scores(int winner) {return winner>=0;}
    // RAM points and disk checkpoints store materialized scores, not the
    // live split-head shortlist. Both formats require a normalized hidden.
    static size_t point_bytes(size_t n) {return (n+vocab+width)*sizeof(float);}
    static void prepare(Checkpoint& cp,int pos,size_t n) {
        cp.pos=pos;
        cp.state.resize(n); cp.scores.resize(vocab); cp.hidden.resize(width);
    }
    template<class F> static void point(Checkpoint& cp,F f) {
        f(cp.state.data(),cp.state.size()*sizeof(float));
        f(cp.scores.data(),cp.scores.size()*sizeof(float));
        f(cp.hidden.data(),cp.hidden.size()*sizeof(float));
    }

    void reset_copy_index() const {
        if(s.ac_indexed>12) {
            s.ac_indexed=12;
            std::fill(s.ac_last.begin(),s.ac_last.end(),-1);
        }
    }
    void restore_policy(int hits) const {
        s.split->ranked=false; // regenerate from exact scores
        s.split->current=false; // unit tiles belong to the overwritten projection
        s.observed=false;
        s.draft->reset_policy();
        s.draft->hits=hits;
    }
    // RAM can resume inside a branch. Unlike SL, it must derive the lexical
    // window from the actual restored IDs, not the parked tip's metadata.
    void lexical_window() const {
        int n=std::min(int(s.tokens.size()),DraftHead::window);
        s.draft_head->foreign=DraftHead::window;
        if(n) s.draft_head->note(s.tokens.data()+s.tokens.size()-n,n);
    }
};
