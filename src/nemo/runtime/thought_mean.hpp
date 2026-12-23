#pragma once
// Included inside nemo. NEMO_STATE_TEST only, command U: the mean residual that enters
// block 12, where the effort vector is added, over rows [lo,hi) of a prompt. Stage 0 has
// already written every row to pinned host memory for stage 1, so this is a host sum: no
// projection, no GPU work, nothing sampled and no state touched.
// tools/nemo_bench/outcome_direction.py learns a T2 input from these.
struct ThoughtMean {
    Session& s;
    int lo=0, hi=0;                    // hi 0 is off
    int at=-1;                         // first row read; lo, unless it was reused
    long rows=0;
    std::vector<double> sum=std::vector<double>(wide);
    explicit ThoughtMean(Session& session): s(session) {}
    void begin() { at=-1; rows=0; std::fill(sum.begin(),sum.end(),0.); }

    // From commit: tokens does not hold ids yet, and row j of this chunk is at j*wide.
    void read(int count) {
        const int base=int(s.tokens.size());
        for(int j=std::max(0,lo-base);j<count && base+j<hi;++j) {
            const float* r=s.pinned+size_t(j)*wide;
            if(!rows) at=base+j;
            for(int i=0;i<wide;++i) sum[i]+=r[i];
            ++rows;
        }
    }
    void print(std::ostream& out) const {
        out<<"MEAN "<<at<<' '<<rows;
        if(rows) for(double x:sum) {
            if(!std::isfinite(x)) throw std::runtime_error("nonfinite residual");
            char text[32];
            std::snprintf(text,sizeof(text)," %.9g",x/rows);
            out<<text;
        }
        out<<std::endl;
    }
};
