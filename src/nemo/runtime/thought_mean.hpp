#pragma once
// Included inside nemo. Research only: NEMO_STATE_TEST, profile off, command U. The mean
// residual entering block 12, where the effort vector is added, over rows [lo,hi) of one
// prompt. Stage 0 has already handed every row to stage 1 through pinned host memory, so
// this is a host sum after the forward pass: no GPU work and no state touched.
//
// A result exists only if one accepted prompt computed the whole window and finished.
struct ThoughtMean {
    int lo=0, hi=0;                    // the armed window; hi 0 is off
    int next=-1;                       // the prompt row expected next; -1 reads nothing
    int rows=0;
    bool complete=false;
    std::vector<double> sum;

    void clear() { next=-1; rows=0; complete=false; }
    void arm(int from,int to) { clear(); lo=from; hi=to; }
    // reused rows are never computed again: a window that starts inside them has no mean.
    void begin(int reused,int size) {
        clear();
        if(!hi || reused>lo || hi>size) return;
        next=reused;
        sum.assign(wide,0.);
    }
    // Prompt rows base..base+count, contiguous at edge. Row order alone fixes the sum, so
    // chunks do not change it.
    void read(const float* edge,int base,int count,bool finished) {
        if(next<0) return;
        if(base!=next) return clear();
        for(int row=std::max(lo,base);row<std::min(hi,base+count);++row,++rows) {
            const float* r=edge+size_t(row-base)*wide;
            for(int i=0;i<wide;++i) sum[i]+=r[i];
        }
        next+=count;
        complete=finished && rows==hi-lo;
    }
    // MEAN lo rows v0 .. v9215, or MEAN -1 0 without a complete measurement.
    void print(std::ostream& out) const {
        if(!complete) { out<<"MEAN -1 0"<<std::endl; return; }
        for(double x:sum) if(!std::isfinite(x)) throw std::runtime_error("nonfinite residual");
        out<<"MEAN "<<lo<<' '<<rows;
        for(double x:sum) {
            char text[32];
            std::snprintf(text,sizeof(text)," %.17g",x/rows);
            out<<text;
        }
        out<<std::endl;
    }
};
