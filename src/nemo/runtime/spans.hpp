#pragma once
// Included inside nemo. NEMO_STATE_TEST only, command G: chosen spans of a prompt, from the
// prefill that reads it. A span is either scored, like W but nothing between the spans, or its
// mean residual is read, like U but where stage 1 hands over to block 22. Both are already in
// pinned host memory. State, scores and draws of the session are not affected.
// tools/nemo_bench/hindsight.py finds detours in recorded sessions with these.
struct Spans {
    static constexpr int most=4096;
    struct Span {
        int lo=0, hi=0;
        bool mean=false;
        int at=-1;                     // first row read; lo, unless it was reused
        long rows=0;
        double nats=0;
        std::vector<double> sum;       // only once a row of a mean is read
    };
    Session& s;
    Score score;
    std::vector<Span> all;
    explicit Spans(Session& session): s(session), score(session) {}
    bool available() const { return score.available(); }
    void begin() { for(auto& x:all) { x.at=-1; x.rows=0; x.nats=0; x.sum.clear(); } }

    // From commit, like Score::read and ThoughtMean::read.
    void read(const int* ids,int count) {
        const int base=int(s.tokens.size());
        for(auto& x:all) for(int j=std::max(base ? 0 : 1,x.lo-base);j<count && base+j<x.hi;++j) {
            if(!x.rows++) x.at=base+j;
            if(!x.mean) { x.nats+=score.loss(s.previous+size_t(j)*width,ids[j]); continue; }
            x.sum.resize(wide);
            const float* r=s.pinned+(size_t(s.batch)+j)*wide;
            for(int i=0;i<wide;++i) x.sum[i]+=r[i];
        }
    }
    void print(std::ostream& out) const {
        out<<"SPANS "<<all.size();
        for(const auto& x:all) {
            out<<" | "<<x.at<<' '<<x.rows<<' '<<std::llround(x.nats*1e3);
            for(double v:x.sum) {
                if(!std::isfinite(v)) throw std::runtime_error("nonfinite residual");
                char text[32];
                std::snprintf(text,sizeof(text)," %.9g",v/x.rows);
                out<<text;
            }
        }
        out<<std::endl;
    }
};
