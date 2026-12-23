#pragma once
// Included inside nemo. NEMO_STATE_TEST only, command W: how probable the recorded IDs
// of a prompt are, from a given position on, from the prefill that reads them. Nothing
// is sampled. As in hazard.hpp the hidden of every row is already in pinned host memory;
// here each scored row takes one full projection. Temperature 1, no filters. State,
// scores and draws of the session are not affected.
struct Score {
    static constexpr int opening=16;   // rows after the first that are also summed alone
    Session& s;
    int from=0;                        // 0 is off
    int at=-1;                         // first row scored; from, unless it was reused
    long rows=0, top=0;                // top: the recorded ID was the first choice
    double first=0, head=0, all=0, us=0; // nats
    explicit Score(Session& session): s(session) {}
    bool available() const { return s.split && s.draft; }
    void begin() { at=-1; rows=top=0; first=head=all=us=0; }

    double loss(const float* x,int id) {
        auto& split=*s.split;
        constexpr int part=SplitHead::rows;
        const int winner=split.project_host(x);
        const double peak=split.best[winner/part].score;
        const double mass=cdf_detail::collect(split.shards(),peak,s.cdf_host,1.);
        if(!(mass>=1 && mass<=vocab)) throw std::runtime_error("invalid score mass");
        float value;
        HIP_OK(hipSetDevice(id/part));
        HIP_OK(hipMemcpy(&value,split.part[id/part].scores+id%part,sizeof(value),hipMemcpyDeviceToHost));
        if(!std::isfinite(value) || value>peak) throw std::runtime_error("invalid recorded score");
        top+=winner==id;
        return std::log(mass)+(peak-value);
    }
    // From commit like Hazard::rows: previous[j] is the hidden that ids[j] was drawn from.
    void read(const int* ids,int count) {
        const auto start=std::chrono::steady_clock::now();
        const int base=int(s.tokens.size());
        for(int j=std::max(base ? 0 : 1,from-base);j<count;++j) {
            const double x=loss(s.previous+size_t(j)*width,ids[j]);
            if(!rows) { at=base+j; first=x; }
            else if(rows<=opening) head+=x;
            all+=x;
            ++rows;
        }
        us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    }
    void print(std::ostream& out) const {
        auto milli=[](double x) { return long(x*1e3+.5); };
        out<<"SCORE "<<at<<' '<<rows<<' '<<top<<' '<<milli(first)<<' '<<milli(head)<<' '<<milli(all)
           <<' '<<long(us)<<std::endl;
    }
};
