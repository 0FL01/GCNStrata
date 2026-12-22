#pragma once
// Included inside nemo. NEMO_STATE_TEST only, command H: the chance of [/THINK] at
// every THINK ID of a prompt (proposal::Tape), from the prefill that reads it.
// With MTP that prefill already leaves the final hidden of every row in pinned
// host memory; only the head is missing. Two rows of it on the host bound the
// chance: p <= 1/(1+exp(score of the recorded ID - score of [/THINK])). Where that
// is below floor the bound itself is counted. Elsewhere, and where a thought ends,
// the split head and the sampler's own mass reduction give p at temperature 1
// without filters. State, scores and draws of the session are not affected.
struct Hazard {
    static constexpr double floor=1e-6; // at most .04 of false hazard in 40K IDs
    Session& s;
    const proposal::Controls c;
    const QBlock* head;
    bool armed=false;                  // from the first H on
    proposal::Tape tape;
    long projections=0;
    double us=0;
    Hazard(Session& session,const proposal::Controls& controls): s(session), c(controls),
        head(static_cast<const QBlock*>(session.stages[3]->global.model.data("output.weight"))) {}
    bool available() const { return s.split && s.draft && c.open>=0 && c.close>=0 && c.tools>=0; }
    void begin() { tape={}; projections=0; us=0; }

    double score(const float* x,int id) const {
        constexpr int blocks=width/32;
        const QBlock* row=head+size_t(id)*blocks;
        // Match plane_detail::stream_four_rows: six octets per lane,
        // FP32 FMA, then the 32,16,8,4,2,1 tree. Not a scalar double dot.
        float lane[64]{};
        for(int k=0;k<width/8;++k) {
            uint16_t scale;
            const auto& b=row[k/4];
            std::memcpy(&scale,&b.d,sizeof(scale));
            float dot=0;
            for(int j=0;j<8;++j) dot=std::fma(float(b.q[8*(k%4)+j]),x[8*k+j],dot);
            lane[k%64]=std::fma(proposal::half(scale),dot,lane[k%64]);
        }
        for(int d=32;d;d/=2) for(int i=0;i<d;++i) lane[i]+=lane[i+d];
        return lane[0];
    }
    double exact(const float* x,int observed) {
        ++projections;
        auto& split=*s.split;
        constexpr int rows=SplitHead::rows;
        const int winner=split.project_host(x);
        const double peak=split.best[winner/rows].score;
        const double mass=cdf_detail::collect(split.shards(),peak,s.cdf_host,1.);
        if(!(mass>=1 && mass<=vocab)) throw std::runtime_error("invalid hazard mass");
        float close;
        HIP_OK(hipSetDevice(c.close/rows));
        HIP_OK(hipMemcpy(&close,split.part[c.close/rows].scores+c.close%rows,sizeof(close),hipMemcpyDeviceToHost));
        float other;
        HIP_OK(hipSetDevice(observed/rows));
        HIP_OK(hipMemcpy(&other,split.part[observed/rows].scores+observed%rows,sizeof(other),hipMemcpyDeviceToHost));
        if(close!=score(x,c.close) || other!=score(x,observed))
            throw std::runtime_error("Q8 hazard projection mismatch");
        return std::exp(double(close)-peak)/mass;
    }
    // From commit, before it moves the last hidden to the front: previous[j] is
    // the hidden that ids[j] was drawn from, across chunks and after a rewind.
    void rows(const int* ids,int count) {
        const auto start=std::chrono::steady_clock::now();
        const int base=int(s.tokens.size());
        for(int j=base ? 0 : 1;j<count;++j) {
            const float* x=s.previous+size_t(j)*width;
            tape.row(base+j,ids[j],c,[&](bool needed) {
                if(!needed) {
                    const double bound=1/(1+std::exp(score(x,ids[j])-score(x,c.close)));
                    if(bound<floor) return proposal::Chance{bound,false};
                }
                return proposal::Chance{exact(x,ids[j]),true};
            });
        }
        us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    }
    // All thoughts in the head, then those with at least least IDs one by one.
    void print(std::ostream& out,int least) const {
        auto ppm=[](double x) { return long(x*1e6+.5); };
        long count=0, ids=0;
        double saved=0, total=0;
        for(const auto& t:tape.done) {
            count+=t.rows>=least;
            ids+=t.rows;
            saved+=t.saved;
            total+=t.hazard+t.last;
        }
        const size_t all=tape.done.size();
        out<<"HAZARD "<<count<<' '<<all<<' '<<ids<<' '<<long(saved+.5)<<' '<<ppm(all ? total/all : 0)
           <<' '<<projections<<' '<<long(us);
        for(const auto& t:tape.done) if(t.rows>=least) {
            out<<" | "<<t.from<<' '<<t.rows<<' '<<long(t.saved+.5)<<' '<<ppm(t.hazard)<<' '<<ppm(t.loose)
               <<' '<<ppm(t.last)<<' '<<t.exact<<' '<<ppm(t.closed);
            for(int cut:t.cuts) out<<' '<<cut;
        }
        out<<std::endl;
    }
};
