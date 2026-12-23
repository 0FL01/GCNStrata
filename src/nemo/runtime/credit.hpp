#pragma once
// Included inside nemo after score.hpp. NEMO_STATE_TEST only, command E: the surprise of
// the recorded IDs of a prompt, summed per thought and for the action after it, from the
// prefill that reads them. The same tape at two settings of NEMO_LOOP_GATE gives each
// thought's log-likelihood ratio, all that fitting the weights needs besides the graded
// outcome of the run (tools/nemo_bench/gate_fit.py). Nothing is sampled and no state
// changes. Every scored row takes one full projection.
struct Credit {
    struct Thought { int from; long rows=0, acts=0; double think=0, act=0; }; // nats
    Session& s;
    Score head;
    bool armed=false;
    std::vector<Thought> done;
    int age=0;                         // loop::acting of the ID before: >0 in THINK, <0 in the action
    size_t folded=0;
    double us=0;
    explicit Credit(Session& session): s(session), head(session) {}
    const ThinkTokens& ids() const { return s.stages[1]->global.model.think; }
    bool available() const { return head.available() && ids().open>=0 && ids().close>=0 && ids().tools>=0; }
    void begin() { done.clear(); age=0; folded=0; us=0; }
    int after(int id) const { return loop::acting(age,id,ids().open,ids().close,ids().tools); }
    // From commit like Score::read: previous[j] is the hidden that tokens[j] was drawn from.
    void read(const int* tokens,int count) {
        const auto start=std::chrono::steady_clock::now();
        const size_t base=s.tokens.size();
        for(;folded<base;++folded) age=after(s.tokens[folded]); // reused, not scored
        for(int j=0;j<count;++j) {
            const int id=tokens[j];
            if(age && base+j) {
                if(done.empty()) done.push_back({int(base)+j}); // the reused prefix ended inside
                auto& x=done.back();
                const double loss=head.loss(s.previous+size_t(j)*width,id);
                if(age>0) { ++x.rows; x.think+=loss; }
                else { ++x.acts; x.act+=loss; }
            }
            age=after(id);
            if(id==ids().open) done.push_back({int(base)+j});
        }
        folded=base+count;
        us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    }
    void print(std::ostream& out) const {
        auto milli=[](double x) { return long(x*1e3+.5); };
        out<<"CREDIT "<<done.size()<<' '<<long(us);
        for(const auto& x:done)
            out<<" | "<<x.from<<' '<<x.rows<<' '<<x.acts<<' '<<milli(x.think)<<' '<<milli(x.act);
        out<<std::endl;
    }
};
