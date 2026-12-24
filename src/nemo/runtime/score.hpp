#pragma once
// Included inside nemo. Diagnostic command G, never a serving path. Requires
// NEMO_STATE_TEST=1 and NEMO_GDP_TEST=1. How probable is a recorded action when
// only the GDP matrices at the end of its thought are changed? Teacher-forced,
// nothing is sampled; every arm ends by restoring the prompt checkpoint.
struct GdpProbe {
    static constexpr int limit=1536, opening=16;
    static constexpr size_t cells=size_t(gdp_detail::nv)*gdp_detail::dk;
    struct Slot { Tokens ids; std::vector<float> matrices; };
    Session& s;
    const bool enabled=[] {
        const char* p=std::getenv("NEMO_GDP_TEST");
        return state_test && p && std::string_view(p)=="1";
    }();
    std::array<Slot,2> slots;
    explicit GdpProbe(Session& session): s(session) {}
    void clear() { for(auto& slot:slots) slot={}; }

    // False rejects the command before any state has changed. A failure
    // later throws, which ends the process.
    bool run(std::istringstream& in,bool complete) {
        if(!enabled || !complete || s.profile!=Profile::T2 || !mi50_plan() || !s.pipe3 ||
           s.tentative>=0 || s.tentative2>=0 || s.sibling>=0 || !s.stages[0]->visual.rows.empty() ||
           s.snapshots.empty() || s.snapshots.back().pos!=int(s.tokens.size())) return false;
        for(auto& stage:s.stages) if(!stage->clean()) return false;
        std::string op;
        in>>op;
        return op=="save" ? save(in) : op=="score" && score(in);
    }

private:
    // Visit every live matrix with its copy in the tip checkpoint, which
    // stores [convolution history, matrix] per GDP block in logical order.
    template<class F> void matrices(F f) {
        const auto& state=s.snapshots.back().state;
        size_t k=0;
        for(auto& stage:s.stages) {
            stage->select();
            for(auto& b:stage->blocks) if(b->gdp) {
                const auto& h=b->l.states;
                if(h.size()!=2 || h[1].ptr!=b->gdp->matrix || h[1].count!=cells ||
                   k+h[0].count+cells>state.size()) throw std::runtime_error("unexpected GDP layout");
                f(h[1].ptr,state.data()+k+h[0].count);
                k+=h[0].count+cells;
            }
            HIP_OK(hipDeviceSynchronize());
        }
        if(k!=state.size()) throw std::runtime_error("unexpected GDP checkpoint");
    }

    bool save(std::istringstream& in) {
        int i;
        if(!number(in,i) || !end(in) || i<0 || i>1 || s.think_phase()) return false;
        Slot next;
        next.ids=s.tokens;
        next.matrices.reserve(cells*architecture::graph.histories);
        matrices([&](float*,const float* host) {
            next.matrices.insert(next.matrices.end(),host,host+cells);
        });
        slots[i]=std::move(next);
        std::cout<<"SAVED "<<i<<' '<<s.tokens.size()<<std::endl;
        return true;
    }

    double loss(const float* x,int id,long& top) {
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

    bool score(std::istringstream& in) {
        std::string mode;
        int skip,id;
        Tokens ids;
        if(!(in>>mode) || !number(in,skip)) return false;
        while(!end(in)) {
            if(!number(in,id) || id<0 || id>=vocab || ids.size()>=size_t(limit)) return false;
            ids.push_back(id);
        }
        const int source=mode=="saved" ? 0 : mode=="wrong" ? 1 : -1;
        if(source<0 && mode!="base" && mode!="zero") return false;
        const int n=int(ids.size()), base=int(s.tokens.size()), age=s.think_phase();
        if(skip<1 || skip>=n || n>s.batch || n>s.ctx-base || age<1 ||
           ids[0]!=s.stages[1]->global.model.think.close) return false;
        if(source>=0) {
            // Slot 0 must be the state just before this thought opened (age
            // counts the opening ID). Slot 1 must not be from this history.
            const auto& from=slots[source].ids;
            if(from.empty()) return false;
            const bool prefix=from.size()<=s.tokens.size() && std::equal(from.begin(),from.end(),s.tokens.begin());
            const auto& own=slots[0].ids;
            if(own.empty() || int(own.size())!=base-age || !std::equal(own.begin(),own.end(),s.tokens.begin()) ||
               (source && prefix)) return false;
        }

        auto& split=*s.split;
        const bool anticipate=std::exchange(split.anticipate,false);
        const int foreign=s.draft_head->foreign;
        const auto start=std::chrono::steady_clock::now();
        if(mode!="base") {
            std::vector<float> sum(cells);
            size_t at=0;
            matrices([&](float* live,const float* host) {
                if(source>=0) {
                    const float* add=slots[source].matrices.data()+at;
                    // Normalize the unrelated donor per head to the true donor's
                    // Frobenius norm. Neither donor supplies convolution history.
                    constexpr size_t stride=gdp_detail::dk*gdp_detail::dv;
                    for(size_t h=0;h<cells;h+=stride) {
                        float scale=1.f;
                        if(source) {
                            double a=0,b=0;
                            for(size_t i=h;i<h+stride;++i) {
                                double ref=slots[0].matrices[at+i];
                                a+=ref*ref;
                                b+=double(add[i])*add[i];
                            }
                            if(!(b>0 && std::isfinite(a+b))) throw std::runtime_error("invalid GDP norm");
                            scale=float(std::sqrt(a/b));
                        }
                        for(size_t i=h;i<h+stride;++i) sum[i]=host[i]+scale*add[i];
                    }
                }
                HIP_OK(hipMemcpy(live,sum.data(),cells*sizeof(float),hipMemcpyHostToDevice));
                at+=cells;
            });
        }
        s.forward(ids.data(),n);
        // previous[j] predicts ids[j]. commit reuses row 0 only, which skip
        // excludes, so the other rows are still intact in pinned memory.
        long top=0;
        double head=0, all=0;
        for(int j=skip;j<n;++j) {
            const double x=loss(s.previous+size_t(j)*width,ids[j],top);
            if(j-skip<opening) head+=x;
            all+=x;
        }
        // GDP, scores and hidden come back from the checkpoint. KV, index and
        // MTP rows past the cursor are dead and overwritten by the next append.
        s.rewind(base);
        split.anticipate=anticipate;
        split.ranked=split.current=false;
        split.margin=-1;
        s.draft_head->foreign=foreign;
        if(base>=Session::long_gate) (void)s.ac_copy(-1,-1);
        if(int(s.tokens.size())!=base || s.think_phase()!=age || s.snapshots.back().pos!=base)
            throw std::runtime_error("GDP probe restore failed");
        const auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count();
        std::cout<<"GDP "<<n-skip<<' '<<std::llround(all*1e3)<<' '<<top<<' '<<std::llround(head*1e3)<<' '<<us<<std::endl;
        return true;
    }
};
