#pragma once
// Research only. No proposal, target or checkpoint reads this history. A
// discontinuity starts a new segment rather than replaying training labels.
struct ParentProbe {
    static constexpr int K=DraftHead::seats;
    static_assert(K==cold_draw::Interval::seats);
    struct History { int n=0; double error=0; };
    std::vector<History> past;
    // Optional private numeric sample on authored calibration prompts only.
    // Pair each ballot with its own MTP projection and TRUE parent edges,
    // not the edges of the earlier step at which C was originally offered.
    struct Fiber {
        float x[width],y[width],s0[wide],s1[wide],s2[wide];
        QBlock rows[K][width/32];
    };
    static_assert(sizeof(Fiber)==11*width*4+K*(width/32)*34);
    std::FILE* sink=nullptr;
    ~ParentProbe() { if (sink) std::fclose(sink); }
    struct Frame {
        std::shared_ptr<Fiber> fiber;
        char kind=0;
        int at=-1, id[K]={};
        double gap[K]={};
        History seen[K];
        bool full=false;
        int count=0;
        double mass=0;
        double lens[K][10]={};
        bool parent=false;
    } primary,child,current;
    cold_draw::Interval label;
    bool active=false,enabled=false;
    const QBlock* output=nullptr;
    void open() {
        const char* mode=state_test ? std::getenv("NEMO_D19_LOOK") : nullptr;
        enabled=mode && !std::strcmp(mode,"1");
        if (enabled) past.resize(vocab);
        if (auto* file=std::getenv("NEMO_D19_FIBER")) {
            if (!enabled || !std::getenv("STRATA_WATCH_PROOF") || !(sink=std::fopen(file,"wbx")))
                throw std::runtime_error("need a fresh private calibration sink");
        }
    }
    void clear() {
        if (!enabled) return;
        active=false;
        primary=child=current={};
        std::fill(past.begin(),past.end(),History{});
        cold_draw::measure=nullptr;
    }
    void start(int at,int proposal,bool filtered) {
        active=filtered && enabled;
        if (!active) return;
        current={};
        if (proposal<0 || !primary.kind) return;
        if (primary.at!=at || primary.id[0]!=proposal) throw std::runtime_error("lost ballot");
        current=primary;
        label.reset(-1);
        std::copy_n(current.id,K,label.id);
        cold_draw::measure=&label;
    }
    // Every omitted score has K predecessors in its tile. Within each
    // shard the local order is canonical, including joined restart Q2+Q3.
    // Crowding can invalidate the denominator but never the first K ranks.
    Frame score(char kind,int at,int winner,const DraftHead& head) const {
        Frame f;
        f.at=at; f.kind=kind; f.full=head.look_full;
        auto* v=head.votes;
        const int n=head.vote_count;
        for (int i=0;i<n;i+=K) if (v[i].id<0) throw std::runtime_error("special ballot tile");
        float peak=v[0].score;
        for (int i=K;i<n;i+=K) peak=std::max(peak,v[i].score);
        const double floor=std::log(.005);
        bool crowded=false;
        for (int i=0;i<n;i+=K) {
            crowded|=double(v[i+K-1].score)-peak>=floor;
            for (int j=i;j<i+K && double(v[j].score)-peak>=floor;++j) {
                ++f.count;
                f.mass+=std::exp(double(v[j].score)-peak);
            }
        }
        if (crowded) { f.mass=-1; f.count=-1; }
        auto token=[&](int i) { return head.vote_map ? head.vote_map[i] : i; };
        std::partial_sort(v,v+K,v+n,[&](auto a,auto b) {
            return a.score!=b.score ? a.score>b.score : token(a.id)<token(b.id);
        });
        for (int i=0;i<K;++i) {
            f.id[i]=token(v[i].id);
            f.gap[i]=double(peak)-v[i].score;
            f.seen[i]=past[f.id[i]]; // frozen before this decode's reply is learned
        }
        if (f.id[0]!=winner || (head.pair && f.id[1]!=head.runner)) throw std::runtime_error("ballot drift");
        if (sink) {
            f.fiber=std::make_shared<Fiber>();
            std::copy_n(head.pinned,width,f.fiber->x);
        }
        return f;
    }
    // Retrospective only: all rows are already fenced, including the final
    // head input (an intentionally unavailable positive control). Measure
    // each candidate relative to the draft winner. Never export token IDs.
    void parent(int pos,const float* s0,const float* s1,const float* s2,const float* late,const float* y) {
        auto& f=primary;
        if (!enabled || !f.kind) return;
        if (f.at!=pos+1 || !late || !output) throw std::runtime_error("lens alignment");
        double norm[9]={};
        constexpr int blocks=width/32;
        for (int j=0;j<blocks;++j) {
            QBlock a[K]; float d[K];
            for(int i=0;i<K;++i) {
                a[i]=output[f.id[i]*blocks+j]; d[i]=__half2float(a[i].d);
            }
            for (int k=0;k<32;++k) {
                const int z=j*32+k;
                const float v[]={s1[z],s1[z+width],s1[z+2*width],s2[z],s2[z+width],s2[z+2*width],
                                 late[z],late[z+width],late[z+2*width],y[z]};
                for(int l=0;l<9;++l) norm[l]+=v[l]*v[l];
                for(int i=1;i<K;++i) {
                    const float w=d[i]*a[i].q[k]-d[0]*a[0].q[k];
                    for(int l=0;l<10;++l) f.lens[i][l]+=w*v[l];
                }
            }
        }
        for(int i=1;i<K;++i) for(int l=0;l<9;++l) f.lens[i][l]/=std::sqrt(norm[l]/width+1.e-6);
        if (sink) {
            auto& out=*f.fiber;
            std::copy_n(s0,wide,out.s0);
            std::copy_n(s1,wide,out.s1);
            std::copy_n(s2,wide,out.s2);
            std::copy_n(y,width,out.y);
            for(int i=0;i<K;++i)
                std::copy_n(output+size_t(f.id[i])*blocks,blocks,out.rows[i]);
        }
        f.parent=true;
    }
    void close(int id,uint64_t seed) {
        cold_draw::measure=nullptr;
        if (!active || !current.kind) return;
        const auto& f=current;
        const double u=sampling_detail::uniform(seed);
        int actual=0;
        for (int i=0;i<K;++i) {
            if (id==f.id[i]) actual=i+1;
            if (label.lo[i]<0) continue;
            if (label.inside(i,u)!=(id==f.id[i])) throw std::runtime_error("ballot CDF drift");
            if (f.mass>0) {
                auto& h=past[f.id[i]];
                ++h.n;
                h.error+=label.hi[i]-label.lo[i]-(i<f.count ? std::exp(-f.gap[i])/f.mass : 0.);
            }
        }
        // No IDs or text. Position, producer, full, survivor count, mass,
        // actual draft rank (0 outside), u; then eight groups: draft gap,
        // prior exposures and signed residual, target rank and CDF interval.
        std::fprintf(stderr,"LOOK %d %c %d %d %.17g %d %.17g",f.at,f.kind,int(f.full),f.count,f.mass,actual,u);
        for (int i=0;i<K;++i) std::fprintf(stderr," %.9g %d %.9g %d %.17g %.17g",f.gap[i],f.seen[i].n,
            f.seen[i].error,label.rank[i],label.lo[i],label.hi[i]);
        std::fputc('\n',stderr);
        if (!f.parent) throw std::runtime_error("missing parent");
        if (sink && (std::fwrite(f.fiber.get(),sizeof(Fiber),1,sink)!=1 || std::fflush(sink)))
            throw std::runtime_error("calibration write failed");
        std::fprintf(stderr,"PRISM %d",f.at);
        for (int i=1;i<K;++i) for (double v:f.lens[i]) std::fprintf(stderr," %.8g",v);
        std::fputc('\n',stderr);
    }
};
