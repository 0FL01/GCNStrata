#pragma once
// Research only. No proposal, target or checkpoint reads this history. A
// discontinuity starts a new segment rather than replaying training labels.
struct ParentProbe {
    static constexpr int K=DraftHead::seats;
    static_assert(K==cold_draw::Interval::seats);
    struct History { int n=0; double error=0; };
    std::vector<History> past;
    struct Frame {
        char kind=0;
        int at=-1, id[K]={};
        double gap[K]={};
        History seen[K];
        bool full=false;
        int count=0;
        double mass=0;
    } primary,child,current;
    cold_draw::Interval label;
    bool active=false,enabled=false;
    void open() {
        const char* mode=state_test ? std::getenv("NEMO_D19_LOOK") : nullptr;
        enabled=mode && !std::strcmp(mode,"1");
        if (enabled) past.resize(vocab);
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
        return f;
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
    }
};
