#pragma once
// Included inside nemo. No token history or sampler state: fit residuals
// between competitors, not frequencies of sampled IDs. The target and MTP
// have unrelated logit offsets. Only within-row differences are comparable.
struct Fin {
    using Best=top_detail::Best;
    struct Ticket {
        std::array<Best,4> raw{}; // two winners per shard, global IDs
        int parent=-1, pick=-1, second=-1;
        float gap=0;
    };
    struct Mean {
        uint64_t key=0;
        float sum=0, weight=0;
        void add(uint64_t k,float delta,float w) {
            if (key!=k) *this={k,0,0};
            // Forget stale evidence as new examples of this feature arrive.
            if (weight>8) { sum*=.875f; weight*=.875f; }
            sum+=delta*w;
            weight+=w;
        }
        float estimate(uint64_t k,float prior) const {
            return key==k ? sum/(weight+prior) : 0;
        }
    };
    // Direct-mapped with full tags: collisions evict but never alias.
    struct Table {
        std::vector<Mean> bins=std::vector<Mean>(16384);
        float feature(int a,int b,float prior,bool train=false,float y=0,float w=0) {
            const uint64_t key=uint64_t(a)*vocab+b;
            auto& m=bins[(key*0x9e3779b97f4a7c15ULL)>>50];
            if (train) m.add(key,y,w);
            return m.estimate(key,prior);
        }
    } token,transition,duel;
    long learned=0, compared=0, changed=0, won=0, lost=0, side_changed=0, side_won=0, side_lost=0;
    double expected=0, ceiling=0;
    void forget() {
        for (auto* table:{&token,&transition,&duel})
            std::fill(table->bins.begin(),table->bins.end(),Mean{});
    }
    static bool enabled() {
        const char* p=std::getenv("NEMO_D19_FIN");
        return p && p[0]=='1' && !p[1];
    }
    // Positive means b was underrated vs a. A recurrent disagreement with
    // this particular rival matters more than a generic token bias.
    float bias(int parent,int a,int b,bool train=false,float y=0,float w=0) {
        const int lo=std::min(a,b),hi=std::max(a,b);
        const float sign=a==lo ? 1.f : -1.f;
        const float pair=sign*duel.feature(lo,hi,2,train,sign*y,w);
        auto contrast=[&](Table& table,int key,float prior) {
            const float up=table.feature(key,b,prior,train,y,w);
            const float down=table.feature(key,a,prior,train,-y,w);
            return up-down;
        };
        return .55f*pair+.33f*contrast(transition,parent,2)+.32f*contrast(token,0,6);
    }
    Ticket rank(int parent,const Best* best,int size,const int* ids) {
        Ticket t;
        t.parent=parent;
        for (int i=0;i<4;++i) {
            if (best[i].id<0 || best[i].id>=size) throw std::runtime_error("invalid Fin pick");
            t.raw[i]={best[i].score,ids[(i/2)*size+best[i].id]};
        }
        auto order=[](Best a,Best b) { return a.score!=b.score ? a.score>b.score : a.id<b.id; };
        std::sort(t.raw.begin(),t.raw.end(),order);
        auto rated=t.raw;
        for (int i=1;i<4;++i) {
            auto& row=rated[i];
            if (row.id>=1000 && rated[0].id>=1000 && row.score>=rated[0].score-5)
                row.score+=std::clamp(bias(parent,rated[0].id,row.id),-1.6f,1.6f);
        }
        std::sort(rated.begin(),rated.end(),order);
        t.pick=rated[0].id;
        t.second=rated[1].id;
        t.gap=rated[0].score-rated[1].score;
        return t;
    }
    // Only certified, cold-clear receipts. Both candidates below the floor
    // say nothing. A single missing logit gives a one-sided bound, never a
    // license to invent a gap beyond the censoring threshold.
    void learn(const Ticket& t,const Best* target,int n,int exact) {
        if (t.parent<0 || n<1) return;
        ++learned;
        auto score=[&](int id) {
            for (int i=0;i<n;++i) if (target[i].id==id) return target[i].score-target[0].score;
            return -6.f;
        };
        const int first=t.raw[0].id;
        const float a=score(first);
        // Post-hoc diagnostic only: even a perfect ranker limited to these
        // four candidates (without a future uniform) has this much headroom.
        float peak=a;
        for (int i=1;i<4 && peak<0;++i) peak=std::max(peak,score(t.raw[i].id));
        if (peak>a || first!=t.pick) {
            double mass=0;
            for (int i=0;i<n;++i) mass+=std::exp(double(target[i].score)-target[0].score);
            auto p=[](float x){ return x==-6 ? 0. : std::exp(double(x)); };
            ceiling+=(p(peak)-p(a))/mass;
            if (first!=t.pick) {
                ++changed;
                won+=exact==t.pick;
                lost+=exact==first;
                expected+=(p(score(t.pick))-p(a))/mass;
            }
        }
        if (first==t.pick && t.second!=t.raw[1].id) {
            ++side_changed;
            side_won+=exact==t.second;
            side_lost+=exact==t.raw[1].id;
        }
        for (int i=1;i<4;++i) {
            const auto other=t.raw[i];
            const float gap=t.raw[0].score-other.score;
            if (gap>5) break;
            const float b=score(other.id);
            if (a==-6 && b==-6) continue;
            constexpr float floor=-5.29831737f;
            const float y=gap+std::max(floor,b)-std::max(floor,a);
            if ((b==-6 && y>=0) || (a==-6 && y<=0)) continue;
            bias(t.parent,first,other.id,true,std::clamp(y,-3.f,3.f),i==1 ? 1.f : .5f);
            ++compared;
        }
    }
    void report() const {
        std::cerr<<"helix fin rows="<<learned<<" pairs="<<compared<<" swaps="<<changed
                 <<" won="<<won<<" lost="<<lost<<" expected_net="<<expected
                 <<" oracle_net="<<ceiling<<" shadow_runner_swaps="<<side_changed<<" runner_won="<<side_won<<" runner_lost="<<side_lost<<std::endl;
    }
};
