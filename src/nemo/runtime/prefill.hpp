#pragma once
// ids contains count + following rows. Only the first count may be published.
inline void Session::forward(const int* ids, int count, int following) {
    helix_land();
    static const bool stage_stats=std::getenv("NEMO_STAGE_STATS");
    const int resume=std::exchange(lead,0);
    const int sweeps=repeat::plan().cross() ? repeat::plan().passes : 1;
    int sweep=0;
    const bool can_lead=!repeat::plan().after && sweeps==1 && pipe3 && stages[0]->graft && !trace && profile==Profile::Off &&
                        chunk==8192 && micro==tile_rows;
    // Reuse the producer's tile geometry on C. In particular, a suffix
    // shorter than four tiles can arrive with S0 entirely finished.
    const int step=resume ? resume : tile_step(count);
    int extend=0;
    if (following && can_lead && count>=1024) {
        const int tile=tile_step(following);
        if (following>=4*tile && tile>=32 && tile<=step) extend=tile;
        if (following>=64 && following<8*micro && tile<=step) {
            // Pay for the *draining* width, not the next cold-start width.
            // Spread a ragged suffix over the fewest such tiles (16 rows
            // per Q8 panel). Never consume input beyond the next quota.
            const int tiles=(following+step-1)/step;
            const int panel=16*((following+16*tiles-1)/(16*tiles));
            // Avoid adding an ungrouped orphan on a narrow drain.
            if (following-(tiles-1)*panel>=64) extend=panel;
        }
    }
    auto carried=[](int d,int width,int rows){return d<3 ? std::min(rows,(3-d)*width) : 0;};
    using Clock=std::chrono::steady_clock;
    std::array<double,5> busy{};
    auto start=stage_stats ? Clock::now() : Clock::time_point{};
    int base=int(tokens.size());
    const int parent=think_phase();
    // A stage serializes all its own recurrence. Different stages can
    // execute different positions concurrently without shifting history.
    std::mutex lock;
    std::condition_variable changed;
    // The following prefix is available only in the same pending P/K.
    // Each GPU owns its future GDP banks; scratch edges wrap to the first
    // rows of that GPU's own pinned stripe after downstream consumption.
    if (resume) {
        if (count!=lead_count || step!=resume ||
            !std::equal(predicted.begin(),predicted.begin()+carried(0,resume,count),ids))
            throw std::logic_error("unexpected PP edge");
        for (int d=0;d<3;++d) stages[d]->commit_oldest();
        ++lead_used;
    }
    int done[4]={carried(0,resume,count),carried(1,resume,count),carried(2,resume,count),0};
    const bool overlap=pipe3 && count>step;
    auto append=[&](int i, int n) {
        if (!i && !base) { ++i; --n; }
        if (n && redirect) redirect(previous+i*width,ids+i,base+i-1,n);
        else if (n) draft->append(previous+i*width,ids+i,base+i-1,n);
    };
    std::exception_ptr failure;
    auto worker=[&](int d) {
        try {
            int thinking=parent, age=think_age;
            if (d<4) stages[d]->select();
            auto* graft=d==0 && !sweep?stages[0]->graft.get():nullptr;
            auto suffix=graft?committed_suffix():engram::Context{};
            const int begin=carried(d,resume,count);
            if (d<4 && bread::enabled())
                for(int i=0;i<begin;i++) thinking=bread::next(stages[0]->global.model.think,thinking,ids[i]);
            const int limit=count+carried(d,extend,following);
            // Prefix and extension can be tiled differently. Each load owns
            // one future and alternates hash/read storage by tile ordinal.
            auto size=[&](int i){return i<count ? std::min(count-i,step) : std::min(limit-i,extend);};
            auto slot_of=[&](int i){return (i<count ? i/step : (count+step-1)/step+(i-count)/extend)%2;};
            // The Engram context cursor describes committed IDs, not our
            // private rows. Rebuild only the missing suffix for the next hash.
            if (graft) for (int i=0;i<begin;++i) graft->push(suffix,ids[i]);
            // Pipeline suffix hashing -> NVMe -> GPU0. Two slots per boundary:
            // read i+1 waits for read i, step i+2 waits for step i's fence.
            // Futures join in reverse order before destroying the suffix.
            uint32_t index[2][tile_rows*24];
            auto hash=[&](int i) {
                graft->hash(suffix,ids+i,size(i),index[slot_of(i)]);
            };
            std::future<void> hashing;
            auto load=[&](int i) {
                if (i!=begin) hashing.get(); else hash(i);
                if (i+size(i)<limit) hashing=std::async(std::launch::async,hash,i+size(i));
                int slot=slot_of(i);
                return graft->read(index[slot],size(i),slot);
            };
            std::future<const unsigned char*> ahead;
            for (int i=begin;i<limit;i+=size(i)) {
                int n=size(i);
                if (count>step) {
                    std::unique_lock<std::mutex> g(lock);
                    changed.wait(g,[&] {
                        if (failure) return true;
                        if (d && done[d-1]<i+n) return false;
                        // Only S0..2 extend. Wait before reusing the start
                        // of each stripe, including partial advance tails.
                        return i<count || done[d+1]>=i-count+n;
                    });
                    if (failure) return;
                }
                // The hidden[t-1] handoff is already pinned and complete once
                // stage 3 publishes done. This consumer runs on the draft GPU.
                const auto begun=stage_stats ? Clock::now() : Clock::time_point{};
                if (d==4) {
                    append(i,n);
                    if (stage_stats) busy[d]+=std::chrono::duration<double>(Clock::now()-begun).count();
                    continue;
                }
                auto& stage=*stages[d];
                auto edge=[&](int j){return pinned+(j*batch+(i>=count?i-count:i))*wide;};
                if (i==count) stage.begin_lead();
                const unsigned char* rows=nullptr;
                if (graft) {
                    rows=i!=begin?ahead.get():load(i);
                    if (i+n<limit) ahead=std::async(std::launch::async,load,i+n);
                }
                // S3 on sweep 0 returns its residual over edge 0 after S1 has
                // consumed that stripe. S0 reads it before rewriting the stripe.
                auto* input=d ? edge(d-1) : sweep ? edge(0) : nullptr;
                auto* output=d<3 ? edge(d) : sweep+1<sweeps ? edge(0) : draft ? previous+(i+1)*width : nullptr;
                if(d==1 && repeat::plan().after) {
                    const auto& c=stage.global.model.think;
                    // Split only S1, keeping its consumer fence at tile end.
                    // Do not change the irreversible Bread latch on THINK exit.
                    for(int t=0;t<n;) {
                        int j=t, phase_at=thinking;
                        bool join=false;
                        for(;j<n;++j) {
                            const int u=c.age(age,ids[i+j]);
                            const int v=bread::next(c,phase_at,ids[i+j]);
                            const bool use=v==bread::latched && u>1+repeat::plan().after;
                            if(t!=j && use!=join) break;
                            age=u; phase_at=v; join=use;
                        }
                        thinking=stage.step(ids+i+t,base+i+t,j-t,input+t*wide,output+t*wide,
                                            i+j==count,thinking,nullptr,nullptr,nullptr,nullptr,0,join);
                        if(thinking!=phase_at) throw std::logic_error("D26 phase");
                        t=j;
                    }
                } else thinking=stage.step(ids+i,base+i,n,input,output,i+n==count,thinking,rows,nullptr,nullptr,nullptr,sweep);
                if (i>=count && i+n==limit) stage.end_lead();
                if (stage_stats) busy[d]+=std::chrono::duration<double>(Clock::now()-begun).count();
                if (count>step) {
                    { std::lock_guard<std::mutex> g(lock); done[d]=i+n; }
                    changed.notify_all();
                }
            }
        } catch (...) {
            { std::lock_guard<std::mutex> g(lock); failure=std::current_exception(); }
            changed.notify_all();
        }
    };
    for(;sweep<sweeps;++sweep) {
        if(sweep) std::fill_n(done,4,0);
        if (count<=step) {
            for (int d=0;d<4 && !failure;++d) worker(d);
        } else {
            std::array<std::thread,4> workers;
            try {
                for (int d=0;d<3;++d) workers[d]=std::thread(worker,d);
                if (overlap && sweep+1==sweeps) workers[3]=std::thread(worker,4);
                worker(3);
            } catch (...) {
                { std::lock_guard<std::mutex> g(lock); failure=std::current_exception(); }
                changed.notify_all();
            }
            for (auto& thread:workers) if (thread.joinable()) thread.join();
        }
        if (failure) std::rethrow_exception(failure);
    }
    if (draft && !overlap) {
        // hidden[t-1] and embed[t] produce MTP cache row t-1; no BOS pair.
        for (int i=base?0:1;i<count;) {
            int n=std::min(count-i,step);
            append(i,n);
            i+=n;
        }
    }
    if (extend) {
        ++lead_issues;
        lead=extend;
        lead_count=following;
        std::copy_n(ids+count,carried(0,extend,following),predicted.begin());
    }
    commit(ids,count,-1,step);
    if (stage_stats && count>=32) {
        std::cerr<<"tile count="<<count<<" step="<<step<<" seconds="<<std::chrono::duration<double>(Clock::now()-start).count()<<" busy";
        for (double s:busy) std::cerr<<" "<<s;
        std::cerr<<"\n";
    }
}
