#pragma once
inline void Session::forward(const int* ids, int count, bool extend) {
    static const bool stage_stats=std::getenv("NEMO_STAGE_STATS");
    // Bound pipeline drain on short continuations; keep earlier tiles
    // equal so hidden[row] and the KV consumer agree on the last row.
    int step=micro;
    if (count>=32 && count<8*micro) {
        const int cap=std::min(micro, count<=192 ? 32 : count<1024 ? 64 : 128);
        int tiles=(count+cap-1)/cap;
        step=std::min(cap,16*((count+16*tiles-1)/(16*tiles)));
    }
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
    const int resume=std::exchange(ledge,0);
    if (resume) {
        if (count < 3*resume || step!=resume || !std::equal(predicted.begin(),predicted.end(),ids))
            throw std::logic_error("unexpected PP edge");
        for (int d=0;d<3;++d) stages[d]->commit_oldest();
        ++ledge_used;
    }
    auto lag=[](int d){return d<3?3-d:0;};
    int done[4]={3*resume,2*resume,resume,0};
    const bool overlap=pipe3 && count>step;
    auto append=[&](int i, int n) {
        if (!i && !base) { ++i; --n; }
        if (n) draft->append(previous+i*width,ids+i,base+i-1,n);
    };
    std::exception_ptr failure;
    auto worker=[&](int d) {
        try {
            int thinking=parent;
            if (d<4) stages[d]->select();
            auto* graft=d==0?stages[0]->graft.get():nullptr;
            auto suffix=graft?committed_suffix():engram::Context{};
            const int begin=lag(d)*resume;
            const int limit=count+(extend ? lag(d)*step : 0);
            if(graft) for(int i=0;i<begin;++i) graft->push(suffix,ids[i]);
            // Pipeline suffix hashing -> NVMe -> GPU0. Two slots per boundary:
            // read i+1 waits for read i, step i+2 waits for step i's fence.
            // Futures join in reverse order before destroying the suffix.
            uint32_t index[2][tile_rows*24];
            auto hash=[&](int i) {
                graft->hash(suffix,ids+i,std::min(limit-i,step),index[(i/step)%2]);
            };
            std::future<void> hashing;
            auto load=[&](int i) {
                if (i!=begin) hashing.get(); else hash(i);
                if (i+step<limit) hashing=std::async(std::launch::async,hash,i+step);
                int slot=(i/step)%2;
                return graft->read(index[slot],std::min(limit-i,step),slot);
            };
            std::future<const unsigned char*> ahead;
            for (int i=begin;i<limit;i+=step) {
                int n=std::min(limit-i,step);
                if (count>step) {
                    std::unique_lock<std::mutex> g(lock);
                    changed.wait(g,[&]{return failure || ((!d || done[d-1]>i) &&
                        (i<count || done[d+1]>=i-count+n));});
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
                // Batch recurrence is in-place. Copy the committed banks once
                // per extension, then advance only their private copies.
                if (i==count) {
                    if (!stage.clean()) throw std::logic_error(Stage::bad_banks);
                    stage.speculate();
                    for (auto& b:stage.blocks) if (b->gdp) {
                        auto& u=*b->gdp;
                        HIP_OK(hipMemcpyAsync(u.next_history,u.history,b->l.states[0].count*4,hipMemcpyDeviceToDevice,stage.stream));
                        HIP_OK(hipMemcpyAsync(u.next_matrix,u.matrix,b->l.states[1].count*4,hipMemcpyDeviceToDevice,stage.stream));
                        u.speculative=false;
                        u.history=u.next_history;
                        u.matrix=u.next_matrix;
                    }
                }
                const unsigned char* rows=nullptr;
                if (graft) {
                    rows=i!=begin?ahead.get():load(i);
                    if (i+n<limit) ahead=std::async(std::launch::async,load,i+n);
                }
                thinking=stage.step(ids+i,base+i,n,d?edge(d-1):nullptr,d==3?(draft?previous+(i+1)*width:nullptr):edge(d),i+n==count,thinking,rows);
                if (i>=count && i+n==limit) for (auto& b:stage.blocks) if (b->gdp) {
                    auto& u=*b->gdp;
                    u.ring_select(u.committed);
                }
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
    if (count<=step) {
        for (int d=0;d<4 && !failure;++d) worker(d);
    } else {
        std::array<std::thread,4> workers;
        try {
            for (int d=0;d<3;++d) workers[d]=std::thread(worker,d);
            if (overlap) workers[3]=std::thread(worker,4);
            worker(3);
        } catch (...) {
            { std::lock_guard<std::mutex> g(lock); failure=std::current_exception(); }
            changed.notify_all();
        }
        for (auto& thread:workers) if (thread.joinable()) thread.join();
    }
    if (failure) std::rethrow_exception(failure);
    if (draft && !overlap) {
        // hidden[t-1] and embed[t] produce MTP cache row t-1; no BOS pair.
        for (int i=base?0:1;i<count;) {
            int n=std::min(count-i,step);
            draft->append(previous+i*width,ids+i,base+i-1,n);
            i+=n;
        }
    }
    if (extend) {
        ++ledge_issues;
        ledge=step;
        std::copy_n(ids+count,3*step,predicted.begin());
    }
    commit(ids,count,-1,step);
    if (stage_stats && count>=32) {
        std::cerr<<"tile count="<<count<<" step="<<step<<" seconds="<<std::chrono::duration<double>(Clock::now()-start).count()<<" busy";
        for (double s:busy) std::cerr<<" "<<s;
        std::cerr<<"\n";
    }
}
