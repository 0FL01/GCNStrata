// Inside Swarm. Only S3 talks to the client. A forecast may run through
// S0..2 but never advances the sampler, S3, or shifted MTP coverage.
// A mirror is reusable only across adjacent successful Duo calls; every
// other command (including a partial WC, replacement, or restore) revokes it.
int duo_rows=-1;
bool duo(int longest,std::vector<uint64_t> seeds[3],CommandInput* stream) {
    const int keep=std::exchange(duo_rows,-1);
    if(!stream || count!=2 || longest>128 ||
       fold || !s.helix || s.helix->live || !s.draft_head ||
       s.draft_head->mini_ids.empty() || !s.stages[0]->visual.rows.empty()) return false;
    const auto started=Clock::now();
    int base[2],limit[2];
    for(int j=0;j<2;++j) {
        limit[j]=int(seeds[j].size());
        if(limit[j]<16 || lane[j].ids.empty() || lane[j].ids.size()+limit[j]>98304) return false;
        base[j]=int(lane[j].ids.size());
    }
    auto& pipe=*s.helix;
    auto& draft=*s.draft;
    auto& aux=*lane[1].mtp;
    need(draft.owner.device==0 && aux.rows==base[1]-1 && !pipe.mirrored);
    constexpr size_t k=SwarmMtp::kv,z=SwarmMtp::ix;
    // No persistent HBM allocation. In a WS the target and draft both
    // use singleton kernels: no batched expert, shared FFN or GDP scratch.
    // The target compressed DSA and Engram share only the low end of the
    // stage slab. The MTP attention owns its private decode temporaries.
    // Fork::separate is only live in PP. Never overlap it with WF or WC.
    constexpr size_t capacity=98304;
    // Duo owns the contiguous high end across both serial and fork slabs.
    static_assert(Fork::total>=capacity*(k+z));
    constexpr size_t offset=Fork::total-capacity*(k+z);
    static_assert(offset>=tile_rows*(engram::dim+2*width));
    static_assert(offset>=dsa_detail::heads*(dsa_detail::top/dsa_detail::tile)*dsa_detail::stride+500000+256*256);
    auto second=draft.mtp;
    if(!draft.owner.fork->separate) return false;
    second.dsa.index=draft.owner.scratch+offset;
    second.dsa.cache=second.dsa.index+capacity*z;
    auto transfer=[&](int pos,int rows,bool load) {
        if(!rows) return;
        draft.owner.select();
        auto copy=[&](float* gpu,float* cpu,size_t stride) {
            gpu+=pos*stride;cpu+=pos*stride;
            HIP_OK(hipMemcpy(load?gpu:cpu,load?cpu:gpu,rows*stride*sizeof(float),
                             load?hipMemcpyHostToDevice:hipMemcpyDeviceToHost));
        };
        copy(second.dsa.cache,aux.host.get(),k);
        copy(second.dsa.index,aux.host.get()+aux.capacity*k,z);
    };
    const int uploaded=keep==aux.rows?0:aux.rows;
    transfer(0,uploaded,true);

    struct Pass {
        int j,i,id,slot,parent,child;
        engram::Context path;
        bool landed=false;
    };
    struct Draw {
        int exact=-1,guess=-1;
        Pass* chosen=nullptr;
    };
    static_assert(Helix::slots>=16);
    std::vector<Pass> passes(4*longest);
    std::vector<Draw> draws(2*longest);
    auto hidden=[&](int j,int i){return pipe.edge(j+2*(i%8),3);};
    for(int j=0;j<2;++j) {
        std::copy_n(lane[j].hidden.data(),width,hidden(j,0));
        draws[j].exact=sample_cpu(lane[j].logits,1,1,0,seeds[j][0],.005);
    }
    // known includes the exact draw entering the pipeline. sent can lead
    // by one and retreats on a miss. Only the draft worker reads hidden
    // history; S3 never wraps its ring over a still outstanding append.
    int known[2]={1,1},sent[2]={},drafted[2]={},used=0,hits=0;
    bool closed[2]={},checkpoint[2]={};
    auto done=[&]{return closed[0] && closed[1];};
    std::mutex lock;
    std::condition_variable changed;
    std::deque<Pass*> queue[3];
    std::exception_ptr error;
    auto fail=[&] {
        {std::lock_guard<std::mutex> g(lock);if(!error) error=std::current_exception();}
        changed.notify_all();
    };
    auto sketch=[&] {
        try {
            int turn=0;
            for(;;) {
                std::unique_lock<std::mutex> g(lock);
                changed.wait(g,[&]{return error || done() || drafted[0]<known[0] || drafted[1]<known[1];});
                if(error || (drafted[0]==known[0] && drafted[1]==known[1])) return;
                const int j=drafted[turn]<known[turn]?turn:1-turn;
                turn=1-j;
                const int i=drafted[j],id=draws[2*i+j].exact;
                const bool predict=!closed[j] && i+1<limit[j] && known[j]==i+1 &&
                                   (id!=s.args_id || lane[j].args_saved);
                g.unlock();
                draft.prepare(hidden(j,i),&id,1,draft.stream);
                auto& view=j?second:draft.mtp;
                view.step(draft.h,draft.e,base[j]+i-1,predict,draft.stream);
                HIP_OK(hipGetLastError());
                int proposal=-1;
                if(predict) proposal=s.draft_head->project(view.x,draft.stream,lexical::Pick::steady);
                else HIP_OK(hipStreamSynchronize(draft.stream));
                g.lock();
                if(predict) draws[2*(i+1)+j].guess=proposal;
                ++drafted[j];
                g.unlock();changed.notify_all();
            }
        } catch(...) { fail(); }
    };
    auto worker=[&](int d) {
        try {
            auto& stage=*s.stages[d];stage.select();
            int turn=0;
            auto ready=[&]() {
                for(int j:{turn,1-turn}) if(!closed[j] && sent[j]<known[j]) return j;
                for(int j:{turn,1-turn}) if(!closed[j] && sent[j]==known[j] && sent[j]<limit[j] &&
                                              draws[2*sent[j]+j].guess>=0) return j;
                return -1;
            };
            for(;;) {
                Pass* p=nullptr;
                {
                    std::unique_lock<std::mutex> g(lock);
                    changed.wait(g,[&]{return error || done() || (d?!queue[d].empty():ready()>=0);});
                    if(error || done()) return;
                    if(!d) {
                        const int j=ready(),i=sent[j]++,r=2*i+j;
                        turn=1-j;
                        const bool trial=i==known[j];
                        p=&passes[used++];
                        p->j=j;p->i=i;p->id=trial?draws[r].guess:draws[r].exact;
                        p->slot=4*(i%4)+2*j+int(trial);
                        // A repair branches from the same accepted predecessor, not the miss.
                        p->parent=i?draws[r-2].chosen->child:lane[j].phase;
                        p->path=i?draws[r-2].chosen->path:lane[j].suffix;
                        draws[r].chosen=p;
                    } else {
                        p=queue[d].front();queue[d].pop_front();
                        if(closed[p->j] || draws[2*p->i+p->j].chosen!=p) continue;
                    }
                }
                const int i=p->i,j=p->j;
                auto& l=lane[j];
                stage.select();l.bind(d);
                if(!d) switch_memo(l.space);
                // The bank holding the predecessor is never a destination
                // for this position, even on STOP. A repair reuses exactly
                // the rejected GDP destination and uncommitted DSA tail.
                for(auto& b:l.view[d]) if(b.b->gdp) {
                    auto& a=*b.b->gdp;
                    const int home=(a.committed+j)%Helix::banks(d);
                    const int spare=(a.committed+j+2)%Helix::banks(d);
                    need(a.bank_history[home]==b.a && a.bank_matrix[home]==b.z &&
                         a.bank_history[spare] && a.bank_matrix[spare]);
                    if(i%2) a.ring_open(spare,home);
                    else a.ring_open(home,spare);
                }
                auto* events=pipe.landed[p->slot];
                if(d && pipe.gate[d]) HIP_OK(hipStreamWaitEvent(stage.stream,events[d-1],0));
                const int child=stage.step(&p->id,base[j]+i,1,d?pipe.edge(p->slot,d-1):nullptr,
                                           pipe.edge(p->slot,d),true,p->parent,nullptr,d?nullptr:&p->path,events[d]);
                if(!d) p->child=child;
                stage.settle();
                auto forward=[&] {
                    {
                        std::lock_guard<std::mutex> g(lock);
                        if(d==2) p->landed=true;
                        else queue[d+1].push_back(p);
                    }
                    changed.notify_all();
                };
                if(pipe.gate[d+1]) forward();
                HIP_OK(hipEventSynchronize(events[d]));
                if(!pipe.gate[d+1]) forward();
            }
        } catch(...) { fail(); }
    };
    // A correction in one stream must not strand an already validated peer.
    // The dynamic wire echoes the exact consumed seed + lane-local ordinal.
    // Prefer the less advanced lane when both are ready. Each client owns
    // its next seed throughout, including after a repair and a STOP.
    int bypass=0;
    auto emit=[&] {
        auto& stage=*s.stages[3];
        int count[2]={};
        for(;;) {
            Pass* p=nullptr;
            int j=0;
            {
                std::unique_lock<std::mutex> g(lock);
                auto ready=[&](int lane) {
                    const int q=count[lane];
                    if(closed[lane] || q+1>=drafted[lane]+8) return false;
                    auto* a=draws[2*q+lane].chosen;
                    return a && a->landed;
                };
                if(done()) return;
                j=closed[0] || (!closed[1] && count[1]<count[0]);
                changed.wait(g,[&]{return error || ready(j) || ready(1-j);});
                if(error) return;
                if(!ready(j)) { j=1-j; ++bypass; }
                const auto& row=draws[2*count[j]+j];
                p=row.chosen;
                need(p->id==row.exact && known[j]==count[j]+1);
            }
            const int i=count[j]++;
            hits+=p->slot%2;
            auto& l=lane[j];
            stage.select();l.bind(3);
            if(pipe.gate[3]) HIP_OK(hipStreamWaitEvent(stage.stream,pipe.landed[p->slot][2],0));
            auto* out=hidden(j,i+1);
            stage.step(&p->id,base[j]+i,1,pipe.edge(p->slot,2),out,true,p->parent);
            checkpoint[j]=p->id==s.args_id && !l.args_saved;
            std::cout<<(checkpoint[j]?"A ":"T ")<<j<<' '<<p->id;
            std::cout<<' '<<i<<' '<<seeds[j][i];
            std::cout<<std::endl;
            auto* host=reinterpret_cast<top_detail::Best*>(s.cdf_host);
            s.split->project_host(out,host);
            std::string reply;
            need(stream->ack(reply));
            const bool last=reply=="-";
            uint64_t seed=0;
            if(!last) {
                std::istringstream ack(reply);
                need(!checkpoint[j] && i+1<limit[j] && number(ack,seed) && end(ack));
            }
            int id=-1;
            if(!last && s.split->ranked)
                id=topk_detail::sample(s.split->shards(),host,l.logits,1,1,0,seed,.005,true);
            if(id<0) {
                s.split->gather(l.logits.data());
                if(!last) id=sample_cpu(l.logits,1,1,0,seed,.005);
            }
            {
                std::lock_guard<std::mutex> g(lock);
                if(last) closed[j]=true;
                else {
                    auto& next=draws[2*(i+1)+j];
                    next.exact=id;seeds[j][i+1]=seed;++known[j];
                    if(next.chosen && next.chosen->id!=id) {
                        next.chosen=nullptr;
                        --sent[j];
                    }
                }
            }
            changed.notify_all();
        }
    };
    std::vector<std::thread> threads;threads.reserve(4);
    const bool old=s.draft_head->helix_pick;
    s.draft_head->helix_pick=true;
    try {
        threads.emplace_back(sketch);
        for(int d=0;d<3;++d) threads.emplace_back(worker,d);
        emit();
    } catch(...) { fail(); }
    for(auto& t:threads) t.join();
    s.draft_head->helix_pick=old;
    if(error) {
        for(auto& stage:s.stages) {stage->select();HIP_OK(hipDeviceSynchronize());stage->settle();}
        std::rethrow_exception(error);
    }
    need(done() && drafted[0]==known[0] && drafted[1]==known[1]);
    // All workers fenced. Normalize an odd-length lane back to its fixed
    // bindings before snapshotting, even if a discarded trial touched home.
    for(int d=0;d<3;++d) {
        auto& stage=*s.stages[d];stage.select();
        for(int j=0;j<2;++j) if(known[j]%2) for(auto& b:lane[j].view[d]) if(b.b->gdp) {
            auto& a=*b.b->gdp;
            const int spare=(a.committed+j+2)%Helix::banks(d);
            auto& spans=b.b->l.states;
            HIP_OK(hipMemcpyAsync(b.a,a.bank_history[spare],spans[0].count*4,hipMemcpyDeviceToDevice,stage.stream));
            HIP_OK(hipMemcpyAsync(b.z,a.bank_matrix[spare],spans[1].count*4,hipMemcpyDeviceToDevice,stage.stream));
        }
        HIP_OK(hipStreamSynchronize(stage.stream));
    }
    transfer(aux.rows,known[1],false);aux.rows+=known[1];
    duo_rows=aux.rows;
    for(int j=0;j<2;++j) {
        auto& l=lane[j];
        for(int i=0;i<known[j];++i) l.ids.push_back(draws[2*i+j].exact);
        const auto* tip=draws[2*(known[j]-1)+j].chosen;
        l.suffix=tip->path;l.phase=tip->child;
        std::copy_n(hidden(j,known[j]),width,l.hidden.data());
        if(checkpoint[j]) {
            l.args_saved=true;
            install(j);
            if(j) s.snapshots.swap(l.snapshots);
            s.save();
            if(j) s.snapshots.swap(l.snapshots);
        }
    }
    install(0);
    const auto elapsed=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-started).count();
    if(std::getenv("NEMO_STAGE_STATS")) std::cerr<<"swarm duo us="<<elapsed<<" rows="<<known[0]<<','<<known[1]<<" passes="<<used<<" uploaded="<<uploaded<<" bypass="<<bypass<<" hits="<<hits<<'\n';
    std::cout<<"OK"<<std::endl;
    return true;
}
