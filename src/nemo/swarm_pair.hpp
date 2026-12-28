// Included inside Swarm. WG only. False means no work started: use normal WG.
bool generate_pair(int n,std::vector<uint64_t> seeds[3]) {
    const auto started=Clock::now();
    auto us=[&] {return long(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-started).count());};
    if(count!=2 || n<64 || n>4096 || fold || !s.helix || s.helix->live || !s.draft_head ||
       s.draft_head->mini_ids.empty() || !s.stages[0]->visual.rows.empty()) return false;
    int base[2];
    for(int j=0;j<2;++j) {
        if(seeds[j].size()!=size_t(n) || lane[j].ids.empty() || lane[j].ids.size()+n>98304) return false;
        base[j]=int(lane[j].ids.size());
    }
    auto& pipe=*s.helix;
    auto& draft=*s.draft;
    auto& aux=*lane[1].mtp;
    need(draft.owner.device==0 && aux.rows==base[1]-1 && !pipe.mirrored);
    constexpr size_t k=SwarmMtp::kv,z=SwarmMtp::ix;
    const size_t cap=(base[1]+n+255)&~size_t(255);
    draft.owner.select();
    size_t free,total;
    HIP_OK(hipMemGetInfo(&free,&total));
    if(free<cap*(k+z)*sizeof(float)+(32u<<20)) return false;
    Buffer backing;
    backing.owner=0;
    auto status=hipMalloc(&backing.p,cap*(k+z)*sizeof(float));
    if(status==hipErrorOutOfMemory) { (void)hipGetLastError();return false; }
    HIP_OK(status);
    // Private FP16 planes, not target (compressed) strides. Only the two
    // pointers change; the sole draft worker owns all MTP decode scratch.
    auto second=draft.mtp;
    second.dsa.cache=backing.p;second.dsa.index=backing.p+cap*k;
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
    transfer(0,aux.rows,true);

    // known counts exact draws (including the token entering the pipeline).
    // sent may lead it by one. A rejected pass is still in the FIFO, ahead
    // of its repair; it owns a different edge/event and an independent path.
    struct Pass {
        int j,i,id,slot;
        engram::Context path;
        long start[4]{},stop[4]{},finish=0;
    };
    static_assert(Helix::slots>=16);
    std::vector<Pass> passes(4*n);
    std::vector<Pass*> chosen(2*n);
    std::vector<int> exact(2*n,-1),guess(2*n,-1);
    int known[2]={1,1},sent[2]={},drafted[2]={},finished=0,used=0;
    auto hidden=[&](int j,int i){return pipe.edge(j+2*(i%8),3);};
    for(int j=0;j<2;++j) {
        std::copy_n(lane[j].hidden.data(),width,hidden(j,0));
        exact[j]=sample_cpu(lane[j].logits,1,1,0,seeds[j][0],.005);
    }
    std::mutex lock;
    std::condition_variable changed;
    std::deque<Pass*> queue[4];
    std::exception_ptr error;
    auto fail=[&] {
        {std::lock_guard<std::mutex> g(lock);if(!error) error=std::current_exception();}
        changed.notify_all();
    };
    auto sketch=[&] {
        try {
            int turn=0;
            for(int t=0;t<2*n;++t) {
                std::unique_lock<std::mutex> g(lock);
                changed.wait(g,[&]{return error || drafted[0]<known[0] || drafted[1]<known[1];});
                if(error) return;
                const int j=drafted[turn]<known[turn]?turn:1-turn;
                turn=1-j;
                const int i=drafted[j],id=exact[2*i+j];
                const bool predict=i+1<n && known[j]==i+1;
                g.unlock();
                draft.prepare(hidden(j,i),&id,1,draft.stream);
                auto& view=j?second:draft.mtp;
                view.step(draft.h,draft.e,base[j]+i-1,predict,draft.stream);
                HIP_OK(hipGetLastError());
                int proposal=-1;
                if(predict) proposal=s.draft_head->project(view.x,draft.stream,lexical::Pick::steady);
                else HIP_OK(hipStreamSynchronize(draft.stream));
                g.lock();
                if(predict) guess[2*(i+1)+j]=proposal;
                ++drafted[j];
                g.unlock();changed.notify_all();
            }
        } catch(...) { fail(); }
    };
    auto worker=[&](int d) {
        try {
            auto& stage=*s.stages[d];stage.select();
            int turn=0;
            for(;;) {
                Pass* p=nullptr;
                {
                    std::unique_lock<std::mutex> g(lock);
                    auto ready=[&]() {
                        // Prefer repairs and starts to either prediction.
                        for(int j:{turn,1-turn}) if(sent[j]<known[j]) return j;
                        for(int j:{turn,1-turn}) if(sent[j]==known[j] && sent[j]<n && guess[2*sent[j]+j]>=0) return j;
                        return -1;
                    };
                    changed.wait(g,[&]{return error || finished==2*n || (d?!queue[d].empty():ready()>=0);});
                    if(error || finished==2*n) return;
                    if(!d) {
                        const int j=ready(),i=sent[j]++,r=2*i+j;
                        turn=1-j;
                        const bool trial=i==known[j];
                        p=&passes[used++];
                        p->j=j;p->i=i;p->id=trial?guess[r]:exact[r];
                        p->slot=4*(i%4)+2*j+int(trial);
                        p->path=i?chosen[r-2]->path:lane[j].suffix;
                        chosen[r]=p;
                    } else {
                        p=queue[d].front();queue[d].pop_front();
                        if(d==3) {
                            // The predecessor crossed this same FIFO, so its
                            // exact next draw is now available. No S3 undo.
                            need(p->i<known[p->j]);
                            if(p->id!=exact[2*p->i+p->j]) continue;
                            changed.wait(g,[&]{return error || p->i+1<drafted[p->j]+8;});
                            if(error) return;
                        }
                    }
                }
                const int i=p->i,j=p->j;
                auto& l=lane[j];
                stage.select();l.bind(d);
                // S0..S2 ping-pong each lane independently. Odd lengths
                // begin with one in-place exact row so both finish in their
                // original banks. A repair overwrites only the rejected row.
                if(d<3 && (i || !(n%2))) for(auto& b:l.view[d]) if(b.b->gdp) {
                    auto& a=*b.b->gdp;
                    const int home=(a.committed+j)%Helix::banks(d);
                    const int spare=(a.committed+j+2)%Helix::banks(d);
                    need(a.bank_history[home]==b.a && a.bank_matrix[home]==b.z && a.bank_history[spare] && a.bank_matrix[spare]);
                    if((n-i)%2) a.ring_open(spare,home);
                    else a.ring_open(home,spare);
                }
                auto* events=pipe.landed[p->slot];
                p->start[d]=us();
                if(d && pipe.gate[d]) HIP_OK(hipStreamWaitEvent(stage.stream,events[d-1],0));
                float* out=d==3?hidden(j,i+1):pipe.edge(p->slot,d);
                stage.step(&p->id,base[j]+i,1,d?pipe.edge(p->slot,d-1):nullptr,out,true,0,nullptr,
                           d?nullptr:&p->path,events[d]);
                stage.settle();
                auto forward=[&] {
                    {std::lock_guard<std::mutex> g(lock);queue[d+1].push_back(p);}
                    changed.notify_all();
                };
                if(d<3 && pipe.gate[d+1]) forward();
                HIP_OK(hipEventSynchronize(events[d]));
                p->stop[d]=us();
                if(d<3) {
                    if(!pipe.gate[d+1]) forward();
                    continue;
                }
                auto* host=reinterpret_cast<top_detail::Best*>(s.cdf_host);
                s.split->project_host(out,host);
                int id=-1;
                if(i+1<n && s.split->ranked)
                    id=topk_detail::sample(s.split->shards(),host,l.logits,1,1,0,seeds[j][i+1],.005,true);
                if(id<0) {
                    s.split->gather(l.logits.data());
                    if(i+1<n) id=sample_cpu(l.logits,1,1,0,seeds[j][i+1],.005);
                }
                p->finish=us();
                {
                    std::lock_guard<std::mutex> g(lock);
                    if(i+1<n) {
                        const int r=2*(i+1)+j;
                        exact[r]=id;++known[j];
                        if(chosen[r] && chosen[r]->id!=id) --sent[j];
                    }
                    ++finished;
                }
                changed.notify_all();
            }
        } catch(...) { fail(); }
    };
    std::vector<std::thread> threads;threads.reserve(4);
    const bool old=s.draft_head->helix_pick;
    s.draft_head->helix_pick=true;
    try {
        threads.emplace_back(sketch);
        for(int d=0;d<3;++d) threads.emplace_back(worker,d);
        worker(3);
    } catch(...) { fail(); }
    for(auto& t:threads) t.join();
    s.draft_head->helix_pick=old;
    if(error) {
        for(auto& stage:s.stages) {stage->select();HIP_OK(hipDeviceSynchronize());stage->settle();}
        std::rethrow_exception(error);
    }
    transfer(aux.rows,n,false);aux.rows+=n;
    HIP_OK(hipFree(backing.p));backing.p=nullptr;
    for(int j=0;j<2;++j) {
        auto& l=lane[j];
        for(int i=0;i<n;++i) l.ids.push_back(exact[2*i+j]);
        l.suffix=chosen[2*(n-1)+j]->path;
        std::copy_n(hidden(j,n),width,l.hidden.data());
    }
    install(0);
    std::cerr<<"swarm pair wasted="<<used-2*n<<" total="<<used<<" accepted="
             <<std::count_if(chosen.begin(),chosen.end(),[](auto* p){return p->slot%2;})<<"\n";
    std::cout<<"W "<<us();
    for(auto* p:chosen) {
        std::cout<<' '<<p->id<<' '<<p->finish;
        for(int d=0;d<4;++d) std::cout<<' '<<p->start[d]<<' '<<p->stop[d];
    }
    std::cout<<std::endl;
    return true;
}
