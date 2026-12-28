// Inside Swarm. WG research only: spend a predicted S0 hole on one
// successor. S1 is the certificate boundary. Never guess a hidden row.
bool generate_surge(int n,const std::vector<uint64_t> seeds[3]) {
    const char* opt=std::getenv("NEMO_D21_SURGE");
    if(!opt || opt[0]<'1' || opt[0]>'3' || opt[1] || count!=3 || n<16 || !fold || !s.helix ||
       s.helix->live || s.helix->mirrored || !s.draft_head || s.draft_head->mini_ids.empty() ||
       !s.stages[0]->visual.rows.empty()) return false;
    const bool skirt=opt[0]>='2';
    if(skirt && fold->borrowed) return false;
    const auto started=Clock::now();
    auto us=[&] {return long(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-started).count());};
    int base[3];
    size_t cap=0;
    for(int j=0;j<3;++j) {
        if(seeds[j].size()!=size_t(n) || lane[j].ids.empty() || lane[j].ids.size()+n>98304) return false;
        base[j]=int(lane[j].ids.size());
        cap=std::max(cap,size_t(base[j]+n+255)&~size_t(255));
        if(j) need(lane[j].mtp->rows==base[j]-1);
    }
    auto& pipe=*s.helix;
    auto& draft=*s.draft;
    auto& head=*s.draft_head;
    need(draft.owner.device==0);
    constexpr size_t k=SwarmMtp::kv,z=SwarmMtp::ix;
    Buffer backing,mini[2];
    auto& mirror=pipe.strand;
    const int peer=skirt?3:0;
    HIP_OK(hipSetDevice(peer));
    size_t free,total;
    HIP_OK(hipMemGetInfo(&free,&total));
    if(free<2*cap*(k+z)*sizeof(float)+(32u<<20)) return false;
    backing.owner=peer;
    auto status=hipMalloc(&backing.p,2*cap*(k+z)*sizeof(float));
    if(status==hipErrorOutOfMemory) { (void)hipGetLastError(); return false; }
    HIP_OK(status);
    MTP view[3]={draft.mtp,skirt?mirror.mtp:draft.mtp,skirt?mirror.mtp:draft.mtp};
    auto transfer=[&](int j,int pos,int rows,bool load) {
        if(!rows) return;
        HIP_OK(hipSetDevice(peer));
        auto& aux=*lane[j].mtp;
        auto copy=[&](float* gpu,float* cpu,size_t stride) {
            gpu+=pos*stride;cpu+=pos*stride;
            HIP_OK(hipMemcpy(load?gpu:cpu,load?cpu:gpu,rows*stride*sizeof(float),
                             load?hipMemcpyHostToDevice:hipMemcpyDeviceToHost));
        };
        copy(view[j].dsa.cache,aux.host.get(),k);
        copy(view[j].dsa.index,aux.host.get()+aux.capacity*k,z);
    };
    for(int j:{1,2}) {
        auto& a=view[j].dsa;
        a.cache=backing.p+(j-1)*cap*(k+z);a.index=a.cache+cap*k;
        transfer(j,0,base[j]-1,true);
    }
    // Fold captured part[0/3].scores as target reduction scratch. Leave
    // those raw pointers in Fold and give compact projection private scores.
    for(int h:{0,1}) {s.stages[3*h]->select();mini[h].alloc(3*h,DraftHead::small);}

    struct Pass {
        int j,i,id,slot; bool spec=false;
        engram::Context path;
        long start[4]{},stop[4]{},finish=0;
    };
    static_assert(Helix::slots>=12);
    std::vector<Pass> passes(6*n);
    std::vector<Pass*> chosen(3*n);
    std::vector<int> exact(3*n,-1),guess(3*n,-1);
    std::vector<float> margin(3*n);
    int known[3]={1,1,1},sent[3]={},drafted[3]={},request[3]={};
    int finished=0,used=0,offers=0,trials=0,skips=0;
    auto hidden=[&](int j,int i){return pipe.edge(j+3*(i%4),3);};
    for(int j=0;j<3;++j) {
        std::copy_n(lane[j].hidden.data(),width,hidden(j,0));
        exact[j]=sample_cpu(lane[j].logits,1,1,0,seeds[j][0],.005);
    }
    std::mutex lock;
    std::condition_variable changed;
    std::deque<Pass*> queue[5];
    std::exception_ptr error;
    auto fail=[&] {
        {std::lock_guard<std::mutex> g(lock);if(!error) error=std::current_exception();}
        changed.notify_all();
    };
    // Delay the shifted append until either S0 asks for a prediction or
    // target has already drawn the successor. Each row runs exactly once,
    // including the terminal row, in lane order and on a single stream.
    auto sketch=[&] {
        try {
            for(int t=0;t<3*n;++t) {
                std::unique_lock<std::mutex> g(lock);
                auto ready=[&] {
                    for(int j=0;j<3;++j) if(drafted[j]<request[j]) return j;
                    for(int j=0;j<3;++j) if(drafted[j]+1<known[j] || (known[j]==n && drafted[j]<n)) return j;
                    return -1;
                };
                changed.wait(g,[&]{return error || ready()>=0;});
                if(error) return;
                const int j=ready(),i=drafted[j],r=3*i+j;
                const bool predict=i+1<n && known[j]==i+1;
                g.unlock();
                // Score the secondary offers on the idle GPU3 MTP over
                // isolated backing. Its original cache holds target rows.
                auto& graph=view[j];
                const bool far=skirt && j;
                auto stream=far?mirror.stream:draft.stream;
                if(far) {
                    HIP_OK(hipSetDevice(3));
                    HIP_OK(hipMemcpyAsync(mirror.h,hidden(j,i),width*sizeof(float),hipMemcpyHostToDevice,stream));
                    mirror.embed(exact[r],0);
                    graph.step(mirror.h,mirror.e,base[j]+i-1,predict,stream);
                } else {
                    draft.prepare(hidden(j,i),&exact[r],1,stream);
                    graph.step(draft.h,draft.e,base[j]+i-1,predict,stream);
                }
                HIP_OK(hipGetLastError());
                int id=-1;
                if(predict) {
                    if(far) {
                        HIP_OK(hipMemcpyAsync(head.pinned,graph.x,width*4,hipMemcpyDeviceToHost,stream));
                        HIP_OK(hipStreamSynchronize(stream));
                        HIP_OK(hipSetDevice(0));
                        auto& part=head.part[0];
                        move_rows(part.input,head.pinned,width,hipMemcpyHostToDevice,part.stream);
                        id=head.project(part.input,part.stream,lexical::Pick::compact);
                    } else id=head.project(graph.x,stream,lexical::Pick::compact);
                    if(!skirt) id=head.forecast(id,sampling_detail::uniform(seeds[j][i+1]),true);
                    ++offers;
                } else HIP_OK(hipStreamSynchronize(stream));
                g.lock();
                if(predict) {guess[r+3]=id;margin[r+3]=head.gap;}
                ++drafted[j];
                g.unlock();changed.notify_all();
            }
        } catch(...) { fail(); }
    };
    // Update the verdict clock at each actual fence. A prediction moves
    // sent one past known; its deadline remains that of its predecessor.
    double tail[4]={6450,4550,2650,630},cost=2000,due[3]={};
    double gpu_us[4]={};
    auto worker=[&](int d) {
        try {
            auto& stage=*s.stages[d];stage.select();
            Meter meter(true);
            for(;;) {
                Pass* p=nullptr;
                {
                    std::unique_lock<std::mutex> g(lock);
                    if(!d) {
                        // Real starts and repairs always win. Otherwise use
                        // the earliest outstanding draw, never the slack of
                        // a later lane to justify delaying an earlier repair.
                        auto earliest=[&](bool real) {
                            int best=-1;
                            for(int j=0;j<3;++j) if(sent[j]<n && (sent[j]<known[j])==real &&
                                (best<0 || due[j]<due[best])) best=j;
                            return best;
                        };
                        auto ask=[&](int j) {
                            if(request[j]<known[j]) {request[j]=known[j];changed.notify_all();}
                        };
                        int j=-1;
                        while(!error && finished<3*n) {
                            j=earliest(true);
                            if(j>=0) break;
                            j=earliest(false);
                            if(j>=0 && sent[j]==known[j]) {
                                const double slack=(due[j]-us())/cost;
                                const int r=3*sent[j]+j;
                                if(slack>(skirt?.27:.56)) {
                                    ask(j);
                                    if(guess[r]>=0 && (skirt ? margin[r] >= (opt[0]=='2'?1.5f:0.f) : (slack>=.90 || margin[r]>=(slack>.72?1.5f:3.f)))) break;
                                } else ++skips;
                            }
                            changed.wait(g);
                        }
                        if(error || finished==3*n) return;
                        const int i=sent[j]++,r=3*i+j;
                        const bool trial=i==known[j];
                        p=&passes[used++];
                        p->j=j;p->i=i;p->spec=trial;p->id=trial?guess[r]:exact[r];
                        // Reusing a rejected event is safe: S1 checks ID
                        // before touching the event or the landing row.
                        p->slot=3*(i%4)+j;
                        p->start[0]=us();
                        p->path=i?chosen[r-3]->path:lane[j].suffix;
                        chosen[r]=p;
                        if(trial) ++trials;
                        else due[j]=us()+cost+tail[0];
                        // One S0 service interval of lead for the draft.
                        if(earliest(true)<0) {
                            int next=-1;
                            for(int a=0;a<3;++a) if(sent[a]==known[a] && sent[a]<n &&
                                due[a]>us()+1.56*cost && (next<0 || due[a]<due[next])) next=a;
                            if(next>=0) ask(next);
                        }
                    } else {
                        changed.wait(g,[&]{return error || finished==3*n || !queue[d].empty();});
                        if(error || finished==3*n) return;
                        p=queue[d].front();queue[d].pop_front();
                        const int j=p->j,i=p->i;
                        if(d==1) {
                            changed.wait(g,[&]{return error || known[j]>i;});
                            if(error) return;
                            if(p->id!=exact[3*i+j]) continue;
                        }
                        if(d==3) {
                            changed.wait(g,[&]{return error || i+1<drafted[j]+4;});
                            if(error) return;
                        }
                    }
                }
                const int i=p->i,j=p->j;
                auto& l=lane[j];
                stage.select();l.bind(d);
                if(!d) {
                    switch_memo(l.space);
                    // A miss writes the same GDP destination and DSA tail
                    // twice from the same prefix. Odd n starts in place.
                    if(i || !(n%2)) for(auto& b:l.view[0]) if(b.b->gdp) {
                        auto& a=*b.b->gdp;
                        const int home=(a.committed+j)%Helix::banks(0);
                        const int spare=(home+3)%Helix::banks(0);
                        need(a.bank_history[home]==b.a && a.bank_matrix[home]==b.z && a.bank_history[spare] && a.bank_matrix[spare]);
                        if((n-i)%2) a.ring_open(spare,home);
                        else a.ring_open(home,spare);
                    }
                }
                auto* events=pipe.landed[p->slot];
                if(d) p->start[d]=us();
                if(d && pipe.gate[d]) HIP_OK(hipStreamWaitEvent(stage.stream,events[d-1],0));
                meter.start(stage.stream);
                // Keep a wrong prediction from monopolizing S0 until the
                // last block. Never recycle the event before it has landed.
                const std::function<bool(int)> keep=[&](int b){
                    if(b<3)return true;
                    if(b==5 || b==9) HIP_OK(hipStreamSynchronize(stage.stream));
                    std::lock_guard<std::mutex> g(lock);
                    return known[j]<=i || p->id==exact[3*i+j];
                };
                int ok=stage.step(&p->id,base[j]+i,1,d?pipe.edge(p->slot,d-1):nullptr,
                           d==3?hidden(j,i+1):pipe.edge(p->slot,d),true,0,nullptr,d?nullptr:&p->path,events[d],
                           !d && skirt && p->spec ? &keep:nullptr);
                if(ok<0) {
                    stage.settle();
                    HIP_OK(hipEventRecord(meter.b,stage.stream));meter.stop(gpu_us[d]);
                    continue;
                }
                if(!d) stage.settle();
                HIP_OK(hipEventRecord(meter.b,stage.stream));
                const bool gated=d<3 && pipe.gate[d+1];
                if(gated) {
                    {std::lock_guard<std::mutex> g(lock);queue[d+1].push_back(p);}
                    changed.notify_all();
                }
                meter.stop(gpu_us[d]);
                {
                    std::lock_guard<std::mutex> g(lock);
                    p->stop[d]=us();
                    if(!d) cost+=.0625*(p->stop[0]-p->start[0]-cost);
                    if(i+1==known[j]) due[j]=p->stop[d]+tail[d];
                    if(!gated) queue[d+1].push_back(p);
                }
                changed.notify_all();
            }
        } catch(...) { fail(); }
    };
    // The D20 folded projection owns separate streams and a coherent
    // landing row. S3 can launch the next history before this draw ends.
    auto draw=[&] {
        try {
            for(int t=0;t<3*n;++t) {
                std::unique_lock<std::mutex> g(lock);
                changed.wait(g,[&]{return error || !queue[4].empty();});
                if(error) return;
                auto* p=queue[4].front();queue[4].pop_front();
                const int i=p->i,j=p->j;
                g.unlock();
                auto& l=lane[j];
                auto* host=reinterpret_cast<top_detail::Best*>(s.cdf_host);
                s.split->project_host(hidden(j,i+1),host);
                int id=-1;
                if(i+1<n && s.split->ranked)
                    id=topk_detail::sample(s.split->shards(),host,l.logits,1,1,0,seeds[j][i+1],.005,true);
                if(id<0) {
                    s.split->gather(l.logits.data());
                    if(i+1<n) id=sample_cpu(l.logits,1,1,0,seeds[j][i+1],.005);
                }
                g.lock();
                p->finish=us();
                for(int d=0;d<4;++d) if(p->stop[d]) tail[d]+=.0625*(p->finish-p->stop[d]-tail[d]);
                if(i+1<n) {
                    const int r=3*(i+1)+j;
                    exact[r]=id;++known[j];
                    if(chosen[r] && chosen[r]->id!=id) --sent[j];
                    due[j]=chosen[r] && chosen[r]->id==id ? chosen[r]->start[0]+cost+tail[0] : p->finish;
                }
                ++finished;
                g.unlock();changed.notify_all();
            }
        } catch(...) { fail(); }
    };
    std::vector<std::thread> threads;threads.reserve(5);
    const bool old_pick=head.helix_pick,old_pair=head.pair;
    head.helix_pick=head.pair=true;
    for(int h:{0,1}) std::swap(head.part[3*h].scores,mini[h].p);
    auto* const saved=s.split->folded;
    if(skirt)s.split->folded=nullptr;
    try {
        threads.emplace_back(sketch);
        for(int d=0;d<4;++d) threads.emplace_back(worker,d);
        draw();
    } catch(...) { fail(); }
    for(auto& t:threads) t.join();
    for(int h:{0,1}) std::swap(head.part[3*h].scores,mini[h].p);
    s.split->folded=saved;
    head.helix_pick=old_pick;head.pair=old_pair;
    if(error) {
        // A failed launch can leave a DMA into the private buffers.
        for(auto& stage:s.stages) {
            if(hipSetDevice(stage->device)!=hipSuccess || hipDeviceSynchronize()!=hipSuccess) std::terminate();
            stage->settle();
        }
        std::rethrow_exception(error);
    }
    for(int j=0;j<3;++j) {
        auto& l=lane[j];
        if(j) {transfer(j,base[j]-1,n,false);l.mtp->rows+=n;}
        for(int i=0;i<n;++i) l.ids.push_back(exact[3*i+j]);
        l.suffix=chosen[3*(n-1)+j]->path;
        std::copy_n(hidden(j,n),width,l.hidden.data());
    }
    install(0);
    std::cerr<<"surge offers="<<offers<<" trials="<<trials<<" hits="<<trials-(used-3*n)<<" short_wakes="<<skips<<"\n";
    std::cout<<"W "<<us();
    for(double u:gpu_us) std::cout<<' '<<long(u);
    for(auto* p:chosen) {
        std::cout<<' '<<p->id<<' '<<p->finish;
        for(int d=0;d<4;++d) std::cout<<' '<<p->start[d]<<' '<<p->stop[d];
    }
    std::cout<<std::endl;
    return true;
}
