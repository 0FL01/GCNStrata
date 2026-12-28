// Inside Swarm. Synchronous, cold, text-only diagnostic on fresh W banks.
// The caller supplies lane spaces (primary == ram.space) and sets ram.completed
// on return. Discard W's bootstrap prompt; never import a donor or a PP lead.
void waves(const Tokens inputs[3]) {
    auto* graft=s.stages[0]->graft.get();
    need(graft && !s.lead && !s.helix->live && !s.redirect);
    struct Tile { int j,pos,n; bool last; };
    std::vector<Tile> work;
    int longest=0;
    for(int j=0;j<count;++j) {
        auto& l=lane[j];
        need(l.pending.empty() && (!j || (l.ids.empty() && !l.mtp->rows)));
        need(!inputs[j].empty() && inputs[j].size()<=size_t(s.ctx));
        for(int id:inputs[j]) need(id>=0 && id<vocab);
        longest=std::max(longest,int(inputs[j].size()));
    }
    const auto start=Clock::now();
    for(int j=1;j<count;++j) ensure(j,inputs[j].size());
    install(0);
    s.rewind(0);
    s.anchors.clear();s.early_anchor=0;
    s.draft->reset_policy();
    for(int j=0;j<count;++j) {
        auto& l=lane[j];
        l.ids=inputs[j];l.suffix={};l.ready=l.args_saved=false;l.reuse=0;
    }
    // One FIFO across all histories, not a drain per prompt. Each stage
    // changes views only after its own previous step's stream fence.
    for(int pos=0;pos<longest;pos+=s.micro) for(int j=0;j<count;++j) {
        int left=int(lane[j].ids.size())-pos;
        if(left>0) work.push_back({j,pos,std::min(left,s.micro),left<=s.micro});
    }
    const int tiles=int(work.size()), slots=s.batch/s.micro;
    // Hash -> read -> S0 -> S1 -> S2 -> S3 -> shifted MTP. done[w] is
    // the exclusive fenced cursor; every producer also waits for the old
    // slot's consumer. The four pinned stripes have independent lifetimes.
    uint32_t index[2][tile_rows*24];
    const unsigned char* rows[2]{};
    int done[7]={};
    double busy[7]={};
    std::mutex lock;
    std::condition_variable changed;
    std::exception_ptr error;
    auto fail=[&] {
        {std::lock_guard<std::mutex> g(lock);if(!error) error=std::current_exception();}
        changed.notify_all();
    };
    auto worker=[&](int w) {
        try {
            const int d=w-2;
            if(d>=0 && d<4) s.stages[d]->select();
            for(int k=0;k<tiles;++k) {
                {
                    std::unique_lock<std::mutex> g(lock);
                    changed.wait(g,[&] {
                        if(error) return true;
                        if(w && done[w-1]<=k) return false;
                        if(w<6) return done[w+1]>k-(w<2?2:slots);
                        // Hold back a stripe of cheap draft work for the S0
                        // drain, leaving room for S3 to produce while we copy.
                        return done[2]==tiles || done[5]-k>=slots-2;
                    });
                    if(error) return;
                }
                const auto begun=Clock::now();
                const auto [j,pos,n,last]=work[k];
                auto& l=lane[j];
                const int* ids=l.ids.data()+pos;
                const int offset=k%slots*s.micro;
                auto edge=[&](int i){return s.pinned+(i*s.batch+offset)*wide;};
                float* hidden=s.previous+offset*width;
                if(w==0) graft->hash(l.suffix,ids,n,index[k%2]);
                else if(w==1) rows[k%2]=graft->read(index[k%2],n,k%2);
                else if(w==6) {
                    // Pair h[t] immediately with this lane's known ID[t+1],
                    // even across tiles. Only the very last hidden is unpaired.
                    if(n>int(last)) {
                        if(j) l.mtp->append(hidden,ids+1,pos,n-last);
                        else s.draft->append(hidden,ids+1,pos,n-last);
                    }
                } else {
                    l.bind(d);
                    if(!d && n==1) switch_memo(l.space);
                    s.stages[d]->step(ids,pos,n,d?edge(d-1):nullptr,d==3?hidden:edge(d),
                                      last,0,d?nullptr:rows[k%2]);
                    if(d==3 && last) {
                        auto* tip=hidden+(n-1)*width;
                        std::copy_n(tip,width,l.hidden.data());
                        s.split->project_host(tip);
                        s.split->gather(l.logits.data());
                        for(float f:l.logits) need(std::isfinite(f));
                        s.stages[d]->select();
                    }
                }
                busy[w]+=std::chrono::duration<double>(Clock::now()-begun).count();
                {std::lock_guard<std::mutex> g(lock);done[w]=k+1;}
                changed.notify_all();
            }
        } catch(...) { fail(); }
    };
    std::array<std::thread,6> threads;
    try {
        for(int w=0;w<6;++w) threads[w]=std::thread(worker,w);
        worker(6);
    } catch(...) { fail(); }
    for(auto& t:threads) if(t.joinable()) t.join();
    if(error) {
        for(auto& stage:s.stages) {stage->select();HIP_OK(hipDeviceSynchronize());}
        std::rethrow_exception(error);
    }
    for(int j=count-1;j>=0;--j) {
        auto& l=lane[j];
        l.prompt=int(l.ids.size());l.ready=true;
        if(j) need(l.mtp->rows==l.prompt-1);
        install(j);
        if(j) s.snapshots.swap(l.snapshots);
        s.save();
        if(j) s.snapshots.swap(l.snapshots);
    }
    if(std::getenv("NEMO_STAGE_STATS")) {
        std::cerr<<"waves tiles="<<tiles<<" seconds="<<std::chrono::duration<double>(Clock::now()-start).count()<<" busy";
        for(double b:busy) std::cerr<<' '<<b;
        std::cerr<<'\n';
    }
}
