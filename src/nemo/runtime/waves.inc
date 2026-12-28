// Inside Swarm. Synchronous, cold, text-only diagnostic on fresh W banks.
// The caller supplies lane spaces (primary == ram.space) and sets ram.completed
// on return. Discard W's bootstrap prompt; never import a donor or a PP lead.
void waves(const Tokens inputs[3]) {
    for(int j=0;j<count;++j) {
        auto& l=lane[j];
        need(l.pending.empty() && (!j || (l.ids.empty() && !l.mtp->rows)));
        need(!inputs[j].empty() && inputs[j].size()<=size_t(s.ctx));
        for(int id:inputs[j]) need(id>=0 && id<vocab);
    }
    for(int j=1;j<count;++j) ensure(j,inputs[j].size());
    install(0);
    s.rewind(0);
    s.anchors.clear();s.early_anchor=0;
    s.draft->reset_policy();
    for(int j=0;j<count;++j) {
        auto& l=lane[j];
        l.ids=inputs[j];l.suffix={};l.ready=l.args_saved=false;l.reuse=0;
    }
    wave_span(0,{});
}

// WB admits a fresh secondary without starting a diagonal. Even a brand
// new bank may have an authorized RAM donor. Keep its exact installed view
// and resume via ordinary WC if either peer hits (including a full hit).
void wave_begin(int j,RamCache& ram,std::istringstream& in) {
    need(count==3 && (j==1 || j==2) && ram.limit && !ram.backing);
    auto& l=lane[j];
    need(l.space.empty() && l.ids.empty() && l.pending.empty() && !l.mtp->rows);
    need(bool(in>>l.space) && snapshot::digest(l.space));
    while(!end(in)) {
        int id;
        need(number(in,id) && id>=0 && id<vocab && l.pending.size()<16384);
        l.pending.push_back(id);
    }
    need(!l.pending.empty());
    install(j);swap_meta(j,ram);
    s.anchors.clear();s.early_anchor=0;
    l.reuse=ram.begin(l.pending);
    l.ids=s.tokens;l.logits=s.scores;l.suffix=s.committed_suffix();
    std::copy_n(s.previous,width,l.hidden.data());
    l.mtp->rows=std::max(0,l.reuse-1);
    swap_meta(j,ram);install(0);
    std::cout<<"BASE "<<l.reuse<<std::endl;
}

// One C1 chunk of total work per cancellable advance. Boundaries own
// complete target and shifted draft prefixes, also valid for WX or WC.
void wave_pair() {
    need(count==3 && lane[0].ready && lane[0].pending.empty());
    std::array<int,3> base{};
    for(int j:{1,2}) {
        auto& l=lane[j];
        need(!fill[j].tick && !l.reuse && !l.ready && l.ids.size()<l.pending.size() &&
             l.pending.size()<=16384 && l.mtp->rows==std::max(0,int(l.ids.size())-1));
        base[j]=int(l.ids.size());
        int n=std::min(4096,int(l.pending.size())-base[j]);
        l.ids.insert(l.ids.end(),l.pending.begin()+base[j],l.pending.begin()+base[j]+n);
        if(base[j]) {
            // Pair the preceding span's withheld tip with the new first ID.
            std::copy_n(l.hidden.data(),width,s.previous);
            l.mtp->append(s.previous,l.ids.data()+base[j],base[j]-1,1);
        }
    }
    wave_span(1,base);
    std::cout<<"PAIR "<<lane[1].ids.size()<<' '<<lane[2].ids.size()<<std::endl;
}

void wave_span(int first,const std::array<int,3>& base) {
    auto* graft=s.stages[0]->graft.get();
    need(graft && !s.lead && !s.helix->live && !s.redirect);
    const auto start=Clock::now();
    struct Tile { int j,pos,n; bool last; };
    std::vector<Tile> work;
    // One FIFO across all histories, not a drain per prompt. Each stage
    // changes views only after its own previous step's stream fence.
    for(int off=0;;off+=s.micro) {
        size_t before=work.size();
        for(int j=first;j<count;++j) {
            int pos=base[j]+off,left=int(lane[j].ids.size())-pos;
            if(left>0) work.push_back({j,pos,std::min(left,s.micro),left<=s.micro});
        }
        if(work.size()==before) break;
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
    for(int j=count-1;j>=first;--j) {
        auto& l=lane[j];
        if(j) need(l.mtp->rows==int(l.ids.size())-1);
        if(!l.pending.empty() && l.ids.size()<l.pending.size()) continue;
        l.pending.clear();l.prompt=int(l.ids.size());l.ready=true;
        install(j);
        if(j) s.snapshots.swap(l.snapshots);
        s.save();
        if(j) s.snapshots.swap(l.snapshots);
    }
    if(first) install(0);
    if(std::getenv("NEMO_STAGE_STATS")) {
        std::cerr<<"waves tiles="<<tiles<<" seconds="<<std::chrono::duration<double>(Clock::now()-start).count()<<" busy";
        for(double b:busy) std::cerr<<' '<<b;
        std::cerr<<'\n';
    }
}
