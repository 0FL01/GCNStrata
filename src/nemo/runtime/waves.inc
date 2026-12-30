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
        l.ids=inputs[j];l.phase=0;l.suffix={};l.ready=l.args_saved=false;l.reuse=0;
    }
    wave_span(0);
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
    capture_prefix(l);l.logits=s.scores;
    std::copy_n(s.previous,width,l.hidden.data());
    l.mtp->rows=std::max(0,l.reuse-1);
    swap_meta(j,ram);install(0);
    std::cout<<"BASE "<<l.reuse<<std::endl;
}

// One FIFO clock across hash, read, S0..S3 and shifted MTP. All six
// edges survive WS, even if a replacement WN/WC uses the entire Session
// scratch. No borrowed Engram slot or previous[] tip crosses a handback.
struct WaveTile { int j,pos,n; bool last; };
static constexpr int quantum=2, ring=quantum+1;
struct Pair {
    std::vector<WaveTile> fifo;
    std::vector<float,PinnedAlloc<float>> edges;
    std::vector<unsigned char,PinnedAlloc<unsigned char>> rows;
    uint32_t index[ring][panel*24];
    int clock=0, progress[3]={};
    int phase[4][3]={};
    bool active[3]={false,true,true};
};
std::unique_ptr<Pair> pair;

void wave_pair() {
    need(count==3 && s.micro==panel);
    if(!pair) {
        for(int j:{1,2}) {
            auto& l=lane[j];
            need(!fill[j].tick && !l.reuse && !l.ready && l.ids.empty() &&
                 !l.pending.empty() && l.pending.size()<=16384 && !l.mtp->rows);
        }
        pair=std::make_unique<Pair>();
        pair->edges.resize(ring*panel*(3*wide+width));
        pair->rows.resize(ring*panel*engram::Lookup::stride);
    }
    wave_span(1);
    std::cout<<"PAIR "<<pair->progress[1]<<' '<<pair->progress[2]<<std::endl;
    if(!pair->active[1] && !pair->active[2]) pair.reset();
}

void wave_span(int first) {
    auto* graft=s.stages[0]->graft.get();
    need(graft && !s.lead && !s.helix->live && !s.redirect);
    const auto start=Clock::now();
    std::vector<WaveTile> local;
    auto& work=first?pair->fifo:local;
    // Both FIFO modes start cold. Each stage resumes its own per-lane cursor.
    int cold[4][3]={};
    auto& phase=first?pair->phase:cold;
    auto input=[&](int j)->const Tokens& {return first?lane[j].pending:lane[j].ids;};
    // One FIFO across all histories, not a drain per prompt. Each stage
    // changes views only after its own previous step's stream fence.
    if(work.empty()) for(int pos=0;;pos+=s.micro) {
        size_t before=work.size();
        for(int j=first;j<count;++j) {
            int left=int(input(j).size())-pos;
            if(left>0) work.push_back({j,pos,std::min(left,s.micro),left<=s.micro});
        }
        if(work.size()==before) break;
    }
    const int tiles=int(work.size()), slots=first?ring:s.batch/s.micro;
    // At clock t, worker w has consumed [0,t-w). The spare ring slot keeps a
    // producer from overwriting the edge carried from the previous call.
    int done[7]={}, stop[7];
    for(int w=0;w<7;++w) {
        done[w]=first?std::clamp(pair->clock-w,0,tiles):0;
        stop[w]=first?std::clamp(pair->clock+quantum-w,0,tiles):tiles;
    }
    // Hash -> read -> S0 -> S1 -> S2 -> S3 -> shifted MTP. done[w] is
    // the exclusive fenced cursor; every producer also waits for the old
    // slot's consumer. The four pinned stripes have independent lifetimes.
    uint32_t index[2][tile_rows*24];
    const unsigned char* rows[2]{};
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
            for(int k=done[w];k<stop[w];++k) {
                {
                    std::unique_lock<std::mutex> g(lock);
                    changed.wait(g,[&] {
                        if(error) return true;
                        if(w && done[w-1]<=k) return false;
                        if(w<6) return done[w+1]>k-(!first && w<2?2:slots);
                        // Hold back a stripe of cheap draft work for the S0
                        // drain, leaving room for S3 to produce while we copy.
                        return first || done[2]==tiles || done[5]-k>=slots-2;
                    });
                    if(error) return;
                }
                const auto begun=Clock::now();
                const auto [j,pos,n,last]=work[k];
                if(first && !pair->active[j]) {
                    {std::lock_guard<std::mutex> g(lock);done[w]=k+1;}
                    changed.notify_all();
                    continue;
                }
                auto& l=lane[j];
                const int* ids=input(j).data()+pos;
                const int offset=k%slots*s.micro;
                auto edge=[&](int i){return first?pair->edges.data()+(i*ring*panel+offset)*wide:
                                                 s.pinned+(i*s.batch+offset)*wide;};
                float* hidden=(first?pair->edges.data()+3*ring*panel*wide:s.previous)+offset*width;
                auto* hashes=first?pair->index[k%ring]:index[k%2];
                auto* batch=first?pair->rows.data()+offset*engram::Lookup::stride:nullptr;
                if(w==0) graft->hash(l.suffix,ids,n,hashes);
                else if(w==1) {
                    if(first) graft->table.gather(hashes,n,batch);
                    else rows[k%2]=graft->read(hashes,n,k%2);
                } else if(w==6) {
                    // Pair h[t] immediately with this lane's known ID[t+1],
                    // even across tiles. Only the very last hidden is unpaired.
                    if(n>int(last)) {
                        if(j) l.mtp->append(hidden,ids+1,pos,n-last);
                        else s.draft->append(hidden,ids+1,pos,n-last);
                    }
                    if(first) pair->progress[j]=pos+n;
                } else {
                    l.bind(d);
                    if(!d && n==1) switch_memo(l.space);
                    const unsigned char* lookup=d?nullptr:(first?batch:rows[k%2]);
                    if(first && !d && n==1) {
                        // Single-row graft kernels read coherent host memory directly.
                        std::copy_n(batch,engram::Lookup::stride,graft->host);
                        lookup=graft->host;
                    }
                    auto& cursor=phase[d][j];
                    cursor=s.stages[d]->step(ids,pos,n,d?edge(d-1):nullptr,d==3?hidden:edge(d),
                                             last,cursor,lookup);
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
    if(first) pair->clock+=quantum;
    for(int j=count-1;j>=first;--j) {
        auto& l=lane[j];
        if(first) {
            if(!pair->active[j] || pair->progress[j]!=int(l.pending.size())) continue;
            pair->active[j]=false;
            l.ids.swap(l.pending);
        }
        if(j) need(l.mtp->rows==int(l.ids.size())-1);
        l.phase=phase[3][j];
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
