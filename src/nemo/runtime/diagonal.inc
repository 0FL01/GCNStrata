// A lane can pause at a diagonal, not just after draining a complete PP.
// Inter-stage edges survive WS in pinned stripes unused by decode. No
// unfinished span is exposed to RAM, D, J, or even to this lane's draws.
struct Fill {
    int origin=0, limit=0, tick=0;
    int phase[4]={}; // stage-local cursors survive interleaved WS and WC
    engram::Context suffix{};
} fill[3];
static constexpr int panel=256;

// Four independent streams, ONE position sequence: in clock t, Sd owns
// tile t-d and consumes the opposite parity. WS rebinds a different set
// of banks and uses private Helix edges; no GPUpointer survives the tick.
bool diagonal(int j) {
    auto& l=lane[j]; auto& f=fill[j];
    const int pos=int(s.tokens.size());
    need(s.batch>=6*panel && !s.lead && s.micro==tile_rows && panel<=tile_rows);
    if (!f.tick) {
        f.origin=pos;
        std::fill_n(f.phase,4,l.phase);
        f.limit=std::min(int(l.pending.size()),pos+16384-pos%16384);
        f.suffix=s.committed_suffix();
    }
    need(f.origin==pos && f.limit>pos);
    int tiles=(f.limit-pos+panel-1)/panel;
    std::array<std::future<void>,4> jobs;
    auto run=[&](int d) {
        int i=f.tick-d;
        if(i<0 || i>=tiles) return;
        auto& st=*s.stages[d]; st.select();
        int from=pos+panel*i, n=std::min(panel,f.limit-from);
        auto edge=[&](int e){ return s.pinned+(e*s.batch+(j*2+(i&1))*panel)*wide; };
        auto ids=l.pending.data()+from;
        // previous[0..3] are used by WS; do not retain a borrowed hidden.
        float* h=s.previous+5*width;
        auto rows=d?nullptr:st.graft->gather(f.suffix,ids,n,0);
        f.phase[d]=st.step(ids,from,n,d?edge(d-1):nullptr,d==3?h:edge(d),true,f.phase[d],rows);
        if(d==3) {
            // Pair h[t-1] with id[t] including a resumed prefix. Adjacent
            // tiles exchange h via the lane, never through an unrelated WS.
            if(from) std::copy_n(l.hidden.data(),width,h-width);
            int skip=!from;
            if(n>skip) {
                auto* first=h+(skip-1)*width;
                if(j) l.mtp->append(first,ids+skip,from+skip-1,n-skip);
                else s.draft->append(first,ids+skip,from+skip-1,n-skip);
            }
            std::copy_n(h+(n-1)*width,width,l.hidden.data());
        }
    };
    for(int d=0;d<4;++d) if(f.tick>=d && f.tick<tiles+d)
        jobs[d]=std::async(std::launch::async,run,d);
    for(auto& job:jobs) if(job.valid()) job.get();
    if(++f.tick<tiles+3) return false;
    f.tick=0;
    s.tokens.assign(l.pending.begin(),l.pending.begin()+f.limit);
    s.phase=f.phase[3]; s.phase_prefix=f.limit;
    s.suffix=f.suffix; s.suffix_prefix=f.limit;
    std::copy_n(l.hidden.data(),width,s.previous);
    s.split->project_host(s.previous); s.materialize();
    return true;
}
void cancel_prompt(int j,RamCache& ram) {
    need(j>=0 && j<count);
    auto& l=lane[j];
    bool paired=pair && pair->active[j];
    if(paired) {
        pair->active[j]=false;
        if(!pair->active[1] && !pair->active[2]) pair.reset();
    }
    if(fill[j].tick || paired) {
        // GDP banks are at different positions. Never allow a partial span
        // to become the active lineage, a parked donor or a rewind source.
        install(j); swap_meta(j,ram); s.rewind(0); ram.completed=0;
        if(j) l.mtp->rows=0;
        l.ids.clear();l.phase=0;l.suffix={};fill[j]={};
        swap_meta(j,ram);install(0);
    }
    l.pending.clear();l.ready=false;
}
