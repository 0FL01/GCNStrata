// Included inside struct Helix. NEMO_D19_AXLE (../axle.hpp).
//
// Burst runs one FIFO thread per visit, and four things follow:
//   - an alternate sits between C and D in every queue, so D starts a whole
//     visit late although it depends on C alone;
//   - the twin visit of a GPU learns of an older lane when it lands. By then
//     two blocks are queued ahead of it, at each of the four later visits;
//   - a wait for an edge is queued on the stream which the twin needs;
//   - the tail is one launch unit of six blocks. After a miss the dead B still
//     runs it while the restart draft needs GPU 3.
// Here one thread owns a GPU: both visits, their banks and the only stream.
// It chooses again after every block. A visit holds two passes, the oldest
// queued lane and an alternate, and either can stop between blocks. The
// alternate leaves the FIFO: it needs the bank of its parent, found by
// position, not its place in the queue. Its KV row is swapped in for the one
// DSA block of the visit only, so any other pass may run in between.
static constexpr int unknown=-1000;
static constexpr int nothing=0, issued_one=1, withheld=2;
struct Pass {
    Ref lane;
    Stage::Row* row=nullptr;
    int next=0;
    bool side=false, entered=false, landed=false, done=false;
    bool swapped=false; // the KV rows of the alternate are in its store
    engram::Context path;
    void start(const Ref& to,bool alternate) {
        lane=to; path=to->path; side=alternate;
        next=0; entered=landed=done=swapped=false;
    }
};
struct Flight { hipEvent_t event=nullptr; Ref lane; int upto=0; };
struct Shaft {
    Pass main[2], side[2];
    int committed[2]={unknown,unknown}; // position of the committed bank
    std::deque<Flight> flights;
    int turn=0;
    // Read only at rest or after join.
    long borrowed=0, promoted_gates=0, blocks=0, held=0, gated=0, promoted=0, resumed=0, entries[2]={}, behind[2]={};
    double held_ms=0;
};
Shaft shaft[4];

void axle_open() {
    if (S!=cap) throw std::runtime_error(nemo_axle_path);
    for (int d=0;d<S;++d) {
        auto& stage=*stages[d];
        int dsa=0;
        for (auto& b:stage.blocks) dsa+=int(bool(b->dsa));
        if (dsa>1 || stage.device!=d%4 || stage.lo!=architecture::laps[d]) throw std::logic_error(nemo_axle_path);
        stage.rows_init();
        shaft[d%4].main[d/4].row=&stage.rows[0];
        shaft[d%4].side[d/4].row=&stage.rows[1];
    }
}
void axle_loop(int gpu) {
    (void)::prctl(PR_SET_TIMERSLACK,1000,0,0,0);
    try { stages[gpu]->select(); } catch (...) { fail(); }
    auto& a=shaft[gpu];
    bool holding=false;
    Clock::time_point since;
    for (;;) {
        bool active=false;
        if (failed) axle_drain(gpu);
        else try {
            const int step=axle_step(gpu,active);
            const bool held=step==withheld;
            if (held!=holding) {
                const auto now=Clock::now();
                if (held) { since=now; ++a.held; }
                else a.held_ms+=std::chrono::duration<double,std::milli>(now-since).count();
                holding=held;
            }
            if (step==issued_one) continue;
        } catch (...) { fail(); continue; }
        std::unique_lock<std::mutex> g(lock);
        if (quit) return;
        for (int v=0;v<2;++v) {
            const int d=gpu+4*v;
            const bool busy=a.main[v].lane || a.side[v].lane || !a.flights.empty();
            if (working[d] && !busy) changed.notify_all();
            working[d]=busy;
        }
        if (active) { g.unlock(); nap(5); continue; }
        // A finished alternate waits for its verdict here, without polling.
        await(g,[&]{ return quit || !jobs[gpu].empty() || !jobs[gpu+4].empty(); });
    }
}
// After a failure only drain. stop() fences every stream and flushes the
// banks; no mark or edge is recorded again before that.
void axle_drain(int gpu) {
    auto& a=shaft[gpu];
    for (int v=0;v<2;++v) {
        auto& stage=*stages[gpu+4*v];
        for (Pass* p:{&a.main[v],&a.side[v]}) {
            p->lane.reset();
            stage.forsake(*p->row);
        }
        a.committed[v]=unknown;
    }
    a.flights.clear();
    std::lock_guard<std::mutex> g(lock);
    jobs[gpu].clear();
    jobs[gpu+4].clear();
    // A worker idle at the time of failure may remove the final Flush
    // without changing working[]. Wake stop() even on this transition.
    changed.notify_all();
}
// The next job a visit can take. With a pass in the way only a Spare: it may
// overtake runs, commits and drops of its own lineage, never a Take or Flush.
bool axle_pop(int d,bool vacant,Job& job) {
    std::lock_guard<std::mutex> g(lock);
    auto& q=jobs[d];
    auto at=q.begin();
    if (!vacant) while (at!=q.end() && at->act!=Act::Spare) {
        if (at->act==Act::Take || at->act==Act::Flush) return false;
        ++at;
    }
    if (at==q.end()) return false;
    job=std::move(*at);
    q.erase(at);
    working[d]=true;
    return true;
}
void axle_cancel(int d) {
    auto& stage=*stages[d];
    auto& p=shaft[d%4].side[d/4];
    if (!p.lane) return;
    if (p.entered && !p.done) ++cuts;
    p.lane.reset();
    stage.forsake(*p.row);
    stage.abandon();
}
void axle_act(int d,const Job& job) {
    auto& stage=*stages[d];
    auto& a=shaft[d%4];
    const int v=d/4;
    auto &p=a.main[v], &side=a.side[v];
    switch (job.act) {
    case Act::Run:
        if (!job.lane->dead) p.start(job.lane,false); // a Flush always follows a dead lane
        break;
    case Act::Spare:
        if (job.lane->dead) break;
        if (side.lane && !side.lane->dead) throw std::logic_error(helix_no_side);
        axle_cancel(d);
        side.start(job.lane,true);
        break;
    case Act::Commit:
        stage.commit_oldest();
        ++a.committed[v];
        break;
    case Act::Flush:
        axle_cancel(d);
        stage.flush_spec();
        break;
    case Act::Drop:
        if (side.lane==job.lane) axle_cancel(d);
        break;
    case Act::Take:
        if (!job.lane->dead && side.lane==job.lane && side.entered) {
            // Its finished blocks stand; the rest continue as the drawn lane.
            for (auto& b:stage.blocks) if (b->gdp) {
                auto& g=*b->gdp;
                if (g.trial<0) throw std::logic_error(helix_no_side);
                g.spec.clear();
                g.spec.push_back(g.trial);
                g.trial=-1;
            }
            if (side.swapped) shadow(d,job.lane->pos,true,false);
            std::swap(p,side); // rows included; no other pass is left here
            side.lane.reset();
            p.side=false;
            ++a.promoted;
            a.resumed+=!p.done;
            if (p.done) p.lane.reset();
            break;
        }
        axle_cancel(d);
        stage.flush_spec();
        if (job.lane->dead) ++retired_take[d];
        else p.start(job.lane,false);
        break;
    }
}
// Where the state before this pass lives: an index in spec, or -1 for the
// committed bank. False: no pass here has finished writing it.
bool axle_parent(int d,const Pass& p,int& from) const {
    const auto& a=shaft[d%4];
    const auto& main=a.main[d/4];
    const int size=int(stages[d]->ring().spec.size());
    if (!p.side) { from=size-1; return true; }
    const int committed=a.committed[d/4];
    if (committed==unknown) return false;
    from=p.lane->pos-1-committed-1;
    const int ready=size-int(main.lane && main.entered);
    return from>=-1 && from<ready;
}
int axle_step(int gpu,bool& active) {
    auto& a=shaft[gpu];
    while (!a.flights.empty() && reached(a.flights.front().event)) {
        // Events retire in order on a device; their observers on different
        // host threads need not. Only advance the lane's global frontier.
        const auto& f=a.flights.front();
        auto& frontier=f.lane->retired;
        int seen=frontier.load();
        while (seen<f.upto && !frontier.compare_exchange_weak(seen,f.upto)) {}
        a.flights.pop_front();
    }
    for (int v=0;v<2;++v) {
        const int d=gpu+4*v;
        auto &p=a.main[v], &side=a.side[v];
        for (Job job;;job.lane.reset()) {
            if (side.lane && side.lane->dead) axle_cancel(d);
            if (p.lane && p.lane->dead) {
                if (p.entered) ++cuts;
                p.lane.reset();
                stages[d]->forsake(*p.row);
            }
            if (!axle_pop(d,!p.lane,job)) break;
            axle_act(d,job);
        }
    }
    Ref drawn;
    {
        std::lock_guard<std::mutex> g(lock);
        drawn=current;
    }
    axle::Bid bids[4];
    Pass* passes[4];
    int visit[4], n=0;
    bool ready=false;
    for (int v=0;v<2;++v) for (Pass* p:{&a.main[v],&a.side[v]}) {
        const int d=gpu+4*v;
        if (!p->lane || p->done) continue;
        active=true;
        auto& lane=*p->lane;
        int from=0, gap=0;
        if (!p->entered && !axle_parent(d,*p,from)) continue;
        if (d && !p->landed) {
            // Issued to the end, its producer cannot stall any more. Before
            // that there is nothing to reserve against.
            if (lane.issued.load()<d) continue;
            if (reached(landed[lane.slot][d-1])) p->landed=true;
            else if (!p->entered) gap=std::max(1,architecture::laps[d]-lane.retired.load());
        }
        bids[n].rank=rank(lane);
        bids[n].gap=gap;
        // Lending a reservation to a strong primary only when that
        // visit does not compete with an older unfinished one. The
        // producer edge has already been submitted (or none is used).
        bool lend=lane.strong && drawn && lane.pos==drawn->pos+1;
        if (lend && !v) {
            const auto& older=a.main[1].lane;
            if ((older && older->pos<=drawn->pos) || drawn->issued.load()<=gpu+4) lend=false;
        }
        bids[n].drawn=lane.chosen || lend;
        bids[n].gate=gate[d];
        ready|=!gap;
        visit[n]=d;
        passes[n++]=p;
    }
    active|=!a.flights.empty();
    if (!n) return nothing;
    // The hot head reads 16 Ki rows on each card and every token waits for it.
    // Let the blocks of its followers run out as the last visit does. Then
    // GPU 0 keeps one block at most until the draw: a miss needs it next.
    int room=axle::far;
    if (drawn && drawn->issued.load()>=S) {
        if (!drawn->judged) room=std::max(0,architecture::cuts.back()-drawn->retired.load()-1);
        else if (!gpu) room=1;
    }
    const int queued=int(a.flights.size());
    const int k=axle::pick(bids,n,queued,room,axled!=2);
    if (k<0) return ready && queued<axle::depth ? withheld : nothing;
    if (bids[k].drawn && passes[k]->lane->strong && !passes[k]->lane->chosen) {
        ++a.borrowed;
        if (bids[k].gap) ++a.promoted_gates;
    }
    if (!passes[k]->entered) {
        ++a.entries[visit[k]/4];
        a.behind[visit[k]/4]+=queued;
    }
    axle_issue(visit[k],*passes[k]);
    return issued_one;
}
void axle_issue(int d,Pass& p) {
    auto& stage=*stages[d];
    auto& a=shaft[d%4];
    auto& lane=*p.lane;
    if (!p.entered) {
        int from=0;
        if (!axle_parent(d,p,from)) throw std::logic_error(helix_no_side);
        if (d && !p.landed) { // only behind pick(): nothing else can start here
            HIP_OK(hipStreamWaitEvent(stage.stream,landed[lane.slot][d-1],0));
            ++a.gated;
        }
        if (!p.side && from<0) a.committed[d/4]=lane.pos-1;
        stage.open(*p.row,from,p.side);
        stage.enter(*p.row,lane.id,lane.pos,d ? edge(lane.slot,d-1) : nullptr);
        p.entered=true;
    }
    const int k=p.next;
    const bool swap=p.side && stage.blocks[k]->dsa;
    if (swap) shadow(d,lane.pos,false,true);
    stage.unit(*p.row,k,lane.id,lane.pos,p.path);
    if (swap) {
        shadow(d,lane.pos,true,true);
        shadow(d,lane.pos,false,false);
        p.swapped=true;
    }
    const bool last=++p.next==int(stage.blocks.size());
    Flight f;
    f.lane=p.lane;
    f.upto=stage.lo+p.next;
    if (last) {
        f.event=landed[lane.slot][d];
        stage.leave(*p.row,edge(lane.slot,d),f.event);
        stage.forsake(*p.row);
    } else {
        // At most drawn_depth are outstanding and they retire in order.
        f.event=mark[d%4][a.turn];
        a.turn=(a.turn+1)%3;
        HIP_OK(hipEventRecord(f.event,stage.stream));
    }
    a.flights.push_back(f);
    ++a.blocks;
    if (last) {
        lane.issued=d+1;
        if (p.side) p.done=true;
        else p.lane.reset();
    }
}
void axle_report() const {
    long parked=0;
    for (auto& s:stages.all) parked+=s->parked;
    std::cerr<<nemo_axle_head<<axled<<nemo_axle_parked<<parked<<std::endl;
    for (int g=0;g<4;++g) {
        const auto& a=shaft[g];
        std::cerr<<nemo_axle_gpu<<g<<nemo_axle_blocks<<a.blocks<<" borrowed:gated="<<a.borrowed<<":"<<a.promoted_gates<<nemo_axle_held<<a.held<<helix_colon<<a.held_ms
                 <<nemo_axle_gated<<a.gated<<nemo_axle_promoted<<a.promoted<<helix_colon<<a.resumed<<nemo_axle_behind;
        for (int v=0;v<2;++v) std::cerr<<double(a.behind[v])/std::max(1l,a.entries[v])<<helix_space;
        std::cerr<<std::endl;
    }
}
// Only at rest: every pass is gone and every stream is fenced.
void axle_rest() { for (auto& a:shaft) a.committed[0]=a.committed[1]=unknown; }
void axle_reset() {
    for (auto& a:shaft) {
        a.borrowed=a.promoted_gates=0;
        a.blocks=a.held=a.gated=a.promoted=a.resumed=0;
        a.held_ms=0;
        for (int v=0;v<2;++v) a.entries[v]=a.behind[v]=0;
    }
    for (auto& s:stages) s->parked=0;
}
