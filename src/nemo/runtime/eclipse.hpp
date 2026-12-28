// Included inside struct Helix. NEMO_D19_ECLIPSE=1 only.
//
// After a restart GPU 3 has no target work until X leaves stage 2, about four
// milliseconds after X left stage 0. Eclipse spends that hole on the target's
// own last stage. A host map fitted online predicts the stage-2 edge of X from
// its stage-0 edge, and stage 3 runs once on the prediction:
//
//   GPU0  X.S0 | B.S0 | Z.S0 | C.S0
//   GPU1         X.S1 | B.S1 | Z.S1 | C.S1
//   GPU2                X.S2 | B.S2
//   GPU3  B, C | cast(X) > Z   | X.S3 | B.S3
//
// The cast names the token after X with the seed of that very draw, when its
// command has already arrived. If it disagrees with B, its token Z runs S0
// and S1 ahead of the grandchild C, so a miss of B on Z costs two stages.
//
// The cast is a proposal. It reads committed banks, writes one free GDP bank
// and the KV rows of X on stage 3, all of which X.S3 writes again behind it on
// the same stream. Certificate, seed use and commit are those of Helix.
using Best=top_detail::Best;
const bool eclipse=eclipse_requested();
static constexpr int veil_shard=DraftHead::small/128*topk_detail::keep;
static constexpr int mtp_count=DraftHead::lexical/256*topk_detail::keep;
// How long stage 0 may hold C back for the verdict. Its thread is one block
// ahead of its GPU, and C cannot enter stage 1 before B leaves it anyway.
static constexpr int grace_us=500;
// Approximate ms saved by a deep and by a shallow alternate, and lost by a
// grandchild which starts one slot later. Only weights of a proposal.
static constexpr double deep_gain=3.2, shallow_gain=2.1, delay_cost=.9;

struct Guess { long stamp=0; int pos=-1, first=-1, runner=-1, shadow=-1, mixed=-1, chosen=-1; };
std::unique_ptr<umbra::Bridge> bridge;
std::vector<float> trail;                             // far draft thread
std::vector<Best> cast_items, mtp_items, mixed_items; // far draft thread
void* veil_host=nullptr;
float *veil_in=nullptr, *veil_out=nullptr;
Best *veil_receipt=nullptr, *mtp_receipt=nullptr;
hipEvent_t totality=nullptr;
bool recorded=false;           // stage-3 thread: totality has a generation
std::atomic<long> veiled{0};   // stamp of the lane whose cast is queued, or minus it
// Under lock.
std::array<long,slots> holder{}; // the lane which owns an edge slot
long stamps=0;
Ref settled;                   // the last certified lane, all edges landed
Guess guess;
long seeded=0;                 // stamp of the lane whose successor's seed is known
uint64_t future=0;
std::array<double,2> arm{};    // running accuracy: cast alone, cast with MTP
std::array<double,3> odds{};   // of Z, runner and B where Z differs from B
struct Tally {
    long seen=0, coupled=0, unseen=0, lapped=0, declined=0, late=0, deep=0, taken=0;
    long scored=0, first=0, runner=0, shadow=0, mixed=0, split=0, split_z=0, split_first=0, split_runner=0;
    double taken_ms=0;
} tally;

void open_eclipse() {
    if (!eclipse) return;
    if (draft.draft_head->mini_ids.size()!=size_t(2*DraftHead::small)) throw std::runtime_error(helix_bad_head);
    bridge=std::make_unique<umbra::Bridge>(size_t(wide));
    trail.resize(2*size_t(wide));
    cast_items.resize(topk_detail::capacity);
    mtp_items.resize(topk_detail::capacity);
    mixed_items.resize(2*topk_detail::capacity);
    arm.fill(.3);
    odds[0]=.3; odds[1]=.2; odds[2]=.25;
    const size_t floats=(size_t(wide)+width)*sizeof(float);
    HIP_OK(hipHostMalloc(&veil_host,floats+(2*veil_shard+mtp_count)*sizeof(Best),
                         hipHostMallocPortable|hipHostMallocCoherent));
    veil_in=static_cast<float*>(veil_host);
    veil_out=veil_in+wide;
    veil_receipt=reinterpret_cast<Best*>(veil_out+width);
    mtp_receipt=veil_receipt+2*veil_shard;
    // Two GPU stages now hold an alternate: stage 1 needs its KV rows too.
    auto& stage=*stages[1];
    stage.select();
    for (auto& b:stage.blocks) if (b->dsa)
        shadows[1].push_back(stage.global.alloc(2*(b->l.caches.front().count+dsa_detail::index_stride)));
    stages[3]->select();
    HIP_OK(hipEventCreateWithFlags(&totality,hipEventDisableTiming));
}
void close_eclipse() { // after join, every device is idle
    (void)hipSetDevice(3);
    if (totality) (void)hipEventDestroy(totality);
    if (veil_host) (void)hipHostFree(veil_host);
}
void report_eclipse() const {
    if (!eclipse) return;
    const auto& t=tally;
    std::cerr<<eclipse_casts<<t.seen<<eclipse_coupled<<t.coupled<<eclipse_unseen<<t.unseen<<eclipse_lapped<<t.lapped
             <<eclipse_declined<<t.declined<<eclipse_late<<t.late<<eclipse_deep<<t.deep<<eclipse_taken<<t.taken
             <<helix_ms<<t.taken_ms/std::max(1l,t.taken)<<std::endl;
    std::cerr<<eclipse_scored<<t.scored<<eclipse_first<<t.first<<eclipse_runner<<t.runner<<eclipse_shadow<<t.shadow
             <<eclipse_mixed<<t.mixed<<eclipse_split<<t.split<<eclipse_first<<t.split_first
             <<eclipse_runner<<t.split_runner<<eclipse_z<<t.split_z<<std::endl;
}

// Stage 3 thread. Queued between the Flush of a restart and X itself, so all
// banks but the committed one are free and X can only overwrite this pass.
void cast(Lane& lane) {
    auto missed=[&] { veiled=-lane.stamp; };
    while (lane.issued.load()<1 || !reached(landed[lane.slot][0])) {
        if (lane.dead || failed) return missed();
        nap(5);
    }
    // Starting this late would run into X itself.
    if (lane.issued.load()>1 && reached(landed[lane.slot][1])) return missed();
    // The previous cast may still be reading its input row.
    while (recorded && !reached(totality)) {
        if (lane.dead || failed) return missed();
        nap(5);
    }
    if (!bridge->apply(lane.pos,edge(lane.slot,0),veil_in)) return missed();
    auto& stage=*stages[3];
    const std::function<bool(int)> alive=[&](int) { return !lane.dead && !failed; };
    stage.attempt();
    const int done=stage.step(&lane.id,lane.pos,1,veil_in,veil_out,true,0,nullptr,nullptr,totality,&alive);
    stage.settle();
    stage.abandon();
    if (done<0) {
        HIP_OK(hipStreamSynchronize(stage.stream));
        return missed();
    }
    recorded=true;
    veiled=lane.stamp;
}

// Stages 0 and 1, on reaching C: hold it for the verdict, then let the named
// alternate pass. C was offered after the certificate of X, so the Commit of X
// is already behind this job on both stages.
void divert(int d,Lane& lane) {
    const auto from=Clock::now();
    while (lane.verdict.load()==1) {
        if (lane.dead || failed) return;
        if (!d && Clock::now()-from>std::chrono::microseconds(grace_us)) {
            int open=1;
            (void)lane.verdict.compare_exchange_strong(open,0);
            continue;
        }
        nap(5);
    }
    if (lane.verdict.load()==2 && !lane.dead) run(d,*lane.detour,true);
}

// Far draft thread. Both edges of the newest verified token. Its slot may be
// reissued while a late worker copies it: then the owner changed, and the
// sample is dropped.
void follow(const Sketch& s) {
    if (!s.past) return;
    const auto& lane=*s.past;
    {
        std::lock_guard<std::mutex> g(lock);
        if (holder[lane.slot]!=lane.stamp) { ++tally.lapped; return; }
        // take_slot cannot hand the next producer this row until both copies finish.
        std::copy_n(edge(lane.slot,0),wide,trail.data());
        std::copy_n(edge(lane.slot,2),wide,trail.data()+wide);
    }
    bridge->observe(lane.pos,trail.data(),trail.data()+wide);
    if (s.veiled) bridge->aim(s.pos);
}
bool cast_landed(const Sketch& s) {
    const long mine=s.lane->stamp;
    for (;;) {
        const long now=veiled.load();
        if (failed || s.epoch!=epoch || now==-mine) return false;
        if (now==mine && reached(totality)) return true;
        nap(5);
    }
}
// The compact C64 projection of GPUs 0 and 3, with a shortlist instead of a
// winner. Its scratch belongs to Extend, which cannot run before this sketch
// ends: proposal() of a restart waits for the far thread.
bool project_cast() {
    {
        std::lock_guard<std::mutex> g(lock);
        if (drawing[near_draft] || !sketches[near_draft].empty()) return false;
    }
    auto& head=*draft.draft_head;
    for (int h:{1,0}) {
        HIP_OK(hipSetDevice(3*h));
        auto& p=head.part[3*h];
        move_rows(p.input,veil_out,width,hipMemcpyHostToDevice,p.stream);
        head.mini[h].run(p.input,p.scores,DraftHead::small,p.stream);
        HIP_OK(hipGetLastError());
        topk_detail::shortlist<topk_detail::keep,false,128,true><<<DraftHead::small/(4*128),256,0,p.stream>>>(
            p.scores,veil_receipt+h*veil_shard,h*DraftHead::small);
        HIP_OK(hipGetLastError());
    }
    for (int h:{1,0}) {
        HIP_OK(hipSetDevice(3*h));
        HIP_OK(hipStreamSynchronize(head.part[3*h].stream));
    }
    stages[3]->select();
    return true;
}
// The token which should follow X instead of B, or -1.
int judge(const Sketch& s,int first,int runner) {
    // A redraw can schedule another writer of veil_out. Read that shared
    // row only once the certificate is definitive; the next choice then
    // waits for this sketch at proposal().
    while (!s.lane->certified) {
        if (failed || s.epoch!=epoch) return -1;
        nap(5);
    }
    if (!cast_landed(s) || !project_cast()) { ++tally.unseen; return -1; }
    const auto& head=*draft.draft_head;
    const double level=std::log(ColdHead::min_p);
    const int a=cold_draw::unpack<topk_detail::keep>(veil_receipt,2*veil_shard,head.mini_ids.data(),level,
                                                     cast_items.data(),topk_detail::capacity);
    if (a<1) { ++tally.unseen; return -1; }
    const int b=cold_draw::unpack<topk_detail::keep>(mtp_receipt,mtp_count,head.joined_lex.data(),level,
                                                     mtp_items.data(),topk_detail::capacity);
    bool known=false;
    uint64_t seed=0;
    {
        std::lock_guard<std::mutex> g(lock);
        known=seeded==s.lane->stamp;
        seed=future;
    }
    const int m=umbra::blend(cast_items.data(),a,mtp_items.data(),b,mixed_items.data(),2*topk_detail::capacity,level);
    Guess now;
    now.stamp=s.lane->stamp; now.pos=s.pos+1; now.first=first; now.runner=runner;
    now.shadow=umbra::pick(cast_items.data(),a,known,seed);
    now.mixed=m<1 ? now.shadow : umbra::pick(mixed_items.data(),m,known,seed);
    ++tally.seen;
    tally.coupled+=known;
    std::lock_guard<std::mutex> g(lock);
    if (s.epoch!=epoch) return -1;
    now.chosen=arm[1]<arm[0] ? now.shadow : now.mixed;
    guess=now;
    if (now.chosen==first || now.chosen<first_text) return -1;
    if (deep_gain*odds[0]<shallow_gain*odds[1]+delay_cost*odds[2]) { ++tally.declined; return -1; }
    return now.chosen;
}
// Reserve the alternate slot and hand Z to the stages through C. When stage 0
// has stopped waiting, Z queues behind C like any other runner.
Ref offer_deep(const Sketch& s,const Ref& behind,int id) {
    Ref side;
    {
        std::lock_guard<std::mutex> g(lock);
        if (s.epoch!=epoch || quit || current!=s.lane || !current->certified || spare ||
            lanes.size()<2 || lanes[1]!=behind) return nullptr;
        side=spare=std::make_shared<Lane>(id,s.pos+1,take_slot(),s.path);
        side->stamp=stamps;
        side->deep=true;
        behind->detour=side;
        int open=1;
        if (behind->verdict.compare_exchange_strong(open,2)) ++tally.deep;
        else {
            ++tally.late;
            side->deep=false;
            behind->detour.reset();
            push(0,Act::Spare,side);
        }
    }
    changed.notify_all();
    return side;
}
// fresh() for a restart with a cast. B and C are drafted and offered first,
// as always. The third lane and the runner wait for the verdict: neither can
// enter stage 0 before C does.
void fresh_veiled(const Sketch& s) {
    strand.step(hidden+size_t(s.serial%slots)*width,s.id,s.pos-1);
    relay_row(far_draft,s,true);
    if (s.epoch!=epoch) {
        HIP_OK(hipStreamSynchronize(strand.stream));
        publish(s);
        return;
    }
    int runner=-1,unused=-1;
    float gap=0,none=0;
    const int b=strand.pick(true,runner,gap);
    publish(s);
    strand.shortlist(mtp_receipt); // drained by the pick of C
    if (!offer(s.epoch,b,s.pos+1,s.path)) return;
    ++fresh_drafts;
    fresh_ms+=std::chrono::duration<double,std::milli>(Clock::now()-s.born).count();
    const bool buys=runner>=first_text && gap<margin;
    auto path=s.path;
    int c=-1;
    Ref side,second;
    if (b>=first_text) {
        strand.chain(b,s.pos);
        c=strand.pick(false,unused,none);
        lookup.push(path,b);
        if (!offer(s.epoch,c,s.pos+2,path,true)) return;
        {
            std::lock_guard<std::mutex> g(lock);
            if (s.epoch!=epoch || lanes.size()<2) return;
            second=lanes[1];
        }
        const int z=judge(s,b,buys ? runner : -1);
        if (z>=0) side=offer_deep(s,second,z);
        int open=1;
        (void)second->verdict.compare_exchange_strong(open,0);
    }
    if (!side && buys) side=offer_side(s,runner);
    // Z took the slot of the third lane. Extend drafts that one after a hit.
    if (!(side && side->deep) && c>=first_text && !late(s)) {
        strand.chain(c,s.pos+1);
        const int d=strand.pick(false,unused,none);
        lookup.push(path,c);
        (void)offer(s.epoch,d,s.pos+3,path);
    }
    if (side && !late(s)) {
        strand.chain(side->id,s.pos,true);
        side->child=strand.pick(false,unused,none);
        ++children;
    }
}

// Session thread, under lock: the exact token at pos is known.
void score(int id,int pos) {
    if (!guess.stamp || guess.pos!=pos) return;
    auto& t=tally;
    const auto g=std::exchange(guess,Guess());
    const bool first=id==g.first, runner=id==g.runner;
    ++t.scored;
    t.first+=first; t.runner+=runner; t.shadow+=id==g.shadow; t.mixed+=id==g.mixed;
    auto learn=[](double& v,bool hit) { v+=(double(hit)-v)/64; };
    learn(arm[0],id==g.shadow);
    learn(arm[1],id==g.mixed);
    if (g.chosen==g.first) return;
    ++t.split;
    t.split_z+=id==g.chosen; t.split_first+=first; t.split_runner+=runner;
    learn(odds[0],id==g.chosen);
    learn(odds[1],runner);
    learn(odds[2],first);
}
// The client sends the next draw as soon as X is certified, milliseconds
// before X finishes. Read its seed for the proposal; the draw itself still
// parses and consumes its own command.
bool foretell(const std::function<bool(uint64_t&)>& next,long stamp) {
    uint64_t seed=0;
    if (!next(seed)) return false;
    std::lock_guard<std::mutex> g(lock);
    seeded=stamp;
    future=seed;
    return true;
}
