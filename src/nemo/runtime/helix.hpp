#pragma once
// Included inside namespace nemo, before Session. Masked MI50 .005 only.
//
// Pipe3 is a barrier: a proposal parks inside stage 2 until the target is
// drawn, because stage 3 had no reversible state, and GPU 0 owes every draft
// AND every stage-0 pass. Helix is a dataflow pipeline over the same kernels:
//
//   restart  GPU0  X.S0 | B.S0 | C.S0 | alternate.S0
//            GPU1         X.S1 | B.S1 | C.S1
//            GPU2                X.S2 | B.S2 | C.S2
//            GPU3  drafts B, C, runner   X.S3 | B.S3 | C.S3
//
// 1. All four stages own speculative GDP banks. A lane never stops: B enters
//    stage 3 when X leaves it, so a hit costs about one stage and a head.
// 2. A second MTP on GPU 3 drafts restarts while that GPU has no target work.
//    GPU 0 can then run B directly behind X, then C, then the runner-up of B.
// 3. Only stage 0 can delay a replacement token: later stages are always one
//    stage time ahead of it. Speculative passes are issued block by block and
//    are abandoned at the next block boundary when their lane dies.
//
// Every lane, including the drawn token, is speculative until the exact cold
// certificate. Commit only renames banks. Target kernels, their inputs and
// their order within a sequence are those of Stage::step.
inline constexpr char helix_mtp[]="mtp.";
inline constexpr char helix_embed[]="token_embd.weight", helix_output[]="output.weight";
inline constexpr char helix_free1[]=" gpu1_free_mib=";
inline constexpr char helix_depth[]="helix hit_depth ", helix_colon[]=":", helix_space[]=" ";
inline constexpr char helix_drafts[]="helix restart_B_ms=", helix_seeds[]=" side_children=", helix_seeded[]=" taken=";
inline constexpr char helix_starved[]=" hit_S3_issue_wait_ms=", helix_resumed[]=" exact_entries=";
inline constexpr char helix_bad_head[]="Helix requires the folded restart head";
inline constexpr char helix_bad_path[]="Helix requires the MI50 Engram Pipe3 path and its event edges";
inline constexpr char helix_no_side[]="missing Helix alternate", helix_no_row[]="missing Helix MTP row";
inline constexpr char helix_bad_rows[]="Helix MTP geometry", helix_busy[]="Helix started over live work";
inline constexpr char helix_gates[]="mi50 helix gates=", helix_span[]=" positions=", helix_free[]=" gpu3_free_mib=";
inline constexpr char helix_hits[]="helix hit=", helix_sides[]=" alternate=", helix_restarts[]=" restart=";
inline constexpr char helix_ms[]=" ms=", helix_cuts[]=" cuts=", helix_rejected[]=" rejected=";
inline constexpr char helix_iris[]="NEMO_D19_IRIS3", helix_bad_iris[]="invalid NEMO_D19_IRIS3", helix_off='0', helix_on='1';
inline constexpr char helix_tree[]="helix iris3", helix_near[]=" restart_side=", helix_next[]=" heir=", helix_steady[]=" steady_heir=";
inline constexpr char helix_of[]="/", helix_won[]=" won_at_stage=";

// The GPU 3 draft: same MTP kernels and weights, a private KV and scores.
struct Strand {
    using Best=top_detail::Best;
    static constexpr int blocks=width/32, half=65536, stride=half/256+2;
    static_assert(DraftHead::small*2==half && DraftHead::lexical==2*half);
    Stage& owner;
    const SplitHead& target;
    const DraftHead& head;
    Layer layer;
    MTP mtp;
    const QBlock* table;
    hipStream_t stream;     // borrowed: the queue Baton tested against stage 3
    lex_detail::View local; // Q0/Q1 lexical rows; Q2/Q3 already live here
    QBlock* encoded;
    float *h,*e,*scores;
    float *root; // head input after the last real step, for a second branch
    float *stem=nullptr; // Iris: the same after the first chained draft
    Best* picks;
    float* pinned=nullptr;
    Best* best=nullptr;
    QBlock* rows=nullptr;

    static Stage& chosen(Stage& s) { s.select(); return s; }
    Strand(Model& model,int capacity,Stage& stage,const SplitHead& split,const DraftHead& draft,bool twice):
        owner(chosen(stage)),target(split),head(draft),layer(model,helix_mtp,capacity,stage.scratch),mtp(layer),
        table(static_cast<const QBlock*>(model.data(helix_embed))),stream(draft.part[3].stream) {
        if (stage.device!=3 || !split.joined2.q || !split.joined3.q || draft.mini_ids.empty() || draft.joined_lex.size()!=size_t(2*half))
            throw std::runtime_error(helix_bad_head);
        encoded=static_cast<QBlock*>(layer.reserve(blocks*sizeof(QBlock)));
        h=layer.alloc(width); e=layer.alloc(width);
        root=layer.alloc(width);
        if (twice) stem=layer.alloc(width);
        scores=layer.alloc(2*half);
        picks=static_cast<Best*>(layer.reserve(2*stride*sizeof(Best)));
        constexpr size_t row=blocks*sizeof(QBlock), bytes=half*row, batch=2048;
        const auto* raw=static_cast<const unsigned char*>(model.data(helix_output));
        auto temp=std::make_unique<unsigned char[]>(batch*row);
        auto* w=static_cast<unsigned char*>(layer.reserve(bytes));
        for (size_t i=0;i<size_t(half);i+=batch) {
            for (size_t j=0;j<batch;++j)
                std::memcpy(temp.get()+j*row,raw+size_t(head.joined_lex[i+j])*row,row);
            HIP_OK(hipMemcpy(w+i*row,temp.get(),batch*row,hipMemcpyHostToDevice));
        }
        repack_plane(w,bytes,width,half);
        const auto* q=reinterpret_cast<const plane_detail::Pair*>(w);
        local=lex_detail::View{q,plane_detail::scale_tail(q,half,width/8),nullptr};
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),4*sizeof(Best)+2*row,hipHostMallocPortable));
        best=reinterpret_cast<Best*>(pinned);
        rows=reinterpret_cast<QBlock*>(best+4);
    }
    Strand(const Strand&)=delete;
    ~Strand() {
        (void)hipSetDevice(3);
        (void)hipStreamSynchronize(stream);
        if (pinned) (void)hipHostFree(pinned);
    }
    // Two host rows: a step may feed one chain before the pick fences both.
    void embed(int id,int slot) {
        auto* row=rows+slot*blocks;
        std::copy_n(table+size_t(id)*blocks,blocks,row);
        HIP_OK(hipMemcpyAsync(encoded,row,blocks*sizeof(QBlock),hipMemcpyHostToDevice,stream));
        unpack_rows<<<width/256,256,0,stream>>>(encoded,e);
        HIP_OK(hipGetLastError());
    }
    void step(const float* hidden,int id,int pos) {
        HIP_OK(hipMemcpyAsync(h,hidden,width*sizeof(float),hipMemcpyHostToDevice,stream));
        embed(id,0);
        mtp.step(h,e,pos,true,stream);
        HIP_OK(hipMemcpyAsync(root,mtp.x,width*sizeof(float),hipMemcpyDeviceToDevice,stream));
        HIP_OK(hipGetLastError());
    }
    // From the last chained state, or again from a kept one (root, stem). The
    // row at pos is speculative either way; the next real step overwrites it.
    void chain(int id,int pos,const float* from=nullptr) {
        HIP_OK(hipMemcpyAsync(h,from?from:mtp.x,width*sizeof(float),hipMemcpyDeviceToDevice,stream));
        embed(id,1);
        mtp.step(h,e,pos,true,stream);
        HIP_OK(hipGetLastError());
    }
    void keep_stem() {
        HIP_OK(hipMemcpyAsync(stem,mtp.x,width*sizeof(float),hipMemcpyDeviceToDevice,stream));
    }
    // The complete lexical half on one GPU, in the shard order and with the
    // tie policy of DraftHead::project_joined. Drains the stream.
    int pick(bool pair,int& runner,float& gap) {
        const auto* x=reinterpret_cast<const plane_detail::Inputs*>(mtp.x);
        local.run(mtp.x,scores,half,stream);
        lex_detail::joined<true><<<half/16,256,0,stream>>>(target.joined3,target.joined2,x,scores+half);
        HIP_OK(hipGetLastError());
        for (int i=0;i<2;++i) {
            float* y=scores+i*half;
            Best* part=picks+i*stride;
            Best* result=part+half/256;
            top_detail::reduce<<<half/1024,256,0,stream>>>(y,part);
            if (pair) top_detail::finish_pair<half><<<1,64,0,stream>>>(y,part,result);
            else top_detail::finish<half><<<1,64,0,stream>>>(part,result);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(best+2*i,result,(pair?2:1)*sizeof(Best),hipMemcpyDeviceToHost,stream));
        }
        HIP_OK(hipStreamSynchronize(stream));
        return lexical::merge<2>(best,half,head.joined_lex.data(),pair,runner,gap);
    }
};

// Supply the pipeline:
//   - three lanes: two gave (draft + four stages)/3 per hit at best;
//   - exact fallback draws, foreign tokens and rejected draws stay inside;
//   - the cold certificate leaves GPU 3 (ColdHead::relocate);
//   - the runner-up goes before the third lane on eligible restarts, and its
//     own child is drafted before the draw, so a recovery starts supplied.
//
// NEMO_D19_IRIS3=1 schedules a small tree instead of one chain and one leaf:
//   - an heir, the runner-up two positions ahead, runs before its parent is
//     drawn. It reads the in-flight banks of that parent, and a hit promotes
//     it to the alternate of the next draw. Without it that draw has none;
//   - alternates stream through stages 0..2, so a recovery resumes wherever
//     its pass is instead of always at stage 1;
//   - on a close first guess the runner-up precedes C on every stage.
// The order depends only on draft gaps, never on what other workers finished.
struct Helix {
    using Clock=std::chrono::steady_clock;
    using Stages=std::array<std::unique_ptr<Stage>,4>;
    // A certified target projection drains every older stage issue through
    // its slot. At most (root, B, C, D, runner) from each of three
    // generations can overlap before the next fence: the previous draw,
    // a provisional miss and its single cold redraw. A dead lane may have
    // passed the dead check and *not yet read its host edge*. Keep its
    // event and edge out of circulation, even on a delayed worker.
    // Iris adds an heir to each generation.
    static bool iris_mode() {
        const char* p=std::getenv(helix_iris);
        if (!p) return false;
        if ((*p!=helix_off && *p!=helix_on) || p[1]) throw std::runtime_error(helix_bad_iris);
        return *p==helix_on;
    }
    static constexpr int chain_slots=16, tree_slots=24;
    const bool iris=iris_mode();
    const int slots=iris ? tree_slots : chain_slots;
    const int span=iris ? 3 : 1;   // stages an alternate may cross before its draw
    static constexpr int most=3;   // lanes behind the drawn token
    static constexpr int first_text=1000;
    static constexpr float margin=4.f; // draft gap which still buys an alternate
    // Iris prices, in draft gap. Below duel the runner-up is likelier than B
    // and C both landing. Below lead it is worth moving a third lane back.
    static constexpr float duel=1.f, lead=2.f;
    static constexpr int near_draft=0, far_draft=1;
    // Alternates are pushed only behind the commit of the drawn token, and a
    // hit drops one before any refill: committed, three lanes, two alternates.
    static int banks(int d) { return d<(iris_mode() ? 3 : 1) ? most+3 : most+2; }
    // Publish a deterministic depth after each sketch, independently
    // of whether stage 2 finishes before the last MTP projection.
    std::array<double,2> ballot_ms{};
    std::array<long,2> ballots{};
    struct Lane {
        const int id,pos,slot;
        const engram::Context path;  // before id, as Stage::step consumes it
        std::atomic<int> issued{0};  // stages whose completion event is recorded
        std::atomic<int> child{-1};  // alternate only: the draft that follows it
        std::atomic<bool> dead{false}, paced{true}, certified{false};
        // Set under the lock which publishes the lane, then immutable.
        int rival=-1;    // runner-up of the pick which proposed this lane
        float gap=0;
        bool side=false; // an alternate, with the three below
        int cell=0;      // trial bank and shadow rows
        int parent=-1;   // see GDPRecurrence::ring_fork
        int origin=0;    // report: 0 after a restart, 1 its heir, 2 heir after a hit
        Lane(int token,int position,int row,const engram::Context& before):
            id(token),pos(position),slot(row),path(before) {}
    };
    using Ref=std::shared_ptr<Lane>;
    // One FIFO per stage. Its thread is the only writer of that stage, so a
    // commit or flush lands between exactly the passes it separates.
    enum class Act { Run, Commit, Flush, Spare, Drop, Take };
    struct Job { Act act=Act::Flush; Ref lane; };
    // Every choice makes one real MTP row, pos-1, on one GPU (Fresh or
    // Extend) and copies it to the other (Pull). serial names that row: a
    // redrawn position makes it twice, and both queues keep the order.
    enum class Task { Fresh, Extend, Pull };
    struct Sketch {
        Task task=Task::Pull;
        int id=-1,pos=0;
        long epoch=0,serial=0;
        bool recovered=false; // lane is an alternate already under way
        Clock::time_point born;
        Ref lane;
        engram::Context path{};
    };
    struct Choice { bool offered=false, hit=false, side=false; int proposed=-1, origin=0; };

    Stages& stages;
    Lookahead& draft;
    const engram::Lookup& lookup;
    Strand strand;
    const int capacity;
    static constexpr int ahead=most;
    bool gate[4]={}, marking[4][3]={};
    float *edges=nullptr, *hidden=nullptr, *relays=nullptr, *staging=nullptr;
    hipEvent_t landed[tree_slots][4]={}, mark[4][3]={};
    // KV rows of one position: [primary | alternate | Iris: another]. Lanes
    // issued after the alternate still descend from the primary, so its rows
    // are back in the cache before any other pass; Take installs the others.
    std::vector<float*> shadows[3];
    long retired_take[4]={};
    // By cell and stage: the position of a complete alternate. Written only
    // by this GPU thread or at rest.
    int saved[2][4]={{-1,-1,-1,-1},{-1,-1,-1,-1}};
    void forget_sides(int d) { saved[0][d]=saved[1][d]=-1; }

    std::mutex lock;
    std::condition_variable changed;
    std::deque<Job> jobs[4];
    std::deque<Sketch> sketches[2];
    bool working[4]={}, drawing[2]={};
    std::deque<Ref> lanes;       // proposals behind current, in position order
    Ref current, spare;          // spare: alternate of the next draw
    Ref heir;                    // alternate of the draw after it, if the first lane hits
    bool live=false, quit=false;
    static_assert(chain_slots>3*(most+2) && tree_slots>3*(most+3));
    int next_slot=0;
    int take_slot() { // both callers hold lock
        const int row=next_slot;
        next_slot=(row+1)%slots;
        return row;
    }
    long serial=0;
    std::exception_ptr failure;
    std::atomic<bool> failed{false};
    std::atomic<bool> closing{false}; // a restart is about to be drawn
    std::atomic<long> epoch{0};
    std::atomic<int> extending{0}, rowing{0}; // unfinished Extend, and its real row

    static constexpr int relay_rows=32;
    static constexpr int relay_words=dsa_detail::kv_stride+dsa_detail::index_stride;
    static constexpr size_t stage_words=size_t(1)<<20;
    std::array<std::atomic<long>,relay_rows> tag; // serial of the published row
    // GPU 3 holds the committed MTP rows [0,mirrored). Below base they come in
    // bulk from GPU 0, which is quiet there; later ones through the relay.
    int mirrored=0, base=0;

    std::array<long,3> count{};  // hit, alternate, restart
    std::array<double,3> price{};
    std::array<long,4> depths{}; // hits by distance from the restart, 4 = more
    std::array<double,4> depth_price{};
    int depth=0;
    long fresh_drafts=0, children=0, taken=0, entries=0; // reported while idle
    double fresh_ms=0, starved_ms=0;
    std::array<long,3> side_offers{}, side_wins{}; // by Lane::origin
    std::array<double,3> side_price{};
    std::array<long,4> side_depth{}; // stages issued when an alternate won
    std::atomic<long> cuts{0};
    long rejected=0;
    std::vector<std::thread> threads;

    static void nap(int us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); }
    static bool reached(hipEvent_t e) {
        const auto status=hipEventQuery(e);
        if (status==hipErrorNotReady) {
            (void)hipGetLastError(); // must not surface as a launch error
            return false;
        }
        HIP_OK(status);
        return true;
    }
    float* edge(int slot,int d) const { return edges+size_t(slot)*(3*size_t(wide)+width)+size_t(d)*wide; }

    Helix(Model& model,int limit,Stages& all,const SplitHead& split,const DraftHead& head,Lookahead& lookahead,
          const Baton& baton): stages(all),draft(lookahead),lookup(*all[0]->graft),
          strand(model,limit,*all[3],split,head,iris),capacity(limit) {
        for (auto& t:tag) t=-1;
        // Edges and rows are read by another GPU behind an event.
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&edges),slots*(3*size_t(wide)+width)*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&relays),size_t(relay_rows)*relay_words*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&hidden),size_t(slots)*width*sizeof(float),hipHostMallocPortable));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&staging),stage_words*sizeof(float),hipHostMallocPortable));
        for (int d=0;d<4;++d) {
            stages[d]->select();
            // System fence on completion: it publishes the edge.
            for (int i=0;i<slots;++i) HIP_OK(hipEventCreateWithFlags(&landed[i][d],hipEventDisableTiming));
            for (auto& e:mark[d]) HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableTiming|hipEventDisableSystemFence));
            // A waiting stage must not hold a queue used by a draft or a head.
            gate[d]=d && baton.gate[d] && baton.shard[d];
        }
        for (int d=0;d<span;++d) {
            auto& stage=*stages[d];
            stage.select();
            for (auto& b:stage.blocks) if (b->dsa)
                shadows[d].push_back(stage.global.alloc((iris?3:2)*(b->l.caches.front().count+dsa_detail::index_stride)));
        }
        size_t free=0,total=0;
        stages[3]->select();
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<helix_gates<<gate[1]<<gate[2]<<gate[3]<<helix_span<<capacity<<helix_free<<(free>>20);
        stages[1]->select();
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<helix_free1<<(free>>20)<<std::endl;
        try {
            for (int d=0;d<4;++d) threads.emplace_back([this,d]{ stage_loop(d); });
            for (int k=0;k<2;++k) threads.emplace_back([this,k]{ draft_loop(k); });
        } catch (...) { join(); throw; }
    }
    Helix(const Helix&)=delete;
    ~Helix() {
        join();
        for (int d=0;d<4;++d) {
            (void)hipSetDevice(d);
            (void)hipDeviceSynchronize();
            for (auto& slot:landed) if (slot[d]) (void)hipEventDestroy(slot[d]);
            for (auto e:mark[d]) if (e) (void)hipEventDestroy(e);
        }
        for (float* p:{edges,hidden,relays,staging}) if (p) (void)hipHostFree(p);
    }
    void join() {
        {
            std::lock_guard<std::mutex> g(lock);
            quit=true;
            ++epoch;
            kill();
            if (current) current->dead=true;
        }
        changed.notify_all();
        for (auto& t:threads) if (t.joinable()) t.join();
    }
    // Only while no lane is live: the draft threads write some of these.
    void report() const {
        std::cerr<<"helix ballots near="<<ballots[0]<<" wait="<<ballot_ms[0]
                              <<" far="<<ballots[1]<<" wait="<<ballot_ms[1]<<std::endl;
        std::cerr<<helix_hits<<count[0]<<helix_ms<<price[0]/std::max(1l,count[0])
                 <<helix_sides<<count[1]<<helix_ms<<price[1]/std::max(1l,count[1])
                 <<helix_restarts<<count[2]<<helix_ms<<price[2]/std::max(1l,count[2])
                 <<helix_cuts<<cuts.load()<<helix_rejected<<rejected<<std::endl;
        std::cerr<<helix_depth;
        for (int i=0;i<4;++i) std::cerr<<depths[i]<<helix_colon<<depth_price[i]/std::max(1l,depths[i])<<helix_space;
        std::cerr<<std::endl<<helix_drafts<<fresh_ms/std::max(1l,fresh_drafts)<<helix_starved<<starved_ms/std::max(1l,count[0])
                 <<helix_seeds<<children<<helix_seeded<<taken<<helix_resumed<<entries<<" retired_take="<<retired_take[0]<<std::endl;
        if (!iris) return;
        std::cerr<<helix_tree;
        int i=0;
        for (const char* name:{helix_near,helix_next,helix_steady}) {
            std::cerr<<name<<side_wins[i]<<helix_of<<side_offers[i]<<helix_ms<<side_price[i]/std::max(1l,side_wins[i]);
            ++i;
        }
        std::cerr<<helix_won;
        for (long n:side_depth) std::cerr<<n<<helix_space;
        std::cerr<<std::endl;
    }
    void reset_counts() {
        ballot_ms.fill(0); ballots.fill(0);
        side_offers.fill(0); side_wins.fill(0); side_price.fill(0); side_depth.fill(0);
        count.fill(0); price.fill(0); depths.fill(0); depth_price.fill(0);
        cuts=0; rejected=0; depth=0;
        fresh_drafts=children=taken=entries=0;
        for (auto& r:retired_take) r=0;
        fresh_ms=starved_ms=0;
    }
    void account(const Choice& choice,double ms) {
        const int kind=choice.hit ? 0 : choice.side ? 1 : 2;
        ++count[kind];
        price[kind]+=ms;
        if (kind==1) { ++side_wins[choice.origin]; side_price[choice.origin]+=ms; }
        if (!choice.hit) { depth=0; return; }
        ++depths[std::min(depth,3)];
        depth_price[std::min(depth,3)]+=ms;
        ++depth;
    }

    // --- under lock -------------------------------------------------------
    void push(int d,Act act,Ref lane=nullptr) {
        Job job;
        job.act=act;
        job.lane=std::move(lane);
        jobs[d].push_back(std::move(job));
    }
    void kill() {
        for (auto& lane:lanes) lane->dead=true;
        lanes.clear();
        for (auto* side:{&spare,&heir}) {
            if (*side) (*side)->dead=true;
            side->reset();
        }
    }
    Ref launch(int id,int pos,const engram::Context& path) {
        auto lane=std::make_shared<Lane>(id,pos,take_slot(),path);
        for (int d=0;d<4;++d) push(d,Act::Run,lane);
        return lane;
    }
    bool idle() const {
        for (int d=0;d<4;++d) if (working[d] || !jobs[d].empty()) return false;
        return !drawing[0] && !drawing[1] && sketches[0].empty() && sketches[1].empty();
    }
    // ----------------------------------------------------------------------
    // Poll through one cycle, then sleep: an idle server must not spin.
    template<class P> void await(std::unique_lock<std::mutex>& g,P ready) {
        const auto until=Clock::now()+std::chrono::milliseconds(3);
        while (!ready()) {
            if (live && Clock::now()<until) { g.unlock(); nap(5); g.lock(); }
            else changed.wait(g);
        }
    }
    void fail() {
        {
            std::lock_guard<std::mutex> g(lock);
            if (!failure) failure=std::current_exception();
            failed=true;
        }
        changed.notify_all();
    }
    template<class Q> bool fetch(std::deque<Q>& queue,bool& busy,Q& item) {
        std::unique_lock<std::mutex> g(lock);
        busy=false;
        if (queue.empty()) changed.notify_all();
        await(g,[&]{ return !queue.empty() || quit; });
        if (queue.empty()) return false;
        item=std::move(queue.front());
        queue.pop_front();
        busy=true;
        return true;
    }

    // Stage threads --------------------------------------------------------
    void stage_loop(int d) {
        (void)::prctl(PR_SET_TIMERSLACK,1000,0,0,0);
        try { stages[d]->select(); } catch (...) { fail(); }
        Job job;
        while (fetch(jobs[d],working[d],job)) {
            // After a failure only drain. Session discards and reports it.
            if (!failed) try { act(d,job); } catch (...) { fail(); }
            job.lane.reset();
        }
    }
    void act(int d,const Job& job) {
        auto& stage=*stages[d];
        switch (job.act) {
        case Act::Run: run(d,*job.lane,false); break;
        case Act::Spare: run(d,*job.lane,true); break;
        case Act::Commit: stage.commit_oldest(); break;
        case Act::Flush:
            stage.flush_spec();
            forget_sides(d);
            break;
        case Act::Drop: // the primary won: its KV rows are already in place
            for (auto& b:stage.blocks) if (b->gdp) b->gdp->side(job.lane->cell)=-1;
            saved[job.lane->cell][d]=-1;
            break;
        case Act::Take: { // the alternate won: its bank is now the oldest lane
            // The provisional choice can be rejected *while* S0 is
            // preparing the alternate. Its paced Spare then cuts early or
            // never starts. The failure path queued Flush for this very
            // lane and killed all its descendants, so nobody can use it.
            if (job.lane->dead) {
                ++retired_take[d];
                stage.flush_spec();
                forget_sides(d);
                break;
            }
            const int cell=job.lane->cell;
            if (saved[cell][d]!=job.lane->pos) throw std::logic_error(helix_no_side);
            for (auto& b:stage.blocks) if (b->gdp) {
                auto& g=*b->gdp;
                const int bank=g.side(cell);
                if (bank<0) throw std::logic_error(helix_no_side);
                g.spec.clear();
                g.spec.push_back(bank);
                g.trial=g.branch=-1; // an heir of the loser dies with it
            }
            shadow(d,job.lane->pos,1+cell,false);
            forget_sides(d);
            break;
        }
        }
    }
    void run(int d,Lane& lane,bool side) {
        auto& stage=*stages[d];
        if (d) {
            while (lane.issued.load()<d) {
                if (lane.dead || failed) return;
                nap(5);
            }
            if (lane.dead) return; // a Flush always follows a dead lane
            const auto before=landed[lane.slot][d-1];
            if (gate[d]) HIP_OK(hipStreamWaitEvent(stage.stream,before,0));
            else while (!reached(before)) {
                if (lane.dead || failed) return;
                nap(5);
            }
        } else if (lane.dead) return;
        if (side) {
            shadow(d,lane.pos,0,true);
            stage.fork_side(lane.cell,lane.parent); // reads its parent, not the newest lane
        } else stage.speculate();
        auto path=lane.path;
        const std::function<bool(int)> pace=[&](int k) { return paced(d,lane,k); };
        const int done=stage.step(&lane.id,lane.pos,1,d?edge(lane.slot,d-1):nullptr,edge(lane.slot,d),true,0,nullptr,
                                  d?nullptr:&path,landed[lane.slot][d],lane.paced?&pace:nullptr);
        stage.settle();
        if (side) {
            if (done>=0) {
                shadow(d,lane.pos,1+lane.cell,true);
                saved[lane.cell][d]=lane.pos;
            }
            shadow(d,lane.pos,0,false); // also after an abandoned pass
        }
        if (done<0) { ++cuts; return; }
        lane.issued=d+1;
    }
    // Blocks which may wait on the GPU behind the running one. Enough to hide
    // the host, few enough to abandon. Stage 0 delays a replacement token and
    // stage 3 its drafts; 1 and 2 have a stage time of slack after a miss.
    int backlog(int d,const Lane& lane) const {
        if (!d) return closing ? 0 : 1;
        if (lane.side) return 1; // a hit drops it in front of the next lanes
        return d==3 ? 1 : 2;
    }
    bool paced(int d,Lane& lane,int k) {
        if (lane.dead) return false;
        if (!lane.paced) return true;
        // The last mark of a prior (possibly cut) lane can still be
        // pending. Each stage has one issuing thread. Do not re-record
        // an event until its previous generation has retired.
        auto& pending=marking[d][k%3];
        while (pending && !reached(mark[d][k%3])) {
            if (lane.dead || failed) return false;
            if (!lane.paced) return true;
            nap(5);
        }
        HIP_OK(hipEventRecord(mark[d][k%3],stages[d]->stream));
        pending=true;
        const int behind=k-backlog(d,lane);
        if (behind>=0) while (!reached(mark[d][behind%3])) {
            if (lane.dead || failed) return false;
            if (!lane.paced) break;
            nap(5);
        }
        return true;
    }
    // All on the stage stream: ordered with the passes around it.
    // which: 0 the primary, 1+cell an alternate.
    void shadow(int d,int pos,int which,bool save) {
        auto& stage=*stages[d];
        int i=0;
        for (auto& b:stage.blocks) if (b->dsa) {
            const size_t kv=b->l.caches.front().count, index=dsa_detail::index_stride;
            float* store=shadows[d].at(i++)+size_t(which)*(kv+index);
            auto copy=[&](float* row,size_t words) {
                HIP_OK(hipMemcpyAsync(save?store:row,save?row:store,words*sizeof(float),hipMemcpyDeviceToDevice,stage.stream));
                store+=words;
            };
            copy(b->dsa->cache+size_t(pos)*kv,kv);
            copy(b->dsa->index+size_t(pos)*index,index);
        }
    }

    // Draft threads --------------------------------------------------------
    void draft_loop(int who) {
        (void)::prctl(PR_SET_TIMERSLACK,1000,0,0,0);
        try { stages[who==far_draft ? 3 : 0]->select(); } catch (...) { fail(); }
        Sketch s;
        while (fetch(sketches[who],drawing[who],s)) {
            const bool extends=s.task==Task::Extend;
            if (!failed) try {
                if (who==far_draft && mirrored<base) copy_rows(mirrored,base);
                if (s.task==Task::Pull) pull(who,s);
                else if (extends) extend(s);
                else fresh(s);
            } catch (...) { fail(); }
            if (extends) --extending;
            s.lane.reset();
        }
    }
    Layer& layer(int who) { return who==far_draft ? strand.layer : draft.layer; }
    hipStream_t stream(int who) const { return who==far_draft ? strand.stream : draft.stream; }
    void relay_row(int who,const Sketch& s,bool store) {
        float* host=relays+size_t(s.serial%relay_rows)*relay_words;
        for (Span c:layer(who).caches) {
            float* p=c.ptr+size_t(s.pos-1)*c.count;
            move_rows(store?host:p,store?p:host,c.count,store?hipMemcpyDeviceToHost:hipMemcpyHostToDevice,stream(who));
            host+=c.count;
        }
        HIP_OK(hipGetLastError());
    }
    // Only after the producer stream was fenced.
    void publish(const Sketch& s) { tag[s.serial%relay_rows]=s.serial; }
    void pull(int who,const Sketch& s) {
        while (tag[s.serial%relay_rows].load()!=s.serial) {
            if (failed) throw std::runtime_error(helix_no_row);
            nap(5);
        }
        relay_row(who,s,false);
        // Retire the read before this slot can be reused. Only this worker
        // waits, not the producer or the verified chain.
        HIP_OK(hipStreamSynchronize(stream(who)));
    }
    void copy_rows(int lo,int hi) {
        HIP_OK(hipStreamSynchronize(strand.stream));
        for (int c=0;c<int(strand.layer.caches.size());++c) {
            const Span from=draft.layer.caches.at(c), to=strand.layer.caches.at(c);
            if (from.count!=to.count) throw std::logic_error(helix_bad_rows);
            for (size_t at=size_t(lo)*to.count,end=size_t(hi)*to.count;at<end;) {
                const size_t n=std::min(size_t(stage_words),end-at);
                stages[0]->select();
                HIP_OK(hipMemcpy(staging,from.ptr+at,n*sizeof(float),hipMemcpyDeviceToHost));
                stages[3]->select();
                HIP_OK(hipMemcpy(to.ptr+at,staging,n*sizeof(float),hipMemcpyHostToDevice));
                at+=n;
            }
        }
        mirrored=hi;
    }
    // False: the prefix this proposal was drafted for is gone or complete.
    bool offer(long when,int id,int pos,const engram::Context& path,int rival=-1,float gap=0) {
        {
            std::lock_guard<std::mutex> g(lock);
            if (when!=epoch || quit || !current || int(lanes.size())>=ahead || pos+2>=capacity) return false;
            const int tail=lanes.empty() ? current->pos : lanes.back()->pos;
            if (pos!=tail+1) return false;
            lanes.push_back(launch(id,pos,path));
            lanes.back()->rival=rival; // read only by offer_heir, under this lock
            lanes.back()->gap=gap;
        }
        changed.notify_all();
        return true;
    }
    // Under lock. The same FIFO order on every stage it crosses.
    Ref launch_side(int id,int pos,const engram::Context& path,int parent,int origin) {
        auto lane=std::make_shared<Lane>(id,pos,take_slot(),path);
        const Ref& other=spare ? spare : heir;
        lane->side=true;
        lane->cell=other ? 1-other->cell : 0;
        lane->parent=parent;
        lane->origin=origin;
        ++side_offers[origin];
        for (int d=0;d<span;++d) push(d,Act::Spare,lane);
        return lane;
    }
    // Lowest priority on GPU 0. It reads the committed bank, so the commit of
    // its parent must already be queued. Null: no longer wanted.
    Ref offer_side(const Sketch& s,int id) {
        while (!s.lane->certified) {
            if (s.epoch!=epoch || failed) return nullptr;
            nap(10);
        }
        Ref side;
        {
            std::lock_guard<std::mutex> g(lock);
            if (s.epoch!=epoch || quit || current!=s.lane || spare || lanes.empty()) return nullptr;
            side=spare=launch_side(id,s.pos+1,s.path,-1,0);
        }
        changed.notify_all();
        return side;
    }
    // Iris: the runner-up of the second lane, before the first is drawn. If
    // the first hits, this is the alternate of the draw after it. The commit
    // of s must be queued before: it frees the sixth bank, and makes the
    // first lane the oldest in-flight bank on all three stages.
    Ref offer_heir(const Sketch& s) {
        if (!iris) return nullptr;
        auto wanted=[&] {
            return s.epoch==epoch && !quit && current==s.lane && !heir && lanes.size()>1 &&
                   lanes[0]->id>=first_text && lanes[1]->rival>=first_text && lanes[1]->gap<lead;
        };
        {
            std::lock_guard<std::mutex> g(lock);
            if (!wanted()) return nullptr;
        }
        while (!s.lane->certified) {
            if (s.epoch!=epoch || failed) return nullptr;
            nap(10);
        }
        Ref side;
        {
            std::lock_guard<std::mutex> g(lock);
            if (!wanted()) return nullptr;
            const auto& primary=*lanes[1];
            side=heir=launch_side(primary.rival,primary.pos,primary.path,0,s.task==Task::Extend ? 2 : 1);
        }
        changed.notify_all();
        return side;
    }
    // Stage 3 of this token is next on GPU 3: stop buying drafts there.
    bool late(const Sketch& s) const {
        return s.epoch!=epoch || failed;
    }
    // Restart: GPU 3 has no target work for about three stage times.
    void fresh(const Sketch& s) {
        strand.step(hidden+size_t(s.serial%slots)*width,s.id,s.pos-1);
        relay_row(far_draft,s,true);
        if (s.epoch!=epoch) { // still owes GPU 0 the row, but no proposal
            HIP_OK(hipStreamSynchronize(strand.stream));
            publish(s);
            return;
        }
        int runner=-1,unused=-1,seeded=-1,rival=-1;
        float gap=0,none=0,lean=0;
        int b=strand.pick(true,runner,gap); // fences the real row too
        publish(s);
        {
            std::lock_guard<std::mutex> g(lock);
            if (s.epoch==epoch && !lanes.empty() && lanes.front()->pos==s.pos+1) seeded=lanes.front()->id;
        }
        if (seeded>=0) {
            // A recovered alternate brought its own child. Keep that lane; if
            // the real hidden row disagrees, its draft is the best alternate.
            if (b!=seeded) { runner=b; gap=0; }
            b=seeded;
        } else {
            if (!offer(s.epoch,b,s.pos+1,s.path)) return;
            ++fresh_drafts;
            fresh_ms+=std::chrono::duration<double,std::milli>(Clock::now()-s.born).count();
        }
        const bool buys=runner>=first_text && gap<margin;
        Ref side,next;
        // On a close call B and C rarely both land: C yields its place.
        const bool first=iris && buys && gap<duel;
        if (first) side=offer_side(s,runner);
        int c=-1;
        auto path=s.path;
        if (b>=first_text) {
            strand.chain(b,s.pos);
            if (iris) strand.keep_stem();
            c=strand.pick(iris,rival,lean);
            lookup.push(path,b);
            if (!offer(s.epoch,c,s.pos+2,path,rival,lean)) return;
        }
        // Cover the alternate before extending to a third lane.
        if (buys && !first) side=offer_side(s,runner);
        // One spare on a restart, total. B' if B is contested, otherwise
        // C' against the soon-to-be committed B. Preserve every D and the
        // Extend policy, including later heirs. No fifth pick in Fresh.
        if (!buys) next=offer_heir(s);
        if (c>=first_text && !late(s)) {
            strand.chain(c,s.pos+1);
            int other=-1;
            const int d=strand.pick(iris,other,none);
            lookup.push(path,c);
            (void)offer(s.epoch,d,s.pos+3,path,other,none);
        }
        // Reads the row of B, so it precedes the chain which replaces that
        // row. A recovered token reaches stage 3 too early to pay for it.
        if (next && !s.recovered && !late(s)) {
            strand.chain(rival,s.pos+1,strand.stem);
            next->child=strand.pick(false,unused,none);
            ++children;
        }
        if (side && !late(s)) {
            strand.chain(runner,s.pos,strand.root);
            side->child=strand.pick(false,unused,none);
            ++children;
        }
    }
    // Hit: GPU 3 is busy with the next result, GPU 0 is not.
    void extend(const Sketch& s) {
        draft.step(hidden+size_t(s.serial%slots)*width,s.id,s.pos-1);
        relay_row(near_draft,s,true);
        // A miss on the next draw needs this row on GPU 3 at once.
        HIP_OK(hipStreamSynchronize(draft.stream));
        publish(s);
        --rowing;
        (void)offer_heir(s); // needs no new draft, so it precedes the refill
        std::vector<int> chain;
        {
            std::lock_guard<std::mutex> g(lock);
            // A later hit already queued a sketch with a real hidden row.
            if (s.epoch!=epoch || !current || current->pos!=s.pos || int(lanes.size())>=ahead) return;
            for (auto& lane:lanes) chain.push_back(lane->id);
        }
        static_assert(most<=4); // Lookahead keeps four unfenced chain rows
        auto path=s.path;
        int pos=s.pos;
        for (int id:chain) {
            if (id<first_text) return;
            draft.chain(id,pos++);
            lookup.push(path,id);
        }
        auto& head=*draft.draft_head;
        for (;;) {
            head.pair=iris;
            const int id=draft.pick(pos);
            head.pair=false;
            if (!offer(s.epoch,id,pos+1,path,iris ? head.runner : -1,iris ? head.gap : 0)) return;
            (void)offer_heir(s);
            if (id<first_text) return;
            {
                std::lock_guard<std::mutex> g(lock);
                if (s.epoch!=epoch || int(lanes.size())>=ahead) return;
            }
            draft.chain(id,pos++);
            lookup.push(path,id);
        }
    }

    // Session thread -------------------------------------------------------
    void begin(int pos) {
        {
            std::lock_guard<std::mutex> g(lock);
            if (!idle() || failed) throw std::logic_error(helix_busy);
            draft.draft_head->helix_pick=true;
            draft.exclusive=false; // GPU 0 drafts keep their own stream
            base=pos-1;
            mirrored=std::min(mirrored,base);
            live=true;
        }
        changed.notify_all();
    }
    // The drawn token is the oldest lane, the alternate, or new. Nothing is
    // committed here. A rejected draw calls again at the same position with
    // the exact token: the wrong one, still uncommitted, dies with its lanes.
    Choice choose(int id,int pos,const engram::Context& prefix,const float* last) {
        Choice c;
        {
            std::unique_lock<std::mutex> g(lock);
            // relay slots and hidden rows are bounded
            await(g,[&]{ return failed || (sketches[0].size()<5 && sketches[1].size()<5); });
            if (failed) return c;
            closing=false;
            c.offered=!lanes.empty() && lanes.front()->pos==pos;
            if (c.offered) c.proposed=lanes.front()->id;
            c.hit=c.offered && c.proposed==id;
            if (c.hit) {
                current=lanes.front();
                lanes.pop_front();
                current->paced=false; // a rejection is rarer than a stall
                if (spare) {
                    spare->dead=true;
                    for (int d=0;d<span;++d) push(d,Act::Drop,spare);
                    spare.reset();
                }
                spare.swap(heir); // its parent is the token just drawn
            } else {
                ++epoch;
                if (current && !current->certified) current->dead=true;
                Ref side;
                if (spare && spare->id==id && spare->pos==pos) side.swap(spare); // out of reach of kill()
                kill();
                c.side=bool(side);
                const int depth=side ? span : 0;
                if (side) {
                    c.origin=side->origin;
                    ++side_depth[side->issued.load()];
                }
                for (int d=0;d<4;++d) push(d,d<depth ? Act::Take : Act::Flush,side);
                if (side) {
                    current=side;
                    for (int d=depth;d<4;++d) push(d,Act::Run,side);
                    const int child=side->child;
                    if (child>=0) {
                        auto path=prefix;
                        lookup.push(path,id);
                        lanes.push_back(launch(child,pos+1,path));
                        ++taken;
                    }
                } else current=launch(id,pos,prefix);
            }
            Sketch s;
            s.id=id; s.pos=pos; s.epoch=epoch; s.serial=++serial; s.born=Clock::now();
            // Redraw may reuse pos while an H2D reader of the rejected
            // sketch is still live. Give each submission its own slot.
            static_assert(chain_slots>6);
            std::copy_n(last,width,hidden+size_t(s.serial%slots)*width);
            s.lane=current; s.path=prefix; s.recovered=c.side;
            lookup.push(s.path,id);
            Sketch copy;
            copy.pos=pos; copy.serial=serial;
            s.task=c.hit ? Task::Extend : Task::Fresh;
            if (c.hit) { ++extending; ++rowing; }
            sketches[c.hit ? near_draft : far_draft].push_back(s);
            sketches[c.hit ? far_draft : near_draft].push_back(copy);
        }
        changed.notify_all();
        return c;
    }
    void certify() {
        {
            std::lock_guard<std::mutex> g(lock);
            for (int d=0;d<4;++d) push(d,Act::Commit);
            current->certified=true;
            current->paced=false; // until now a rejection could still abandon it
        }
        changed.notify_all();
    }
    // Wait until the head may be queued without parking behind a long gate.
    // False: a worker failed; stop() rethrows its error.
    bool approach(bool hit) {
        const auto& lane=*current;
        const auto from=Clock::now();
        while (lane.issued.load()<4) {
            if (failed) return false;
            nap(5);
        }
        if (hit) starved_ms+=std::chrono::duration<double,std::milli>(Clock::now()-from).count();
        // See Baton::quiet: draft picks may share the hardware queues of the
        // head. Only the real row is urgent; a fourth lane can wait for S3.
        const auto& busy=rowing;
        while (hit ? busy.load()>0 && !reached(landed[lane.slot][3]) : !reached(landed[lane.slot][2])) {
            if (failed) return false;
            nap(10);
        }
        if (!hit) closing=true;
        return true;
    }
    int proposal(bool hit) {
        std::unique_lock<std::mutex> g(lock);
        {
            // Demand exactly the available draft generation, not all the
            // speculative compute. Each sketch writes a real row before
            // producing any tentative children. Its peer pull can overlap.
            const int k=hit ? near_draft : far_draft;
            if (drawing[k] || !sketches[k].empty()) {
                const auto t=Clock::now();
                await(g,[&]{ return failed || (!drawing[k] && sketches[k].empty()); });
                ballot_ms[k]+=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
                ++ballots[k];
            }
        }
        return lanes.empty() ? -1 : lanes.front()->id;
    }
    // Drop every uncommitted lane and hand all four stages, and the complete
    // GPU 0 MTP cache, back to the ordinary path. n tokens are committed.
    void stop(int n) {
        std::exception_ptr error;
        {
            std::unique_lock<std::mutex> g(lock);
            if (!live) return;
            ++epoch;
            kill();
            if (current && !current->certified) current->dead=true;
            for (int d=0;d<4;++d) push(d,Act::Flush);
            changed.notify_all();
            await(g,[&]{ return idle(); }); // includes every row still owed to GPU 0
            current.reset();
            error=std::exchange(failure,nullptr);
        }
        int before=0;
        HIP_OK(hipGetDevice(&before));
        for (auto& stage:stages) {
            stage->select();
            HIP_OK(hipStreamSynchronize(stage->stream));
        }
        stages[0]->select();
        HIP_OK(hipStreamSynchronize(draft.stream));
        stages[3]->select();
        HIP_OK(hipStreamSynchronize(strand.stream));
        for (auto& stage:stages) stage->flush_spec(); // also after a failure
        for (int d=0;d<4;++d) forget_sides(d);
        for (auto& t:tag) t=-1;
        // The row of an uncommitted token is not part of the prefix.
        mirrored=error ? 0 : n-1;
        extending=rowing=0;
        closing=false;
        failed=false;
        {
            std::lock_guard<std::mutex> g(lock);
            draft.draft_head->helix_pick=false;
            live=false;
        }
        HIP_OK(hipSetDevice(before));
        if (error) std::rethrow_exception(error);
    }
    // A rewind or RAM restore can replace rows of GPU 0. Only while stopped.
    void forget() { mirrored=0; }
};
