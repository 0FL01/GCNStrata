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
inline constexpr char helix_burst[]="helix burst visits=", helix_deep[]=" alternates=", helix_yields[]=" yields=", helix_bypass[]=" early_ballots=";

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
    // With two visits, B can start in ~1 ms. The full 131K far pick
    // used to fit under a 2 ms S0. Only reduce the *draft* dictionary,
    // using the existing C64 lexical partition without another GPU3 copy.
    const bool brisk=[] {
        const char* p=std::getenv("NEMO_D19_BRISK");
        return p && std::string_view(p)=="1";
    }();
    QBlock* encoded;
    float *h,*e,*scores;
    float *root; // head input after the last real step, for a second branch
    Best* picks;
    float* pinned=nullptr;
    Best* best=nullptr;
    QBlock* rows=nullptr;

    static Stage& chosen(Stage& s) { s.select(); return s; }
    Strand(Model& model,int capacity,Stage& stage,const SplitHead& split,const DraftHead& draft):
        owner(chosen(stage)),target(split),head(draft),layer(model,helix_mtp,capacity,stage.scratch),mtp(layer),
        table(static_cast<const QBlock*>(model.data(helix_embed))),stream(draft.part[3].stream) {
        if (stage.device!=3 || !split.joined2.q || !split.joined3.q || draft.mini_ids.empty() || draft.joined_lex.size()!=size_t(2*half))
            throw std::runtime_error(helix_bad_head);
        encoded=static_cast<QBlock*>(layer.reserve(blocks*sizeof(QBlock)));
        h=layer.alloc(width); e=layer.alloc(width);
        root=layer.alloc(width);
        scores=layer.alloc(2*half);
        picks=static_cast<Best*>(layer.reserve(2*stride*sizeof(Best)));
        constexpr size_t row=blocks*sizeof(QBlock), batch=2048;
        const auto& ids=brisk ? head.mini_ids : head.joined_lex;
        const size_t count=brisk ? DraftHead::small : half,bytes=count*row;
        if (ids.size()!=2*count) throw std::logic_error(helix_bad_head);
        const auto* raw=static_cast<const unsigned char*>(model.data(helix_output));
        auto temp=std::make_unique<unsigned char[]>(batch*row);
        auto* w=static_cast<unsigned char*>(layer.reserve(bytes));
        for (size_t i=0;i<count;i+=batch) {
            for (size_t j=0;j<batch;++j)
                std::memcpy(temp.get()+j*row,raw+size_t(ids[i+j])*row,row);
            HIP_OK(hipMemcpy(w+i*row,temp.get(),batch*row,hipMemcpyHostToDevice));
        }
        repack_plane(w,bytes,width,count);
        const auto* q=reinterpret_cast<const plane_detail::Pair*>(w);
        local=lex_detail::View{q,plane_detail::scale_tail(q,count,width/8),nullptr};
        const size_t voted=axis::mode() ? 2*half/topk_detail::tile*topk_detail::keep : 0;
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),(4+voted)*sizeof(Best)+2*row,hipHostMallocPortable));
        best=reinterpret_cast<Best*>(pinned);
        rows=reinterpret_cast<QBlock*>(best+4);
        if (voted) {
            static_assert(row%alignof(Best)==0);
            receipts=reinterpret_cast<Best*>(rows+2*blocks);
            shortlisted=static_cast<Best*>(layer.reserve(voted*sizeof(Best)));
        }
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
    // From the last chained state, or again from the last real step. The row
    // at pos is speculative either way; the next real step overwrites it.
    void chain(int id,int pos,bool fork=false) {
        HIP_OK(hipMemcpyAsync(h,fork?root:mtp.x,width*sizeof(float),hipMemcpyDeviceToDevice,stream));
        embed(id,1);
        mtp.step(h,e,pos,true,stream);
        HIP_OK(hipGetLastError());
    }
    // The complete lexical half on one GPU, in the shard order and with the
    // tie policy of DraftHead::project_joined. Drains the stream.
    // u: the uniform which will draw this token (NEMO_D19_AXIS), or negative.
    // fresh: mtp.x follows a real hidden row, not a chained estimate.
    int pick(bool pair,int& runner,float& gap,double u=-1,bool fresh=false) {
        last=axis::Ballot();
        if (brisk) return ballot<DraftHead::small>(pair,runner,gap,head.mini_ids.data(),u,fresh);
        return ballot<half>(pair,runner,gap,head.joined_lex.data(),u,fresh);
    }
    axis::Ballot last;
    Best *shortlisted=nullptr, *receipts=nullptr;
    // False: a special tile, or nothing to ask. The scores are untouched.
    template<int N> bool consult(const int* ids,double u,bool fresh) {
        constexpr int tile=topk_detail::tile, keep=topk_detail::keep, count=N/tile*keep;
        static_assert(N%(4*tile)==0);
        if (u<0 || !receipts) return false;
        for (int i=0;i<2;++i) {
            topk_detail::shortlist<keep,false><<<N/(4*tile),256,0,stream>>>(scores+i*N,shortlisted+i*count,i*N);
            HIP_OK(hipGetLastError());
        }
        HIP_OK(hipMemcpyAsync(receipts,shortlisted,2*count*sizeof(Best),hipMemcpyDeviceToHost,stream));
        HIP_OK(hipStreamSynchronize(stream));
        Best items[2*count];
        const int n=axis::roster<keep>(receipts,2*count,ids,items);
        if (n>0) last=axis::elect(items,n,u,fresh);
        return n>0;
    }
    template<int N> int ballot(bool pair,int& runner,float& gap,const int* ids,double u,bool fresh) {
        const auto* x=reinterpret_cast<const plane_detail::Inputs*>(mtp.x);
        local.run(mtp.x,scores,N,stream);
        if constexpr (N==half)
            lex_detail::joined<true><<<half/16,256,0,stream>>>(target.joined3,target.joined2,x,scores+half);
        else head.mini[1].run(mtp.x,scores+N,N,stream);
        HIP_OK(hipGetLastError());
        if (consult<N>(ids,u,fresh)) return last.pick(runner,gap);
        for (int i=0;i<2;++i) {
            float* y=scores+i*N;
            Best* part=picks+i*stride;
            Best* result=part+N/256;
            top_detail::reduce<<<N/1024,256,0,stream>>>(y,part);
            if (pair) top_detail::finish_pair<N><<<1,64,0,stream>>>(y,part,result);
            else top_detail::finish<N><<<1,64,0,stream>>>(part,result);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(best+2*i,result,(pair?2:1)*sizeof(Best),hipMemcpyDeviceToHost,stream));
        }
        HIP_OK(hipStreamSynchronize(stream));
        return lexical::merge<2>(best,N,ids,pair,runner,gap);
    }
};

// Supply the pipeline:
//   - three lanes: two gave (draft + four stages)/3 per hit at best;
//   - exact fallback draws, foreign tokens and rejected draws stay inside;
//   - the cold certificate leaves GPU 3 (ColdHead::relocate);
//   - the runner-up goes before the third lane on eligible restarts, and its
//     own child is drafted before the draw, so a recovery starts supplied.
struct Helix {
    using Clock=std::chrono::steady_clock;
    using Stages=StageList;
    // A certified target projection drains every older stage issue through
    // its slot. At most (root, B, C, D, runner) from each of three
    // generations can overlap before the next fence: the previous draw,
    // a provisional miss and its single cold redraw. A dead lane may have
    // passed the dead check and *not yet read its host edge*. Keep its
    // event and edge out of circulation, even on a delayed worker.
    static constexpr int slots=16;
    static constexpr int most=3;   // lanes behind the drawn token
    static constexpr int first_text=1000;
    static constexpr float margin=4.f; // draft gap which still buys an alternate
    static constexpr int near_draft=0, far_draft=1;
    // NEMO_D19_BURST visits each GPU twice (burst.hpp). All per-stage state
    // below is per visit; stages[d]->device names the GPU.
    static constexpr int cap=architecture::lap_visits;
    // Visits which an alternate crosses before the draw. Each needs a trial
    // bank next to committed, drawn and three proposals.
    static int alternates() {
        if (burst_mode()) return burst_mode()==1 ? cap : 1;
        // Four-stage discriminator: give the spare two full stages when
        // the first three slots are contended. The original issue order
        // barely reaches S1 before the provisional draw on this layout.
        const char* p=std::getenv("NEMO_D19_CROWN");
        return p && std::string_view(p)=="1" ? 2 : 1;
    }
    static int banks(int d) { return d<alternates() ? most+3 : most+2; }
    // A hit can substitute a spare for the final successor. It does not
    // increase the number of jobs per generation.
    // Publish a deterministic depth after each sketch, independently
    // of whether stage 2 finishes before the last MTP projection.
    std::array<double,2> ballot_ms{};
    std::array<long,2> ballots{};
    struct Lane {
        const int id,pos,slot;
        const engram::Context path;  // before id, as Stage::step consumes it
        bool strong=false; // immutable after enqueue; no alternate purchased for B
        bool successor=false; // immutable after queue publication
        const bool side;             // an alternate to the lane at this position
        std::atomic<int> issued{0};  // stages whose completion event is recorded
        std::atomic<int> child{-1};  // alternate only: the draft that follows it
        std::atomic<bool> dead{false}, paced{true}, certified{false};
        std::atomic<bool> chosen{false}; // drawn, maybe still provisional
        // Axle. See axle::Bias, set before publication; Spare is queued;
        // blocks which left a GPU; the hot head of this token has returned.
        int bias=axle::reserve;
        bool posted=false;
        std::atomic<int> retired{0};
        std::atomic<bool> judged{false};
        // Counters only. sprout: the ballot of child, written before it.
        axis::Ballot ballot, sprout;
        Lane(int token,int position,int row,const engram::Context& before,bool alternate=false):
            id(token),pos(position),slot(row),path(before),side(alternate) {}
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
        Clock::time_point born;
        Ref lane;
        engram::Context path{};
        axis::Draws draws{};
    };
    struct Choice { bool offered=false, hit=false, side=false; int proposed=-1; axis::Ballot ballot{}; };

    Stages& stages;
    const int S;    // stage visits: 4, or 8 under burst
    const int deep; // of which an alternate crosses the first deep
    Lookahead& draft;
    const engram::Lookup& lookup;
    Strand strand;
    const int capacity;
    static constexpr int ahead=most;
    bool gate[cap]={}, marking[cap][3]={};
    float *edges=nullptr, *hidden=nullptr, *relays=nullptr, *staging=nullptr;
    hipEvent_t landed[slots][cap]={}, mark[cap][3]={};
    // KV rows of one position: [primary | alternate]. Lanes issued
    // after the alternate still descend from the primary, so its rows are
    // back in the cache before any other pass; Take installs the others.
    std::vector<float*> shadows[cap];
    long retired_take[cap]={};
    int saved[cap]={-1,-1,-1,-1,-1,-1,-1,-1}; // written only by this visit's thread or at rest
    static_assert(cap==8);

    // Burst: the rank of the pass a visit is about to issue or is issuing.
    static constexpr long nobody=LONG_MAX;
    std::array<std::atomic<long>,cap> wants;
    std::atomic<long> yields{0};
    long frozen=0, bypass=0;
    // One restart hedge. Race it before C on uncertain first ballots,
    // otherwise let a nearly certain B provision C's second choice early.
    const bool crown=[] {
        const char* p=std::getenv("NEMO_D19_CROWN");
        return p && std::string_view(p)=="1";
    }();
    long first_race=0, ahead_race=0, ahead_live=0, ahead_wins=0;
    double ahead_cost=0;

    const int axled=axle::mode(); // one thread per GPU instead of per visit
    // Cyclic: two outstanding target blocks per physical stream, not per
    // visit or lane. Reuse the first visit's marks; neither twin runs paced().
    const bool cyclic=S==cap && !axled && [] {
        const char* p=std::getenv("NEMO_D19_CYCLIC");
        return p && std::string_view(p)=="1";
    }();
    struct Window {
        std::mutex issue;
        int next=0;
    } window[4];
    long late_edges[cap]={};

    std::mutex lock;
    std::condition_variable changed;
    std::deque<Job> jobs[cap];
    std::deque<Sketch> sketches[2];
    bool working[cap]={}, drawing[2]={};
    std::deque<Ref> lanes;       // proposals behind current, in position order
    Ref current, spare;
    bool live=false, quit=false;
    static_assert(slots>3*(most+2));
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
    long crossed=0, copied=0;
    void truncate(int n) { mirrored=std::min(mirrored,std::max(0,n-1)); }

    std::array<long,3> count{};  // hit, alternate, restart
    std::array<double,3> price{};
    std::array<long,4> depths{}; // hits by distance from the restart, 4 = more
    std::array<double,4> depth_price{};
    int depth=0;
    long fresh_drafts=0, children=0, taken=0, entries=0; // reported while idle
    double fresh_ms=0, starved_ms=0;
    std::atomic<long> cuts{0};
    long rejected=0;
    // Near worker writes checks/forks. Session samples issue progress only
    // for diagnostics, never to decide whether to take a branch.
    long checks=0, revisions=0, runners=0, wing_draws=0, wing_issued=0, wing_taken=0;
    axis::Draws coming;               // session thread: what the client sent ahead
    std::array<axis::Tally,2> tally{}; // [chained | fresh], same thread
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
    size_t stride() const { return size_t(S-1)*wide+width; }
    float* edge(int slot,int d) const { return edges+size_t(slot)*stride()+size_t(d)*wide; }

    Helix(Model& model,int limit,Stages& all,const SplitHead& split,const DraftHead& head,Lookahead& lookahead,
          const Baton& baton): stages(all),S(all.size()),deep(std::min(alternates(),S)),draft(lookahead),lookup(*all[0]->graft),
          strand(model,limit,*all[3],split,head),capacity(limit) {
        for (auto& t:tag) t=-1;
        // Edges and rows are read by another GPU behind an event.
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&edges),slots*stride()*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&relays),size_t(relay_rows)*relay_words*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&hidden),size_t(slots)*width*sizeof(float),hipHostMallocPortable));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&staging),stage_words*sizeof(float),hipHostMallocPortable));
        for (auto& w:wants) w=nobody;
        for (int d=0;d<S;++d) {
            stages[d]->select();
            // System fence on completion: it publishes the edge.
            for (auto& slot:landed) HIP_OK(hipEventCreateWithFlags(&slot[d],hipEventDisableTiming));
            for (auto& e:mark[d]) HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableTiming|hipEventDisableSystemFence));
            // A waiting stage must not hold a queue used by a draft or a head.
            const int gpu=stages[d]->device;
            gate[d]=gpu && baton.gate[gpu] && baton.shard[gpu];
        }
        for (int d=0;d<deep;++d) {
            auto& stage=*stages[d];
            stage.select();
            for (auto& b:stage.blocks) if (b->dsa)
                shadows[d].push_back(stage.global.alloc(2*(b->l.caches.front().count+dsa_detail::index_stride)));
        }
        size_t free=0,total=0;
        stages[3]->select();
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<helix_gates<<gate[1]<<gate[2]<<gate[3]<<helix_span<<capacity<<helix_free<<(free>>20);
        stages[1]->select();
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<helix_free1<<(free>>20)<<std::endl;
        if (axled) axle_open();
        try {
            if (axled) for (int g=0;g<4;++g) threads.emplace_back([this,g]{ axle_loop(g); });
            else for (int d=0;d<S;++d) threads.emplace_back([this,d]{ stage_loop(d); });
            for (int k=0;k<2;++k) threads.emplace_back([this,k]{ draft_loop(k); });
        } catch (...) { join(); throw; }
    }
    Helix(const Helix&)=delete;
    ~Helix() {
        join();
        for (int d=0;d<S;++d) {
            (void)hipSetDevice(stages[d]->device);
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
        if (S>4 || strand.brisk) std::cerr<<"helix brisk="<<int(strand.brisk)<<" "<<helix_burst<<S<<helix_deep<<deep<<helix_yields<<yields.load()<<helix_bypass<<bypass<<std::endl;
        if (crown) std::cerr<<"helix crown early="<<first_race<<" bought="<<ahead_race
                         <<" reached="<<ahead_live<<" chosen="<<ahead_wins
                         <<" ms="<<ahead_cost/std::max(1l,ahead_wins)<<std::endl;
        if (axled) axle_report();
        if (axis::mode()) for (int f=1;f>=0;--f) {
            const auto& t=tally[f];
            std::cerr<<(f ? nemo_axis_fresh : nemo_axis_chained)<<t.n<<nemo_axis_switched<<t.switched
                     <<nemo_axis_plain<<t.plain<<helix_colon<<t.plain2<<nemo_axis_vote<<t.vote<<helix_colon<<t.vote2<<std::endl;
        }
        if (cyclic) {
            std::cerr<<"helix cyclic=1 pending_edges_by_visit=";
            for (int d=1;d<S;++d) std::cerr<<(d==1 ? "" : ",")<<late_edges[d];
            std::cerr<<std::endl;
        }
        std::cerr<<"helix wing checks="<<checks<<" revisions="<<revisions<<" runners="<<runners
                           <<" draws="<<wing_draws<<" S0_issued="<<wing_issued<<" taken="<<wing_taken<<std::endl;
        std::cerr<<"helix crossed="<<crossed<<" copied="<<copied<<std::endl;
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
    }
    void reset_counts() {
        yields=0; bypass=0; first_race=ahead_race=ahead_live=ahead_wins=0; ahead_cost=0;
        tally={};
        checks=revisions=runners=wing_draws=wing_issued=wing_taken=0;
        ballot_ms.fill(0); ballots.fill(0);
        count.fill(0); price.fill(0); depths.fill(0); depth_price.fill(0);
        cuts=0; rejected=0; depth=0;
        if (axled) axle_reset();
        fresh_drafts=children=taken=entries=0;
        for (auto& r:retired_take) r=0;
        for (auto& n:late_edges) n=0;
        fresh_ms=starved_ms=0;
    }
    void account(const Choice& choice,double ms) {
        const int kind=choice.hit ? 0 : choice.side ? 1 : 2;
        ++count[kind];
        price[kind]+=ms;
        if (choice.side && current->successor) { ++ahead_wins; ahead_cost+=ms; }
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
        if (spare) spare->dead=true;
        spare.reset();
    }
    Ref launch(int id,int pos,const engram::Context& path) {
        auto lane=std::make_shared<Lane>(id,pos,take_slot(),path);
        for (int d=0;d<S;++d) push(d,Act::Run,lane);
        return lane;
    }
    bool idle() const {
        for (int d=0;d<S;++d) if (working[d] || !jobs[d].empty()) return false;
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
            saved[d]=-1;
            break;
        case Act::Drop: // the primary won: its KV rows are already in place
            for (auto& b:stage.blocks) if (b->gdp) b->gdp->trial=-1;
            saved[d]=-1;
            break;
        case Act::Take: // the alternate won: its bank is now the oldest lane
            // The provisional choice can be rejected *while* S0 is
            // preparing the alternate. Its paced Spare then cuts early or
            // never starts. The failure path queued Flush for this very
            // lane and killed all its descendants, so nobody can use it.
            if (job.lane->dead) {
                ++retired_take[d];
                stage.flush_spec();
                saved[d]=-1;
                break;
            }
            if (saved[d]!=job.lane->pos) throw std::logic_error(helix_no_side);
            for (auto& b:stage.blocks) if (b->gdp) {
                auto& g=*b->gdp;
                if (g.trial<0) throw std::logic_error(helix_no_side);
                g.spec.clear();
                g.spec.push_back(g.trial);
                g.trial=-1;
            }
            shadow(d,saved[d],true,false);
            saved[d]=-1;
            break;
        }
    }
    // One GPU, two visits (burst). Both issue whole blocks to one stream. Rank
    // them by the use of the result: the drawn lane, then its successors in
    // order, an alternate behind the successor of the lane it competes with.
    static long rank(const Lane& lane) {
        return 2L*lane.pos+(lane.side && !lane.chosen ? lane.bias : 0);
    }
    // Contiguous: a verified lane owns its GPU and may be queued whole. Burst
    // paces it too. Its next GPU is held for it from the moment it is issued,
    // and a segment queued a millisecond ahead would idle that GPU.
    bool loose(const Lane& lane) const { return S==4 && !lane.paced; }
    // Between two blocks, let an older lane pass. Not before the last block:
    // finishing costs the older lane less than parking costs this one. Waits
    // only on strictly lower ranks, so two visits never wait on each other.
    bool yield(int d,const Lane& lane,int k) {
        if (S==4 || k+1>=int(stages[d]->blocks.size())) return true;
        const auto& other=wants[(d+4)%S];
        bool held=false;
        for (;;) {
            const long mine=rank(lane);
            wants[d]=mine;
            if (other.load()>=mine) break;
            if (lane.dead || failed) return false;
            held=true;
            nap(5);
        }
        if (held) ++yields;
        return true;
    }
    // A credit covers one Stage::step issue unit (including the entire Lite
    // tail). Hold admission through its launch, not its execution. The next
    // callback closes the previous unit before asking for another; the final
    // one includes edge publication. A cut has no unrecorded launch. Never
    // hold this lock while awaiting an edge, a credit, or the other visit.
    using Ticket=std::unique_lock<std::mutex>;
    void submitted(int d,Ticket& ticket) {
        if (!ticket.owns_lock()) return;
        const int gpu=d%4;
        auto& next=window[gpu].next;
        HIP_OK(hipEventRecord(mark[gpu][next],stages[d]->stream));
        marking[gpu][next]=true;
        next^=1;
        ticket.unlock();
    }
    bool admit(int d,Lane& lane,Ticket& ticket) {
        submitted(d,ticket);
        const int gpu=d%4;
        auto& w=window[gpu];
        bool held=false;
        while (!lane.dead && !failed) {
            const long mine=rank(lane);
            wants[d]=mine;
            ticket=Ticket(w.issue);
            if (lane.dead || failed) {
                ticket.unlock();
                return false;
            }
            if (wants[d^4].load()<mine) held=true;
            else {
                // The next slot is the older completion. Keep the queue
                // across lane boundaries, including abandoned passes.
                const int k=w.next;
                if (!marking[gpu][k] || reached(mark[gpu][k])) {
                    if (held) ++yields;
                    return true;
                }
            }
            ticket.unlock();
            nap(5);
        }
        return false;
    }
    void run(int d,Lane& lane,bool side) {
        auto& stage=*stages[d];
        struct Claim { std::atomic<long>& w; ~Claim() { w=nobody; } } claim{wants[d]};
        if (d) {
            while (lane.issued.load()<d) {
                if (lane.dead || failed) return;
                nap(5);
            }
            if (lane.dead) return; // a Flush always follows a dead lane
            // Cyclic publishes no rank and queues nothing until the producer's
            // system-fenced edge has landed. Even a drawn lane cannot park
            // the twin's stream behind an unfinished producer.
            if (!cyclic) wants[d]=rank(lane);
            const auto before=landed[lane.slot][d-1];
            if (!cyclic && gate[d] && (S==4 || lane.chosen)) HIP_OK(hipStreamWaitEvent(stage.stream,before,0));
            else if (!reached(before)) {
                if (cyclic) ++late_edges[d];
                do {
                    if (lane.dead || failed) return;
                    nap(5);
                } while (!reached(before));
            }
        } else if (lane.dead) return;
        wants[d]=rank(lane);
        if (side) {
            shadow(d,lane.pos,false,true);
            if (lane.successor) {
                // FIFO: Commit(A), Run(B), Run(C), Spare(C'), ..., Commit(B).
                // B has not been committed yet. Use its speculative state and
                // leave C in place until the choice between C and C' is made.
                for (auto& b:stage.blocks) if (b->gdp) {
                    auto& g=*b->gdp;
                    if (g.trial!=-1 || g.spec.empty()) throw std::logic_error(helix_no_side);
                    g.trial=g.ring_free();
                    g.ring_open(g.spec.front(),g.trial);
                }
            } else stage.attempt();
        } else stage.speculate();
        auto path=lane.path;
        Ticket ticket;
        const std::function<bool(int)> pace=[&](int k) {
            return cyclic ? admit(d,lane,ticket) : paced(d,lane,k);
        };
        const int done=stage.step(&lane.id,lane.pos,1,d?edge(lane.slot,d-1):nullptr,edge(lane.slot,d),true,0,nullptr,
                                  d?nullptr:&path,landed[lane.slot][d],loose(lane)?nullptr:&pace);
        submitted(d,ticket);
        stage.settle();
        if (side) {
            if (done>=0) {
                shadow(d,lane.pos,true,true);
                saved[d]=lane.pos;
            }
            shadow(d,lane.pos,false,false); // also after an abandoned pass
        }
        if (done<0) { ++cuts; return; }
        lane.issued=d+1;
    }
    // Blocks which may wait on the GPU behind the running one. Enough to hide
    // the host, few enough to abandon. Stage 0 delays a replacement token and
    // stage 3 its drafts; 1 and 2 have a stage time of slack after a miss.
    // Under burst every GPU soon serves an older lane.
    int backlog(int d) const {
        if (!d) return closing ? 0 : 1;
        return S>4 || d==3 ? 1 : 2;
    }
    bool paced(int d,Lane& lane,int k) {
        if (lane.dead) return false;
        if (loose(lane)) return true;
        if (!yield(d,lane,k)) return false;
        // The last mark of a prior (possibly cut) lane can still be
        // pending. Each stage has one issuing thread. Do not re-record
        // an event until its previous generation has retired.
        auto& pending=marking[d][k%3];
        while (pending && !reached(mark[d][k%3])) {
            if (lane.dead || failed) return false;
            if (loose(lane)) return true;
            nap(5);
        }
        HIP_OK(hipEventRecord(mark[d][k%3],stages[d]->stream));
        pending=true;
        const int behind=k-backlog(d);
        if (behind>=0) while (!reached(mark[d][behind%3])) {
            if (lane.dead || failed) return false;
            if (loose(lane)) break;
            nap(5);
        }
        return true;
    }
    // All on the stage stream: ordered with the passes around it.
    void shadow(int d,int pos,bool alternate,bool save) {
        auto& stage=*stages[d];
        int i=0;
        for (auto& b:stage.blocks) if (b->dsa) {
            const size_t kv=b->l.caches.front().count, index=dsa_detail::index_stride;
            float* store=shadows[d].at(i++)+(alternate ? kv+index : 0);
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
        copied+=hi-mirrored; mirrored=hi;
    }
    // False: the prefix this proposal was drafted for is gone or complete.
    bool offer(long when,int id,int pos,const engram::Context& path,bool strong=false,
               const axis::Ballot* ballot=nullptr) {
        {
            std::lock_guard<std::mutex> g(lock);
            if (when!=epoch || quit || !current || int(lanes.size())>=ahead || pos+2>=capacity) return false;
            const int tail=lanes.empty() ? current->pos : lanes.back()->pos;
            if (pos!=tail+1) return false;
            lanes.push_back(launch(id,pos,path));
            lanes.back()->strong=strong;
            if (ballot) lanes.back()->ballot=*ballot;
        }
        changed.notify_all();
        return true;
    }
    // Lowest priority on GPU 0. It reads the committed bank, so the commit of
    // its parent must already be queued. Null: no longer wanted.
    Ref offer_side(const Sketch& s,int id,bool heir=false,axle::Bias bias=axle::reserve) {
        // Extend can leave its last job for certify() instead of waiting
        // for the verdict. Fresh still needs the branch for its child.
        // Axle finds the parent bank by position, certified or not.
        while (!axled && s.task==Task::Fresh && !s.lane->certified) {
            if (s.epoch!=epoch || failed) return nullptr;
            nap(10);
        }
        Ref side;
        {
            std::lock_guard<std::mutex> g(lock);
            if (s.epoch!=epoch || quit || current!=s.lane || spare || lanes.empty()) return nullptr;
            const auto& base=heir ? *lanes.at(1) : *lanes.front();
            side=spare=std::make_shared<Lane>(id,base.pos,take_slot(),base.path,true);
            side->successor=heir;
            if (axled) side->bias=bias;
            side->posted=axled || s.lane->certified;
            if (side->posted) for (int d=0;d<deep;++d) push(d,Act::Spare,spare);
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
        int runner=-1,unused=-1,seeded=-1;
        float gap=0,none=0;
        bool revision=false;
        int b=strand.pick(true,runner,gap,s.draws.at(s.pos+1),true); // fences the real row too
        publish(s);
        {
            std::lock_guard<std::mutex> g(lock);
            if (s.epoch==epoch && !lanes.empty() && lanes.front()->pos==s.pos+1) seeded=lanes.front()->id;
        }
        if (seeded>=0) {
            // A recovered alternate brought its own child. Keep that lane; if
            // the real hidden row disagrees, its draft is the best alternate.
            if (b!=seeded) { runner=b; gap=0; revision=true; }
            b=seeded;
        } else {
            if (!offer(s.epoch,b,s.pos+1,s.path,axled==3 && gap>=margin,&strand.last)) return;
            ++fresh_drafts;
            fresh_ms+=std::chrono::duration<double,std::milli>(Clock::now()-s.born).count();
        }
        const bool buys=runner>=first_text && gap<margin;
        Ref side;
        const bool early=(crown || axled) && buys && gap<1.f;
        if (early) {
            side=offer_side(s,runner,false,axle::appraise(revision,gap));
            if (side) ++first_race;
        }
        int c=-1, other=-1;
        float cgap=0;
        auto path=s.path;
        if (b>=first_text) {
            strand.chain(b,s.pos);
            c=strand.pick(crown && !buys,other,cgap,s.draws.at(s.pos+2));
            lookup.push(path,b);
            if (!offer(s.epoch,c,s.pos+2,path,false,&strand.last)) return;
        }
        // Cover the alternate before extending to a third lane.
        if (buys && !early) side=offer_side(s,runner,false,axle::appraise(revision,gap));
        if (crown && !buys && c>=first_text && other>=first_text && cgap<margin) {
            if (offer_side(s,other,true,axle::appraise(false,cgap))) ++ahead_race;
        }
        if (c>=first_text && !late(s)) {
            strand.chain(c,s.pos+1);
            const int d=strand.pick(false,unused,none,s.draws.at(s.pos+3));
            lookup.push(path,c);
            (void)offer(s.epoch,d,s.pos+3,path,false,&strand.last);
        }
        if (side && !late(s)) {
            strand.chain(runner,s.pos,true);
            const int child=strand.pick(false,unused,none,s.draws.at(s.pos+2));
            side->sprout=strand.last; // before child publishes it
            side->child=child;
            ++children;
        }
    }
    // Project the GPU 0 MTP for the token at target, whose uniform s may
    // carry. Only this worker uses the compact head while Helix is live.
    int near_pick(int pos,int target,const Sketch& s) {
        auto& head=*draft.draft_head;
        struct Known { DraftHead& h; ~Known() { h.coupled=-1; } } known{head};
        head.coupled=s.draws.at(target);
        head.real_row=target==s.pos+1;
        return draft.pick(pos);
    }
    // Hit: GPU 3 is busy with the next result, GPU 0 is not.
    void extend(const Sketch& s) {
        draft.step(hidden+size_t(s.serial%slots)*width,s.id,s.pos-1);
        relay_row(near_draft,s,true);
        // A miss on the next draw needs this row on GPU 3 at once.
        HIP_OK(hipStreamSynchronize(draft.stream));
        publish(s);
        --rowing;
        std::vector<int> chain;
        {
            std::lock_guard<std::mutex> g(lock);
            // A later hit already queued a sketch with a real hidden row.
            if (s.epoch!=epoch || !current || current->pos!=s.pos || int(lanes.size())>=ahead) return;
            if (spare && spare->successor) return; // the Wing slot is already occupied
            for (auto& lane:lanes) chain.push_back(lane->id);
        }
        // B hit with C and D already in flight. Instead of chaining through
        // both to buy E, spend that slot on C' from B's real row. No second
        // projection on the fork path. Keep D: it can still win after C,
        // and the next Extend refills the shallower chain in that case.
        // Compare only if C belongs to the compact projection.
        auto& head=*draft.draft_head;
        if (chain.size()==2 && chain.front()>=first_text && lexical::competes(head.mini_ids,chain.front())) {
            ++checks;
            head.pair=true;
            const int fresh=near_pick(s.pos-1,s.pos+1,s);
            head.pair=false;
            const bool revision=fresh!=chain.front();
            const int alt=revision ? fresh : head.runner;
            if (alt>=first_text && (revision || head.gap<margin)) {
                // offer_side orders the trial after B's Commit; a rejected
                // B invalidates the epoch. No new lane or event budget.
                if (offer_side(s,alt,false,axle::appraise(revision,head.gap))) {
                    if (revision) ++revisions;
                    else ++runners;
                }
                return;
            }
        }
        // A hit can bypass the end of the chain only after its owner
        // has settled the Wing ballot. Before this point choose() can
        // retire current and silently discard the revision or its backup.
        if (S>4 && !chain.empty()) {
            std::lock_guard<std::mutex> g(lock);
            if (s.epoch!=epoch || current!=s.lane) return;
            frozen=s.serial;
            changed.notify_all();
        }
        static_assert(most<=4); // Lookahead keeps four unfenced chain rows
        auto path=s.path;
        int pos=s.pos;
        for (int id:chain) {
            if (id<first_text) return;
            draft.chain(id,pos++);
            lookup.push(path,id);
        }
        for (;;) {
            head.pair=false;
            const int id=near_pick(pos,pos+1,s);
            if (!offer(s.epoch,id,pos+1,path,false,&head.ballot) || id<first_text) return;
            // A hit may have freed a slot since this extension took its snapshot.
            if (S>4 && pos+1>=s.pos+ahead) return;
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
            crossed+=pos>=80000;
            c.offered=!lanes.empty() && lanes.front()->pos==pos;
            if (c.offered) c.proposed=lanes.front()->id;
            c.hit=c.offered && c.proposed==id;
            if (c.offered) c.ballot=lanes.front()->ballot;
            if (spare && depth>0 && spare->pos==pos) {
                if (spare->successor) ++ahead_live;
                ++wing_draws;
                wing_issued+=spare->issued.load()>0;
                wing_taken+=spare->id==id;
            }
            if (c.hit) {
                current=lanes.front();
                lanes.pop_front();
                current->paced=false; // a rejection is rarer than a stall
                if (spare && spare->pos==pos) {
                    spare->dead=true;
                    for (int d=0;d<deep;++d) push(d,Act::Drop,spare);
                    spare.reset();
                }
            } else {
                ++epoch;
                if (current && !current->certified) current->dead=true;
                Ref side;
                if (spare && spare->id==id && spare->pos==pos) side.swap(spare); // out of reach of kill()
                kill();
                c.side=bool(side);
                const int depth=side ? deep : 0;
                for (int d=0;d<S;++d) push(d,d<depth ? Act::Take : Act::Flush,side);
                if (side) {
                    current=side;
                    for (int d=depth;d<S;++d) push(d,Act::Run,side);
                    const int child=side->child;
                    if (child>=0) {
                        auto path=prefix;
                        lookup.push(path,id);
                        lanes.push_back(launch(child,pos+1,path));
                        lanes.back()->ballot=side->sprout;
                        ++taken;
                    }
                } else current=launch(id,pos,prefix);
            }
            current->chosen=true;
            Sketch s;
            s.id=id; s.pos=pos; s.epoch=epoch; s.serial=++serial; s.born=Clock::now();
            // Redraw may reuse pos while an H2D reader of the rejected
            // sketch is still live. Give each submission its own slot.
            static_assert(slots>6);
            std::copy_n(last,width,hidden+size_t(s.serial%slots)*width);
            s.lane=current; s.path=prefix;
            s.draws=coming;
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
            for (int d=0;d<S;++d) push(d,Act::Commit);
            // A Wing fork posted before the verdict is only a reservation.
            // choose() clears spare on a redraw; otherwise queue it exactly
            // once under the same lock as offer_side(), behind the Commit.
            if (spare && !spare->successor && !spare->posted) for (int d=0;d<deep;++d) push(d,Act::Spare,spare);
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
        while (lane.issued.load()<S) {
            if (failed) return false;
            nap(5);
        }
        if (hit) starved_ms+=std::chrono::duration<double,std::milli>(Clock::now()-from).count();
        // See Baton::quiet: draft picks may share the hardware queues of the
        // head. Only the real row is urgent; a fourth lane can wait for S3.
        const auto& busy=rowing;
        while (hit ? busy.load()>0 && !reached(landed[lane.slot][S-1]) : !reached(landed[lane.slot][S-2])) {
            if (failed) return false;
            nap(10);
        }
        if (!hit) closing=true;
        return true;
    }
    int proposal(bool hit) {
        std::unique_lock<std::mutex> g(lock);
        // Burst can verify a successor sooner than one sketch extends the
        // chain. Sketches only append, or reserve an alternate: the front is
        // final. A later choose keeps their order, epochs and rows.
        if (S>4 && hit && !failed && frozen==serial && !lanes.empty()) {
            ++bypass;
            return lanes.front()->id;
        }
        {
            // Demand exactly the available draft generation, not all the
            // speculative compute. Each sketch writes a real row before
            // producing any tentative children. Its peer pull can overlap.
            const int k=hit ? near_draft : far_draft;
            if (drawing[k] || !sketches[k].empty()) {
                const auto t=Clock::now();
                await(g,[&]{ return failed || (S>4 && hit && frozen==serial && !lanes.empty()) ||
                                    (!drawing[k] && sketches[k].empty()); });
                if (S>4 && hit && frozen==serial && drawing[k]) ++bypass;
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
            for (int d=0;d<S;++d) push(d,Act::Flush);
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
        for (auto& s:saved) s=-1;
        if (axled) axle_rest();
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
#include "axle_shaft.hpp"
};
