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

// Spine: one wave per original Q8 output row, same eight-product groups
// and final DPP tree as the streamed head. Draft scores only.
using SpinePanel=std::array<int,8>;
__global__ void spine_scores(const QBlock* rows,const float* x,float* scores) {
    const int lane=threadIdx.x;
    const QBlock* row=rows+blockIdx.x*(width/32);
    float acc=0;
#pragma unroll
    for (int k=lane;k<width/8;k+=64) {
        const auto& b=row[k/4];
        float dot=0;
#pragma unroll
        for (int j=0;j<8;++j) dot=fmaf(float(b.q[(k%4)*8+j]),x[8*k+j],dot);
        acc=fmaf(__half2float(b.d),dot,acc);
    }
    acc=plane_detail::reduce_first(acc);
    if (!lane) scores[blockIdx.x]=acc;
}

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
    Best* picks;
    float* pinned=nullptr;
    Best *best=nullptr,*waves=nullptr;
    QBlock* rows=nullptr;

    static Stage& chosen(Stage& s) { s.select(); return s; }
    Strand(Model& model,int capacity,Stage& stage,const SplitHead& split,const DraftHead& draft,bool spine):
        owner(chosen(stage)),target(split),head(draft),layer(model,helix_mtp,capacity,stage.scratch),mtp(layer),
        table(static_cast<const QBlock*>(model.data(helix_embed))),stream(draft.part[3].stream) {
        if (stage.device!=3 || !split.joined2.q || !split.joined3.q || draft.mini_ids.empty() || draft.joined_lex.size()!=size_t(2*half))
            throw std::runtime_error(helix_bad_head);
        encoded=static_cast<QBlock*>(layer.reserve(blocks*sizeof(QBlock)));
        h=layer.alloc(width); e=layer.alloc(width);
        root=layer.alloc(width);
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
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),(4+(spine ? 2*stride : 0))*sizeof(Best)+2*row,hipHostMallocPortable));
        best=reinterpret_cast<Best*>(pinned);
        rows=reinterpret_cast<QBlock*>(best+4);
        if (spine) waves=reinterpret_cast<Best*>(rows+2*blocks);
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
    int pick(bool pair,int& runner,float& gap,SpinePanel* panel=nullptr) {
        if (panel && (!pair || !waves)) throw std::logic_error(helix_bad_head);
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
            if (panel) HIP_OK(hipMemcpyAsync(waves+i*stride,part,stride*sizeof(Best),hipMemcpyDeviceToHost,stream));
            else HIP_OK(hipMemcpyAsync(best+2*i,result,(pair?2:1)*sizeof(Best),hipMemcpyDeviceToHost,stream));
        }
        HIP_OK(hipStreamSynchronize(stream));
        if (panel) for (int i=0;i<2;++i) std::copy_n(waves+i*stride+half/256,2,best+2*i);
        int winner=lexical::merge<2>(best,half,head.joined_lex.data(),pair,runner,gap);
        if (panel) {
            // Include the exact runner even if hidden in the winning wave.
            // Fill the rest from disjoint wave winners, never raw future logits.
            std::array<Best,2*(half/256)> pool;
            int n=0;
            for (int i=0;i<2;++i) for (int j=0;j<half/256;++j) {
                auto b=waves[i*stride+j];
                b.id=head.joined_lex.at(i*half+b.id);
                if (b.id!=winner && b.id!=runner) pool[n++]=b;
            }
            std::partial_sort(pool.begin(),pool.begin()+6,pool.begin()+n,[](Best a,Best b) {
                return a.score>b.score || (a.score==b.score && a.id<b.id);
            });
            (*panel)[0]=winner; (*panel)[1]=runner;
            for (int i=0;i<6;++i) (*panel)[i+2]=pool[i].id;
        }
        return winner;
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
    using Stages=std::array<std::unique_ptr<Stage>,4>;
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
    static constexpr int banks(int d) { return d<1 ? most+3 : most+2; }
    // A hit can substitute a spare for the final successor. It does not
    // increase the number of jobs per generation.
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
        bool posted=false,from_spine=false; // spare only, under lock
        Lane(int token,int position,int row,const engram::Context& before):
            id(token),pos(position),slot(row),path(before) {}
    };
    using Ref=std::shared_ptr<Lane>;
    // One FIFO per stage. Its thread is the only writer of that stage, so a
    // commit or flush lands between exactly the passes it separates.
    enum class Act { Run, Commit, Flush, Spare, Fork, Drop, Take };
    struct Job { Act act=Act::Flush; Ref lane; };
    // Every choice makes one real MTP row, pos-1, on one GPU (Fresh or
    // Extend) and copies it to the other (Pull). serial names that row: a
    // redrawn position makes it twice, and both queues keep the order.
    enum class Task { Fresh, Extend, Pull, Prime };
    struct Sketch {
        Task task=Task::Pull;
        int id=-1,pos=0;
        long epoch=0,serial=0;
        Clock::time_point born;
        Ref lane;
        hipEvent_t parent_done=nullptr;
        SpinePanel panel{};
        engram::Context path{};
    };
    struct Choice { bool offered=false, hit=false, side=false; int proposed=-1; };

    Stages& stages;
    Lookahead& draft;
    const engram::Lookup& lookup;
    const bool spine=[] {
        const char* p=std::getenv("NEMO_D19_SPINE");
        return p && p[0]=='1' && !p[1];
    }();
    const QBlock* output=nullptr;
    QBlock *panel_host=nullptr,*panel_gpu=nullptr;
    float* panel_scores=nullptr;
    struct Prime { long serial=0; int pos=0,id=-1,child=-1,alt=-1; bool revision=false; } prime;
    long primed=0,reused=0,early=0,spine_draws=0,spine_wins=0,spine_issued=0;
    Strand strand;
    const int capacity;
    static constexpr int ahead=most;
    bool gate[4]={}, marking[4][3]={};
    float *edges=nullptr, *hidden=nullptr, *relays=nullptr, *staging=nullptr;
    hipEvent_t landed[slots][4]={}, mark[4][3]={};
    // Stage-0 KV rows of one position: [primary | alternate]. Lanes issued
    // after the alternate still descend from the primary, so its rows are
    // back in the cache before any other pass; Take installs the others.
    std::vector<float*> shadows[2];
    long retired_take[4]={};
    int saved[4]={-1,-1,-1,-1}; // written only by this GPU thread or at rest

    std::mutex lock;
    std::condition_variable changed;
    std::deque<Job> jobs[4];
    std::deque<Sketch> sketches[2];
    bool working[4]={}, drawing[2]={};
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
          strand(model,limit,*all[3],split,head,spine),capacity(limit) {
        for (auto& t:tag) t=-1;
        if (spine) {
            stages[0]->select();
            output=static_cast<const QBlock*>(model.data(helix_output));
            constexpr size_t bytes=8*Strand::blocks*sizeof(QBlock);
            panel_gpu=static_cast<QBlock*>(draft.layer.reserve(bytes));
            HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&panel_host),bytes+8*sizeof(float),hipHostMallocPortable));
            panel_scores=reinterpret_cast<float*>(panel_host+8*Strand::blocks);
        }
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
            for (auto& slot:landed) HIP_OK(hipEventCreateWithFlags(&slot[d],hipEventDisableTiming));
            for (auto& e:mark[d]) HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableTiming|hipEventDisableSystemFence));
            // A waiting stage must not hold a queue used by a draft or a head.
            gate[d]=d && baton.gate[d] && baton.shard[d];
        }
        for (int d=0;d<1;++d) {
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
        if (panel_host) (void)hipHostFree(panel_host);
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
        if (spine) std::cerr<<"helix spine primed="<<primed<<" reused="<<reused<<" before_cert="<<early
                            <<" draws="<<spine_draws<<" taken="<<spine_wins<<" taken_issued="<<spine_issued<<std::endl;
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
        primed=reused=early=spine_draws=spine_wins=spine_issued=0;
        checks=revisions=runners=wing_draws=wing_issued=wing_taken=0;
        ballot_ms.fill(0); ballots.fill(0);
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
        case Act::Fork: run(d,*job.lane,true,true); break;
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
    void run(int d,Lane& lane,bool side,bool fork=false) {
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
            shadow(d,lane.pos,false,true);
            if (!fork) stage.attempt(); // reads the committed bank, not the newest lane
            else for (auto& b:stage.blocks) if (b->gdp) {
                // B has won provisionally. Drop of the older trial and all
                // descendants precede us; Commit(B) or Flush follows us.
                auto& g=*b->gdp;
                if (g.trial>=0 || g.spec.empty()) throw std::logic_error(helix_no_side);
                g.trial=g.ring_free();
                g.ring_open(g.spec.front(),g.trial);
            }
        } else stage.speculate();
        auto path=lane.path;
        const std::function<bool(int)> pace=[&](int k) { return paced(d,lane,k); };
        const int done=stage.step(&lane.id,lane.pos,1,d?edge(lane.slot,d-1):nullptr,edge(lane.slot,d),true,0,nullptr,
                                  d?nullptr:&path,landed[lane.slot][d],lane.paced?&pace:nullptr);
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
    int backlog(int d) const {
        if (!d) return closing ? 0 : 1;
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
        const int behind=k-backlog(d);
        if (behind>=0) while (!reached(mark[d][behind%3])) {
            if (lane.dead || failed) return false;
            if (!lane.paced) break;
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
                else if (s.task==Task::Prime) predict_side(s);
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
    bool offer(long when,int id,int pos,const engram::Context& path) {
        {
            std::lock_guard<std::mutex> g(lock);
            if (when!=epoch || quit || !current || int(lanes.size())>=ahead || pos+2>=capacity) return false;
            const int tail=lanes.empty() ? current->pos : lanes.back()->pos;
            if (pos!=tail+1) return false;
            lanes.push_back(launch(id,pos,path));
        }
        changed.notify_all();
        return true;
    }
    // Ordinary trials follow Commit(parent). A Spine trial can also read
    // that very bank before Commit, never the youngest descendant.
    Ref offer_side(const Sketch& s,int id,int child=-1) {
        // Extend can leave its last job for certify() instead of waiting
        // for the verdict. Fresh still needs the branch for its child.
        while (s.task==Task::Fresh && !s.lane->certified) {
            if (s.epoch!=epoch || failed) return nullptr;
            nap(10);
        }
        Ref side;
        {
            std::lock_guard<std::mutex> g(lock);
            if (s.epoch!=epoch || quit || current!=s.lane || spare || lanes.empty()) return nullptr;
            if (child>=0 && lanes.front()->id!=child) throw std::logic_error(helix_no_side);
            side=spare=std::make_shared<Lane>(id,s.pos+1,take_slot(),s.path);
            spare->from_spine=child>=0;
            if (s.lane->certified) push(0,Act::Spare,spare);
            else if (spare->from_spine) {
                push(0,Act::Fork,spare);
                spare->posted=true;
                ++early;
            }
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
        Ref side;
        SpinePanel panel{};
        int c=-1;
        auto path=s.path;
        if (b>=first_text) {
            strand.chain(b,s.pos);
            c=strand.pick(spine,unused,none,spine ? &panel : nullptr);
            lookup.push(path,b);
            if (!offer(s.epoch,c,s.pos+2,path)) return;
        }
        // Cover the alternate before extending to a third lane.
        if (buys) side=offer_side(s,runner);
        if (c>=first_text && !late(s)) {
            strand.chain(c,s.pos+1);
            const int d=strand.pick(false,unused,none);
            lookup.push(path,c);
            if (offer(s.epoch,d,s.pos+3,path) && spine && lexical::competes(strand.head.mini_ids,c)) {
                // The far ballot cannot complete before this post. Thus on
                // H the near FIFO is Pull(X), Prime(B), Extend(B), even if
                // the worker hasn't started Prime when choose runs.
                std::lock_guard<std::mutex> g(lock);
                if (s.epoch==epoch && !quit) {
                    Sketch p=s;
                    p.task=Task::Prime; p.id=b; p.panel=panel;
                    sketches[near_draft].push_back(p);
                    changed.notify_all();
                }
            }
        }
        if (side && !late(s)) {
            strand.chain(runner,s.pos,true);
            side->child=strand.pick(false,unused,none);
            ++children;
        }
    }
    // After Pull(X), prefetch C contenders while X is still traversing
    // the target. Wait on the CPU, not on a possibly shared GPU queue.
    // parent_done was captured before Lend; on H the next ballot waits
    // for this FIFO, and on a miss the epoch prevents stale edge reads.
    void predict_side(const Sketch& s) {
        if (late(s)) return;
        constexpr int blocks=Strand::blocks;
        for (int i=0;i<8;++i) std::copy_n(output+size_t(s.panel[i])*blocks,blocks,panel_host+i*blocks);
        const auto stream=draft.stream;
        HIP_OK(hipMemcpyAsync(panel_gpu,panel_host,8*blocks*sizeof(QBlock),hipMemcpyHostToDevice,stream));
        HIP_OK(hipStreamSynchronize(stream));
        while (s.lane->issued.load()<4 || !reached(s.parent_done)) {
            if (late(s)) return;
            nap(5);
        }
        float* input=hidden+size_t(s.serial%slots)*width;
        {
            std::lock_guard<std::mutex> g(lock);
            if (late(s)) return;
            std::copy_n(edge(s.lane->slot,3),width,input);
        }
        // Real hidden[X] + proposed B. Only shifted row X is speculative;
        // a miss overwrites it by Pull, STOP excludes it from both mirrors.
        draft.step(input,s.id,s.pos);
        float* scores=draft.draft_head->part[0].scores; // private to near picks
        spine_scores<<<8,64,0,stream>>>(panel_gpu,draft.mtp.x,scores);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(panel_scores,scores,8*sizeof(float),hipMemcpyDeviceToHost,stream));
        HIP_OK(hipStreamSynchronize(stream));
        for (int i=0;i<8;++i) if (!std::isfinite(panel_scores[i])) throw std::runtime_error("invalid Spine score");
        int alt=1;
        for (int i=2;i<8;++i) if (panel_scores[i]>panel_scores[alt] ||
            (panel_scores[i]==panel_scores[alt] && s.panel[i]<s.panel[alt])) alt=i;
        const float gap=panel_scores[0]-panel_scores[alt];
        prime={s.serial+1,s.pos+1,s.id,s.panel[0],gap<margin ? s.panel[alt] : -1,
               gap<0 || (gap==0 && s.panel[alt]<s.panel[0])};
        ++primed;
    }
    // Hit: GPU 3 is busy with the next result, GPU 0 is not.
    void extend(const Sketch& s) {
        const bool ready=spine && prime.serial==s.serial && prime.pos==s.pos && prime.id==s.id;
        if (!ready) draft.step(hidden+size_t(s.serial%slots)*width,s.id,s.pos-1);
        else {
            ++reused;
            if (prime.alt>=first_text && offer_side(s,prime.alt,prime.child)) {
                ++checks;
                if (prime.revision) ++revisions;
                else ++runners;
            }
        }
        relay_row(near_draft,s,true);
        // A miss on the next draw needs this row on GPU 3 at once.
        HIP_OK(hipStreamSynchronize(draft.stream));
        publish(s);
        --rowing;
        if (ready && prime.alt>=first_text) return;
        std::vector<int> chain;
        {
            std::lock_guard<std::mutex> g(lock);
            // A later hit already queued a sketch with a real hidden row.
            if (s.epoch!=epoch || !current || current->pos!=s.pos || int(lanes.size())>=ahead) return;
            for (auto& lane:lanes) chain.push_back(lane->id);
        }
        // B hit with C and D already in flight. Instead of chaining through
        // both to buy E, spend that slot on C' from B's real row. No second
        // projection on the fork path. Keep D: it can still win after C,
        // and the next Extend refills the shallower chain in that case.
        // Compare only if C belongs to the compact projection.
        auto& head=*draft.draft_head;
        if (!ready && chain.size()==2 && chain.front()>=first_text && lexical::competes(head.mini_ids,chain.front())) {
            ++checks;
            head.pair=true;
            const int fresh=draft.pick(s.pos-1);
            head.pair=false;
            const bool revision=fresh!=chain.front();
            const int alt=revision ? fresh : head.runner;
            if (alt>=first_text && (revision || head.gap<margin)) {
                // offer_side orders the trial after B's Commit; a rejected
                // B invalidates the epoch. No new lane or event budget.
                if (offer_side(s,alt)) {
                    if (revision) ++revisions;
                    else ++runners;
                }
                return;
            }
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
            const int id=draft.pick(pos);
            if (!offer(s.epoch,id,pos+1,path) || id<first_text) return;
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
            if (spare && depth>0 && spare->pos==pos) {
                if (spare->from_spine) {
                    ++spine_draws;
                    spine_wins+=spare->id==id;
                    spine_issued+=spare->id==id && spare->issued.load()>0;
                }
                ++wing_draws;
                wing_issued+=spare->issued.load()>0;
                wing_taken+=spare->id==id;
            }
            if (c.hit) {
                current=lanes.front();
                lanes.pop_front();
                current->paced=false; // a rejection is rarer than a stall
                if (spare) {
                    spare->dead=true;
                    push(0,Act::Drop);
                    spare.reset();
                }
            } else {
                ++epoch;
                if (current && !current->certified) current->dead=true;
                Ref side;
                if (spare && spare->id==id && spare->pos==pos) side.swap(spare); // out of reach of kill()
                kill();
                c.side=bool(side);
                const int depth=int(bool(side));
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
            static_assert(slots>6);
            std::copy_n(last,width,hidden+size_t(s.serial%slots)*width);
            s.lane=current; s.path=prefix;
            lookup.push(s.path,id);
            Sketch copy;
            copy.pos=pos; copy.serial=serial;
            s.task=c.hit ? Task::Extend : Task::Fresh;
            if (spine && !c.hit) s.parent_done=landed[current->slot][3];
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
            // A Spine fork may be queued already. A redraw kills it and
            // flushes its trial; never enqueue the same spare twice.
            if (spare && !spare->posted) push(0,Act::Spare,spare);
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
        for (auto& s:saved) s=-1;
        for (auto& t:tag) t=-1;
        // The row of an uncommitted token is not part of the prefix.
        mirrored=error ? 0 : n-1;
        prime={};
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
