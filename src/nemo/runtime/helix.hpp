#pragma once
// Included inside namespace nemo, before Session. NEMO_D19_HELIX=1 only.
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
inline constexpr char helix_flag[]="NEMO_D19_HELIX", helix_mtp[]="mtp.";
inline constexpr char helix_embed[]="token_embd.weight", helix_output[]="output.weight";
inline constexpr char helix_bad_flag[]="NEMO_D19_HELIX takes 0 or 1";
inline constexpr char helix_bad_head[]="Helix requires the folded restart head";
inline constexpr char helix_bad_path[]="Helix requires the MI50 Engram Pipe3 path and its event edges";
inline constexpr char helix_no_side[]="missing Helix alternate", helix_no_row[]="missing Helix MTP row";
inline constexpr char helix_bad_rows[]="Helix MTP geometry", helix_busy[]="Helix started over live work";
inline constexpr char helix_gates[]="mi50 helix gates=", helix_span[]=" positions=", helix_free[]=" gpu3_free_mib=";
inline constexpr char helix_hits[]="helix hit=", helix_sides[]=" alternate=", helix_restarts[]=" restart=";
inline constexpr char helix_ms[]=" ms=", helix_cuts[]=" cuts=", helix_rejected[]=" rejected=";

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
        HIP_OK(hipGetLastError());
    }
    void chain(int id,int pos) {
        HIP_OK(hipMemcpyAsync(h,mtp.x,width*sizeof(float),hipMemcpyDeviceToDevice,stream));
        embed(id,1);
        mtp.step(h,e,pos,true,stream);
        HIP_OK(hipGetLastError());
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

struct Helix {
    using Clock=std::chrono::steady_clock;
    using Stages=std::array<std::unique_ptr<Stage>,4>;
    static constexpr int slots=8;  // more than the lanes created during one life
    static constexpr int ahead=2;  // lanes behind the drawn token
    static constexpr int first_text=1000;
    static constexpr float margin=4.f; // draft gap which still buys an alternate
    static constexpr int near_draft=0, far_draft=1;
    static bool wanted() {
        const char* p=std::getenv(helix_flag);
        if (!p) return false;
        const int value=*p-48; // ASCII digit
        if ((value!=0 && value!=1) || p[1]) throw std::runtime_error(helix_bad_flag);
        return value==1;
    }
    static constexpr int banks(int d) { return d ? 5 : 6; }

    struct Lane {
        const int id,pos,slot;
        const engram::Context path;  // before id, as Stage::step consumes it
        std::atomic<int> issued{0};  // stages whose completion event is recorded
        std::atomic<bool> dead{false}, paced{true}, certified{false};
        Lane(int token,int position,int row,const engram::Context& before):
            id(token),pos(position),slot(row),path(before) {}
    };
    using Ref=std::shared_ptr<Lane>;
    // One FIFO per stage. Its thread is the only writer of that stage, so a
    // commit or flush lands between exactly the passes it separates.
    enum class Act { Run, Commit, Flush, Spare, Drop, Take };
    struct Job { Act act=Act::Flush; Ref lane; };
    // Fresh and Extend always write the real MTP row pos-1. Pull copies it.
    enum class Task { Fresh, Extend, Pull };
    struct Sketch { Task task=Task::Pull; int id=-1,pos=0; long epoch=0; Ref lane; engram::Context path{}; };
    struct Choice { bool offered=false, hit=false, side=false; int proposed=-1; };

    Stages& stages;
    Lookahead& draft;
    const engram::Lookup& lookup;
    Strand strand;
    const int capacity;
    bool gate[4]={};
    float *edges=nullptr, *hidden=nullptr, *relays=nullptr, *staging=nullptr;
    hipEvent_t landed[slots][4]={}, mark[4][2]={};
    std::vector<float*> shadows; // stage-0 KV rows under the alternate
    int saved=-1;                // stage-0 thread, or anyone while idle

    std::mutex lock;
    std::condition_variable changed;
    std::deque<Job> jobs[4];
    std::deque<Sketch> sketches[2];
    bool working[4]={}, drawing[2]={};
    std::deque<Ref> lanes;       // proposals behind current, in position order
    Ref current, spare;
    bool live=false, quit=false;
    int next_slot=0;
    std::exception_ptr failure;
    std::atomic<bool> failed{false};
    std::atomic<long> epoch{0};
    std::atomic<int> extending{0};

    // MTP rows [0,valid) are the committed ones on each draft GPU. Row pos-1
    // belongs to token pos. Whoever computes it publishes it to the other.
    static constexpr int relay_rows=32;
    static constexpr int relay_words=dsa_detail::kv_stride+dsa_detail::index_stride;
    static constexpr size_t stage_words=size_t(1)<<20;
    std::array<std::atomic<int>,relay_rows> tag;
    int valid[2]={}, base=0; // written by a draft thread, or while all are idle

    std::array<long,3> count{};  // hit, alternate, restart
    std::array<double,3> price{};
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
          strand(model,limit,*all[3],split,head),capacity(limit) {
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
            for (auto& slot:landed) HIP_OK(hipEventCreateWithFlags(&slot[d],hipEventDisableTiming));
            for (auto& e:mark[d]) HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableTiming|hipEventDisableSystemFence));
            // A waiting stage must not hold a queue used by a draft or a head.
            gate[d]=d && baton.gate[d] && baton.shard[d];
        }
        auto& first=*stages[0];
        first.select();
        for (auto& b:first.blocks) if (b->dsa)
            shadows.push_back(first.global.alloc(b->l.caches.front().count+dsa_detail::index_stride));
        size_t free=0,total=0;
        stages[3]->select();
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<helix_gates<<gate[1]<<gate[2]<<gate[3]<<helix_span<<capacity<<helix_free<<(free>>20)<<std::endl;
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
    void report() const {
        std::cerr<<helix_hits<<count[0]<<helix_ms<<price[0]/std::max(1l,count[0])
                 <<helix_sides<<count[1]<<helix_ms<<price[1]/std::max(1l,count[1])
                 <<helix_restarts<<count[2]<<helix_ms<<price[2]/std::max(1l,count[2])
                 <<helix_cuts<<cuts.load()<<helix_rejected<<rejected<<std::endl;
    }
    void reset_counts() { count.fill(0); price.fill(0); cuts=0; rejected=0; }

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
        auto lane=std::make_shared<Lane>(id,pos,next_slot++%slots,path);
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
            if (!d) saved=-1;
            break;
        case Act::Drop: // the primary won: put its KV rows back
            for (auto& b:stage.blocks) if (b->gdp) b->gdp->trial=-1;
            if (saved>=0) shadow(saved,false);
            saved=-1;
            break;
        case Act::Take: // the alternate won: its bank is now the oldest lane
            for (auto& b:stage.blocks) if (b->gdp) {
                auto& g=*b->gdp;
                if (g.trial<0) throw std::logic_error(helix_no_side);
                g.spec.clear();
                g.spec.push_back(g.trial);
                g.trial=-1;
            }
            saved=-1;
            break;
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
            saved=lane.pos;
            shadow(saved,true);
            stage.attempt(); // reads the committed bank, not the newest lane
        } else stage.speculate();
        auto path=lane.path;
        const std::function<bool(int)> pace=[&](int k) { return paced(d,lane,k); };
        const int done=stage.step(&lane.id,lane.pos,1,d?edge(lane.slot,d-1):nullptr,edge(lane.slot,d),true,0,nullptr,
                                  d?nullptr:&path,landed[lane.slot][d],lane.paced?&pace:nullptr);
        stage.settle();
        if (done<0) { ++cuts; return; }
        lane.issued=d+1;
    }
    // Block k may be queued once block k-1 has started. That hides the host
    // and leaves a dead lane at most two blocks on the GPU.
    bool paced(int d,Lane& lane,int k) {
        if (lane.dead) return false;
        if (!lane.paced) return true;
        HIP_OK(hipEventRecord(mark[d][k%2],stages[d]->stream));
        if (k) while (!reached(mark[d][(k-1)%2])) {
            if (lane.dead || failed) return false;
            if (!lane.paced) break;
            nap(5);
        }
        return true;
    }
    void shadow(int pos,bool save) {
        auto& stage=*stages[0];
        int i=0;
        for (auto& b:stage.blocks) if (b->dsa) {
            float* store=shadows.at(i++);
            auto copy=[&](float* row,size_t words) {
                HIP_OK(hipMemcpyAsync(save?store:row,save?row:store,words*sizeof(float),hipMemcpyDeviceToDevice,stage.stream));
                store+=words;
            };
            const size_t kv=b->l.caches.front().count;
            copy(b->dsa->cache+size_t(pos)*kv,kv);
            copy(b->dsa->index+size_t(pos)*dsa_detail::index_stride,dsa_detail::index_stride);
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
                if (s.task==Task::Pull) {
                    catch_up(who,s.pos);
                    // A long run of opposite-lane drafts must not lap a
                    // pending DMA when the bounded relay wraps. Only this
                    // worker waits, not the producer or verified chain.
                    HIP_OK(hipStreamSynchronize(stream(who)));
                }
                else if (extends) extend(s);
                else fresh(s);
            } catch (...) { fail(); }
            if (extends) --extending;
            s.lane.reset();
        }
    }
    Layer& layer(int who) { return who==far_draft ? strand.layer : draft.layer; }
    hipStream_t stream(int who) const { return who==far_draft ? strand.stream : draft.stream; }
    void relay_row(int who,int row,bool store) {
        float* host=relays+size_t(row%relay_rows)*relay_words;
        for (Span c:layer(who).caches) {
            float* p=c.ptr+size_t(row)*c.count;
            move_rows(store?host:p,store?p:host,c.count,store?hipMemcpyDeviceToHost:hipMemcpyHostToDevice,stream(who));
            host+=c.count;
        }
        HIP_OK(hipGetLastError());
    }
    // Only after the producer stream was fenced.
    void publish(int who,int row) {
        valid[who]=row+1;
        tag[row%relay_rows]=row;
    }
    // Make rows [0,upto) current. Below base GPU 0 has them all and is quiet.
    void catch_up(int who,int upto) {
        if (who==far_draft && valid[who]<std::min(base,upto)) copy_rows(valid[who],base);
        for (int row=valid[who];row<upto;++row) {
            while (tag[row%relay_rows].load()!=row) {
                if (failed) throw std::runtime_error(helix_no_row);
                nap(5);
            }
            relay_row(who,row,false);
            valid[who]=row+1;
        }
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
        valid[far_draft]=hi;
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
    // Restart: GPU 3 has no target work for about three stage times.
    void fresh(const Sketch& s) {
        catch_up(far_draft,s.pos-1);
        strand.step(hidden+size_t(s.pos%slots)*width,s.id,s.pos-1);
        relay_row(far_draft,s.pos-1,true);
        if (s.epoch!=epoch) { // still owes GPU 0 the row, but no proposal
            HIP_OK(hipStreamSynchronize(strand.stream));
            publish(far_draft,s.pos-1);
            return;
        }
        int runner=-1,unused=-1;
        float gap=0,none=0;
        const int b=strand.pick(true,runner,gap); // fences the real row too
        publish(far_draft,s.pos-1);
        if (!offer(s.epoch,b,s.pos+1,s.path)) return;
        if (b>=first_text) {
            strand.chain(b,s.pos);
            const int c=strand.pick(false,unused,none);
            auto path=s.path;
            lookup.push(path,b);
            if (!offer(s.epoch,c,s.pos+2,path)) return;
        }
        // Lowest priority on GPU 0, and it reads the committed bank.
        if (runner<first_text || !(gap<margin)) return;
        while (!s.lane->certified) {
            if (s.epoch!=epoch || failed) return;
            nap(10);
        }
        {
            std::lock_guard<std::mutex> g(lock);
            if (s.epoch!=epoch || quit || current!=s.lane || spare || lanes.empty()) return;
            spare=std::make_shared<Lane>(runner,s.pos+1,next_slot++%slots,s.path);
            push(0,Act::Spare,spare);
        }
        changed.notify_all();
    }
    // Hit: GPU 3 is busy with the next result, GPU 0 is not.
    void extend(const Sketch& s) {
        catch_up(near_draft,s.pos-1);
        draft.step(hidden+size_t(s.pos%slots)*width,s.id,s.pos-1);
        relay_row(near_draft,s.pos-1,true);
        // A miss on the next draw needs this row on GPU 3 at once.
        HIP_OK(hipStreamSynchronize(draft.stream));
        publish(near_draft,s.pos-1);
        std::vector<int> chain;
        {
            std::lock_guard<std::mutex> g(lock);
            // A later hit already queued a sketch with a real hidden row.
            if (s.epoch!=epoch || !current || current->pos!=s.pos || int(lanes.size())>=ahead) return;
            for (auto& lane:lanes) chain.push_back(lane->id);
        }
        static_assert(ahead==2); // at most one unfenced chain (Lookahead row 1)
        auto path=s.path;
        int pos=s.pos;
        for (int id:chain) {
            if (id<first_text) return;
            draft.chain(id,pos++);
            lookup.push(path,id);
        }
        auto& head=*draft.draft_head;
        for (;;) {
            head.pair=false;
            head.compact=!head.mini_ids.empty();
            const int id=draft.pick(pos);
            head.compact=false;
            if (!offer(s.epoch,id,pos+1,path) || id<first_text) return;
            {
                std::lock_guard<std::mutex> g(lock);
                if (int(lanes.size())>=ahead) return;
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
            base=valid[near_draft]=pos-1;
            valid[far_draft]=std::min(valid[far_draft],base);
            live=true;
        }
        changed.notify_all();
    }
    // The drawn token is the oldest lane, the alternate, or new. Nothing is
    // committed here: a rejected draw only kills its lanes.
    Choice choose(int id,int pos,const engram::Context& prefix,const float* last) {
        Choice c;
        {
            std::unique_lock<std::mutex> g(lock);
            // hidden rows are reused every eight positions
            await(g,[&]{ return failed || (sketches[0].size()<5 && sketches[1].size()<5); });
            if (failed) return c;
            std::copy_n(last,width,hidden+size_t(pos%slots)*width);
            c.offered=!lanes.empty();
            if (c.offered) c.proposed=lanes.front()->id;
            c.hit=c.offered && c.proposed==id;
            if (c.hit) {
                current=lanes.front();
                lanes.pop_front();
                if (spare) { spare->dead=true; push(0,Act::Drop); spare.reset(); }
            } else {
                ++epoch;
                Ref side;
                if (spare && spare->id==id && spare->pos==pos) side.swap(spare); // out of reach of kill()
                kill();
                c.side=bool(side);
                push(0,side ? Act::Take : Act::Flush);
                for (int d=1;d<4;++d) push(d,Act::Flush);
                if (side) {
                    current=side;
                    for (int d=1;d<4;++d) push(d,Act::Run,side);
                } else current=launch(id,pos,prefix);
            }
            Sketch s;
            s.id=id; s.pos=pos; s.epoch=epoch; s.lane=current; s.path=prefix;
            lookup.push(s.path,id);
            Sketch pull;
            pull.pos=pos;
            s.task=c.hit ? Task::Extend : Task::Fresh;
            if (c.hit) ++extending;
            sketches[c.hit ? near_draft : far_draft].push_back(s);
            sketches[c.hit ? far_draft : near_draft].push_back(pull);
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
        while (lane.issued.load()<4) {
            if (failed) return false;
            nap(5);
        }
        // See Baton::quiet: draft picks may share the hardware queues of the head.
        while (hit ? extending.load()>0 && !reached(landed[lane.slot][3]) : !reached(landed[lane.slot][2])) {
            if (failed) return false;
            nap(10);
        }
        return true;
    }
    int proposal() {
        std::lock_guard<std::mutex> g(lock);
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
            await(g,[&]{ return idle(); });
            current.reset();
            error=std::exchange(failure,nullptr);
        }
        int before=0;
        HIP_OK(hipGetDevice(&before));
        for (auto& stage:stages) {
            stage->select();
            HIP_OK(hipStreamSynchronize(stage->stream));
        }
        if (!error) {
            stages[0]->select();
            catch_up(near_draft,n-1);
        }
        stages[0]->select();
        HIP_OK(hipStreamSynchronize(draft.stream));
        stages[3]->select();
        HIP_OK(hipStreamSynchronize(strand.stream));
        for (auto& stage:stages) stage->flush_spec(); // also after a failure
        saved=-1;
        for (auto& t:tag) t=-1;
        valid[far_draft]=error ? 0 : std::min(valid[far_draft],n-1);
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
    void forget() { valid[far_draft]=0; }
};
