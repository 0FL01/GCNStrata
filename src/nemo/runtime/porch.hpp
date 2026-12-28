#pragma once
// Included inside namespace nemo, before helix.hpp. NEMO_D19_PIVOT=1 only.
//
// Helix is bound by stage 0: one restart asks GPU 0 for X, B, C, the runner-up
// and D, about 9.8 ms of passes in an 8.3 ms window, while GPU 2 has nothing
// to do before X arrives. Stage 0 begins with M-M-M: no experts, no KV, no
// Engram read on a masked path. GPU 2 keeps a second copy of those five blocks
// and runs them ahead of GPU 0, in the idle head of a restart.
//
// A prefix is (residual after block 4, raw projections of the three GDPs).
// GPU 0 continues at block 5 and replays only the recurrences from the raw
// rows, as TokenCache does for block 0. Both GPUs therefore own the complete
// state of the prefix. Same kernels, inputs and order within a sequence.
//
// Never required: a prefix that has not been started is computed by stage 0.
inline constexpr char porch_state[]="Porch GDP state", porch_id[]="invalid Porch ID", porch_busy[]="Porch started over live rows";
inline constexpr char porch_gpu[]="mi50 porch gpu=", porch_mib[]=" mib=", porch_free[]=" free_mib=";
inline constexpr char porch_built[]="porch built=", porch_borrowed[]=" borrowed=", porch_restarts[]=" restarts=";
inline constexpr char porch_covered[]=" covered=", porch_lost[]=" lost=";
struct Porch {
    using Clock=std::chrono::steady_clock;
    static constexpr int count=5, gdps=3, slots=24, deep=8;
    static constexpr int raw=gdp_detail::token_words;
    static constexpr int history=3*gdp_detail::channels, matrix=gdp_detail::nv*gdp_detail::dk;
    static constexpr size_t bank_words=size_t(history)+matrix;
    static constexpr size_t row_words=size_t(wide)+size_t(gdps)*raw;
    static constexpr bool plain() {
        for (int i=0;i<count;++i) {
            const auto b=architecture::graph.blocks[i];
            if (b.device || b.moe || b.mixer!=(i%2 ? architecture::Mixer::Dense : architecture::Mixer::GDP)) return false;
        }
        return true;
    }
    static_assert(raw%4==0 && wide%4==0 && (count+1)/2==gdps);

    enum State { Queued, Started, Issued, Skipped };
    struct Row {
        const long serial, from; // from: the row this one continues
        const int id,pos,depth;  // depth: ancestors not built when this was asked
        std::shared_ptr<Row> parent; // until built: it holds the input state
        std::atomic<int> state{Queued};
        int slot=-1; // written before Started
        Row(long s,long f,int token,int position,int d): serial(s),from(f),id(token),pos(position),depth(d) {}
    };
    using Ref=std::shared_ptr<Row>;
    struct Job { Ref row; bool must=false; };

    Stage &home, &origin;
    hipStream_t stream; // borrowed: idle under Helix, and Baton tested it against stage 2
    Layer own;
    std::vector<std::unique_ptr<Block>> blocks;
    float *r=nullptr, *banks=nullptr, *depot=nullptr;
    float *rows=nullptr, *ferry=nullptr;
    QBlock* words=nullptr;
    hipEvent_t made[slots]={}, used[slots]={};
    bool written[slots]={};
    std::atomic<bool> lent[slots]={};
    std::weak_ptr<Row> owner[slots];
    int cursor=0;

    std::mutex lock;
    std::condition_variable changed;
    std::deque<Job> queue[2]; // lanes, then other candidates
    std::deque<Ref> fans;
    Clock::time_point closes{};
    bool live=false, quit=false, working=false;
    long serial=0;
    const std::function<void()> fail;
    std::atomic<long> built{0}, borrowed{0};
    long covered=0, asked=0, lost=0; // session thread
    std::thread thread;

    static void nap() { std::this_thread::sleep_for(std::chrono::microseconds(5)); }
    static bool reached(hipEvent_t e) {
        const auto status=hipEventQuery(e);
        if (status==hipErrorNotReady) {
            (void)hipGetLastError(); // must not surface as a launch error
            return false;
        }
        HIP_OK(status);
        return true;
    }
    float* host(int i) const { return rows+size_t(i)*row_words; }
    float* bank(int i,int k) const { return banks+(size_t(i)*gdps+k)*bank_words; }
    static void copy(float* dst,const float* src,int floats,hipStream_t s) {
        const int n=floats/4;
        relay<<<(n+255)/256,256,0,s>>>(reinterpret_cast<float4*>(dst),reinterpret_cast<const float4*>(src),n);
        HIP_OK(hipGetLastError());
    }

    Porch(Model& model,Stage& gpu2,Stage& gpu0,hipStream_t idle,std::function<void()> failed):
        home(gpu2),origin(gpu0),stream(idle),own(model,std::string(),1),fail(std::move(failed)) {
        static_assert(plain());
        origin.select();
        depot=origin.global.alloc(size_t(gdps)*raw);
        for (auto& e:used) HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableTiming));
        home.select();
        size_t before=0,free=0,total=0;
        HIP_OK(hipMemGetInfo(&before,&total));
        auto* buffer=own.alloc(size_t(tile_rows)*wide);
        r=own.alloc(wide);
        banks=own.alloc(size_t(slots)*gdps*bank_words);
        for (int i=0;i<count;++i) blocks.push_back(std::make_unique<Block>(model,i,1,home.scratch,buffer));
        // System fence on completion: it publishes the host row to GPU 0.
        for (auto& e:made) HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableTiming));
        const unsigned flags=hipHostMallocPortable|hipHostMallocCoherent;
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&rows),slots*row_words*sizeof(float),flags));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&words),slots*Stage::row_bytes,flags));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&ferry),gdps*bank_words*sizeof(float),hipHostMallocPortable));
        for (auto& b:blocks) if (b->gdp) {
            const auto& s=b->l.states;
            if (s.size()!=2 || s[0].count!=size_t(history) || s[1].count!=size_t(matrix)) throw std::runtime_error(porch_state);
        }
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<porch_gpu<<home.device<<porch_mib<<((before-free)>>20)<<porch_free<<(free>>20)<<std::endl;
        thread=std::thread([this]{ loop(); });
    }
    Porch(const Porch&)=delete;
    ~Porch() {
        {
            std::lock_guard<std::mutex> g(lock);
            quit=true;
        }
        changed.notify_all();
        if (thread.joinable()) thread.join();
        (void)hipSetDevice(origin.device);
        (void)hipStreamSynchronize(origin.stream);
        for (auto e:used) if (e) (void)hipEventDestroy(e);
        (void)hipSetDevice(home.device);
        (void)hipStreamSynchronize(stream);
        for (auto e:made) if (e) (void)hipEventDestroy(e);
        if (rows) (void)hipHostFree(rows);
        if (words) (void)hipHostFree(words);
        if (ferry) (void)hipHostFree(ferry);
    }

    // Porch thread, or the session thread while this one is idle -----------
    // A slot returns when no lane can name it, GPU 2 has finished writing it
    // and GPU 0 has finished reading it. Device banks follow stream order.
    int vacant() {
        for (int n=0;n<slots;++n) {
            const int i=(cursor+n)%slots;
            if (!owner[i].expired()) continue;
            std::atomic_thread_fence(std::memory_order_acquire); // the last reader set lent first
            if ((written[i] && !reached(made[i])) || (lent[i] && !reached(used[i]))) continue;
            written[i]=false;
            lent[i]=false;
            cursor=(i+1)%slots;
            return i;
        }
        return -1;
    }
    void make(const Row& row,int from) {
        const int i=row.slot;
        if (unsigned(row.id)>=unsigned(vocab)) throw std::runtime_error(porch_id);
        auto* word=words+size_t(i)*Stage::row_blocks;
        std::memcpy(word,origin.table+size_t(row.id)*Stage::row_blocks,Stage::row_bytes);
        embedding<true><<<dim3(12,1),256,0,stream>>>(word,nullptr,r);
        HIP_OK(hipGetLastError());
        Pending pending;
        float* out=host(i)+wide;
        for (auto& b:blocks) {
            if (b->gdp) {
                auto& g=*b->gdp;
                const int k=b->idx/2;
                g.read_history=bank(from,k);
                g.read_matrix=g.read_history+history;
                g.next_history=bank(i,k);
                g.next_matrix=g.next_history+history;
                g.speculative=true;
            }
            if (b->idx==2) flush(r,pending,stream); // same boundary as masked Engram
            b->step(r,row.pos,stream,nullptr,pending);
            if (b->gdp) {
                copy(out,b->gdp->slot,raw,stream);
                out+=raw;
            }
        }
        flush(r,pending,stream);
        copy(host(i),r,wide,stream);
        HIP_OK(hipEventRecord(made[i],stream));
        written[i]=true;
    }
    // Tokens accepted on a run of hits are only built when a restart needs
    // their state, oldest first. take() bounds that debt.
    bool build(const Ref& row) {
        if (row->state!=Queued) return row->state==Issued;
        const Ref parent=std::move(row->parent);
        int i=-1;
        if (parent && build(parent)) while ((i=vacant())<0) {
            {
                std::lock_guard<std::mutex> g(lock);
                if (quit || !live) break;
            }
            nap();
        }
        if (i<0) {
            row->state=Skipped;
            return false;
        }
        row->slot=i;
        owner[i]=row;
        row->state=Started;
        try { make(*row,parent->slot); }
        catch (...) {
            row->state=Skipped;
            throw;
        }
        row->state=Issued;
        ++built;
        return true;
    }
    void loop() {
        (void)::prctl(PR_SET_TIMERSLACK,1000,0,0,0);
        try { home.select(); } catch (...) { fail(); }
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> g(lock);
                working=false;
                changed.notify_all();
                const auto until=Clock::now()+std::chrono::milliseconds(3);
                while (queue[0].empty() && queue[1].empty() && !quit) {
                    if (live && Clock::now()<until) {
                        g.unlock();
                        nap();
                        g.lock();
                    } else changed.wait(g);
                }
                if (quit) return;
                auto& q=queue[int(queue[0].empty())];
                job=std::move(q.front());
                q.pop_front();
                // X reaches stage 2 soon. Leave the row to stage 0; as a
                // parent it can still be built later.
                if (!job.must && Clock::now()>=closes) continue;
                working=true;
            }
            try { (void)build(job.row); } catch (...) { fail(); }
        }
    }

    // Helix, under its lock (Helix::lock before Porch::lock) ---------------
    Ref append(int id,int pos,const Ref& parent,bool must,bool fan) {
        const int depth=parent->state==Queued ? parent->depth+1 : 0;
        auto row=std::make_shared<Row>(++serial,parent->serial,id,pos,depth);
        row->parent=parent;
        if (must || Clock::now()<closes) {
            Job job;
            job.row=row;
            job.must=must;
            queue[int(fan)].push_back(std::move(job));
            if (fan) fans.push_back(row);
        }
        return row;
    }
    Ref known(int id,int pos,const Ref& parent) const {
        for (auto& f:fans) {
            const int s=f->state;
            if (f->from==parent->serial && f->id==id && f->pos==pos && (s==Started || s==Issued)) return f;
        }
        return nullptr;
    }
    Ref ask(int id,int pos,const Ref& parent,bool fan=false) {
        if (!parent) return nullptr;
        Ref row;
        {
            std::lock_guard<std::mutex> g(lock);
            row=known(id,pos,parent);
            if (row) return row;
            if (fan && fans.size()>=8) return nullptr;
            row=append(id,pos,parent,false,fan);
        }
        changed.notify_all();
        return row;
    }
    // Restart. Forget every guess except a started prefix of this very token.
    // Otherwise stage 0 computes it now, and GPU 2 repeats it for the state.
    // Null: too far behind. Stay out of the way until Helix starts again.
    Ref take(int id,int pos,const Ref& base,bool& ready) {
        ready=false;
        if (!base) return nullptr;
        Ref row;
        {
            std::lock_guard<std::mutex> g(lock);
            for (auto& q:queue) q.clear();
            row=known(id,pos,base);
            fans.clear();
            ready=bool(row);
            ++asked;
            covered+=ready;
            const bool behind=base->state==Queued && base->depth>=deep;
            lost+=behind;
            closes=Clock::now()+std::chrono::microseconds(behind ? 0 : ready ? 2600 : 3000);
            if (!row && !behind) row=append(id,pos,base,true,false);
        }
        changed.notify_all();
        return row;
    }
    // A recovered alternate reaches stage 2 one stage earlier.
    void recovered() {
        std::lock_guard<std::mutex> g(lock);
        for (auto& q:queue) q.clear();
        fans.clear();
        closes=Clock::now()+std::chrono::microseconds(1100);
    }
    // Hit: GPU 2 belongs to the next lanes. Candidates behind base are moot.
    void hit(const Ref& base) {
        std::lock_guard<std::mutex> g(lock);
        for (auto& q:queue) q.clear();
        closes=Clock::time_point();
        if (base) fans.erase(std::remove_if(fans.begin(),fans.end(),[&](const Ref& f){ return f->from==base->serial; }),fans.end());
    }

    // Stage-0 thread -------------------------------------------------------
    // False: not started, or no longer wanted.
    template<class Stop> bool ready(const Row& row,Stop stop) const {
        for (;;) {
            const int s=row.state;
            if (s==Queued || s==Skipped) return false;
            if (s==Issued && reached(made[row.slot])) return true;
            if (stop()) return false;
            nap();
        }
    }
    // After the pass, before Stage::settle: the GDP banks are still open. An
    // abandoned pass has read the residual and only needs the receipt.
    void lend(const Row& row,bool complete) {
        if (complete) for (int k=0;k<gdps;++k) {
            float* device=depot+size_t(k)*raw;
            copy(device,host(row.slot)+wide+size_t(k)*raw,raw,origin.stream);
            origin.blocks[2*k]->gdp->advance(device,origin.stream);
        }
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventRecord(used[row.slot],origin.stream));
        lent[row.slot]=true;
        borrowed+=complete;
    }

    // Session thread, Helix idle -------------------------------------------
    // GPU 0 owns the committed banks here. Both sides keep them from now on.
    Ref begin(int pos) {
        const auto& images=origin.visual.rows;
        if (!images.empty() && images.rbegin()->first>=pos) return nullptr;
        origin.select();
        for (int k=0;k<gdps;++k) {
            auto& g=*origin.blocks[2*k]->gdp;
            float* out=ferry+k*bank_words;
            HIP_OK(hipMemcpyAsync(out,g.history,history*sizeof(float),hipMemcpyDeviceToHost,origin.stream));
            HIP_OK(hipMemcpyAsync(out+history,g.matrix,matrix*sizeof(float),hipMemcpyDeviceToHost,origin.stream));
        }
        HIP_OK(hipStreamSynchronize(origin.stream));
        std::lock_guard<std::mutex> g(lock);
        const int i=vacant();
        if (i<0) throw std::logic_error(porch_busy);
        home.select();
        for (int k=0;k<gdps;++k)
            HIP_OK(hipMemcpyAsync(bank(i,k),ferry+k*bank_words,bank_words*sizeof(float),hipMemcpyHostToDevice,stream));
        HIP_OK(hipEventRecord(made[i],stream));
        written[i]=true;
        auto row=std::make_shared<Row>(++serial,0,-1,pos-1,0);
        row->slot=i;
        owner[i]=row;
        row->state=Issued;
        live=true;
        return row;
    }
    void drain() {
        {
            std::unique_lock<std::mutex> g(lock);
            live=false;
            for (auto& q:queue) q.clear();
            fans.clear();
            closes=Clock::time_point();
            changed.notify_all();
            changed.wait(g,[&]{ return !working; });
        }
        home.select();
        HIP_OK(hipStreamSynchronize(stream)); // also the ferry of begin()
    }
    void report() const {
        std::cerr<<porch_built<<built<<porch_borrowed<<borrowed<<porch_restarts<<asked
                 <<porch_covered<<covered<<porch_lost<<lost<<std::endl;
    }
    void reset_counts() {
        built=0;
        borrowed=0;
        asked=covered=lost=0;
    }

    // Stage-0 thread: Stage::step for one masked token, from block 5 on. The
    // caller opened the GDP banks and calls lend() before Stage::settle.
    int resume(const Row& row,float* output,hipEvent_t landed,const std::function<bool(int)>* pace) {
        auto& s=origin;
        move_rows(s.r,host(row.slot),wide,hipMemcpyHostToDevice,s.stream);
        if (s.graft) ++s.graft->skipped; // the masked read before block 2
        for (int i=count;i<int(s.blocks.size());++i) {
            if (pace && !(*pace)(i)) {
                s.pending=Pending();
                HIP_OK(hipGetLastError());
                return -1;
            }
            s.blocks[i]->run(s.r,row.pos,1,s.stream,s.fork.get(),s.fused());
        }
        flush(s.r,s.pending,s.stream);
        move_rows(output,s.r,wide,hipMemcpyDeviceToHost,s.stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventRecord(landed,s.stream));
        return 0;
    }
};
