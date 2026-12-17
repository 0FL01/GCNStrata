#pragma once

// One read-only quarter of output.weight per GPU. Only 12 KiB of input and
// one candidate per device cross PCIe on the greedy path. The row reduction
// stays local: neither the arithmetic nor the finite/tie policy changes.
// A single owner alternates draft and target; no subsequent prediction may
// start until the target score has been consumed or snapshotted.
struct SplitHead {
    static constexpr int rows=vocab/4;
    struct Part {
        hipStream_t stream{};
        void* w=nullptr;
        float *input=nullptr,*scores=nullptr;
        top_detail::Best* picks=nullptr;
    } part[4];
    float* pinned=nullptr;
    top_detail::Best* best=nullptr;
    // A single outstanding projection, shared by draft and target. Each
    // worker owns its HIP device selection, not the corresponding Stage.
    const bool parallel=[] {
        const char* p=std::getenv("NEMO_ASYNC");
        return p && p[0]=='1' && !p[1];
    }();
    std::thread workers[4];
    std::mutex lock;
    std::condition_variable ready,finished;
    bool stopping=false;
    uint64_t generation=0;
    int remaining=0,local=-1;
    const float *device_row=nullptr,*host_row=nullptr;
    std::exception_ptr failure;

    SplitHead(Model& model, std::array<std::unique_ptr<Stage>,4>& stages) {
        constexpr size_t bytes=size_t(rows)*width/32*sizeof(QBlock);
        if (model.bytes("output.weight")!=4*bytes) throw std::runtime_error("invalid head");
        auto* raw=static_cast<const unsigned char*>(model.data("output.weight"));
        for (int d=0;d<4;++d) {
            stages[d]->select();
            auto& pool=stages[d]->global;
            auto& p=part[d];
            p.w=pool.reserve(bytes);
            HIP_OK(hipMemcpy(p.w,raw+d*bytes,bytes,hipMemcpyHostToDevice));
            repack_plane(p.w,bytes);
            p.input=pool.alloc(width);
            p.scores=pool.alloc(rows);
            p.picks=static_cast<top_detail::Best*>(pool.reserve(topk_detail::scratch_bytes(rows)));
            HIP_OK(hipStreamCreateWithFlags(&p.stream,hipStreamNonBlocking));
        }
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),width*4+4*sizeof(*best),hipHostMallocPortable));
        best=reinterpret_cast<top_detail::Best*>(pinned+width);
        if (parallel) {
            try {
                for (int d=0;d<4;++d) workers[d]=std::thread(&SplitHead::run,this,d);
            } catch (...) {
                release();
                throw;
            }
        }
    }
    ~SplitHead() { release(); }
    void release() {
        if (parallel) {
            { std::lock_guard<std::mutex> g(lock); stopping=true; }
            ready.notify_all();
            for (auto& worker:workers) if (worker.joinable()) worker.join();
        }
        for (int d=0;d<4;++d) {
            (void)hipSetDevice(d);
            (void)hipStreamDestroy(part[d].stream);
        }
        (void)hipHostFree(pinned);
    }
    void enqueue(int d,const float* input,const float* host) {
        auto& p=part[d];
        if (!input) {
            HIP_OK(hipMemcpyAsync(p.input,host,width*4,hipMemcpyHostToDevice,p.stream));
            input=p.input;
        }
        q8_plane(p.w,input,p.scores,width,rows,p.stream);
        HIP_OK(hipGetLastError());
        top_detail::reduce<<<rows/1024,256,0,p.stream>>>(p.scores,p.picks);
        HIP_OK(hipGetLastError());
        auto* result=p.picks+rows/256;
        top_detail::finish<rows><<<1,64,0,p.stream>>>(p.picks,result);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(best+d,result,sizeof(*best),hipMemcpyDeviceToHost,p.stream));
    }
    void run(int d) {
        const auto selected=hipSetDevice(d);
        uint64_t seen=0;
        std::unique_lock<std::mutex> g(lock);
        for (;;) {
            ready.wait(g,[&]{return stopping || generation!=seen;});
            if (stopping) return;
            seen=generation;
            const float* input=d==local ? device_row : nullptr;
            const float* host=host_row;
            g.unlock();
            std::exception_ptr error;
            try {
                HIP_OK(selected);
                enqueue(d,input,host);
                HIP_OK(hipStreamSynchronize(part[d].stream));
            } catch (...) {
                error=std::current_exception();
                // Drain partial submissions before giving back the pinned row.
                if (selected==hipSuccess) (void)hipStreamSynchronize(part[d].stream);
            }
            g.lock();
            if (error && !failure) failure=error;
            if (!--remaining) finished.notify_one();
        }
    }
    int project(const float* hidden, hipStream_t source, const float* staged=nullptr) {
        // Stage::step already joined the target's pinned hidden-row copy
        // when MTP is active. Draft rows still need the source fence.
        if (!parallel || !staged) {
            HIP_OK(hipMemcpyAsync(pinned,hidden,width*4,hipMemcpyDeviceToHost,source));
            HIP_OK(hipStreamSynchronize(source));
            staged=pinned;
        }
        if (parallel) {
            std::unique_lock<std::mutex> g(lock);
            HIP_OK(hipGetDevice(&local));
            device_row=hidden;
            host_row=staged;
            failure=nullptr;
            remaining=4;
            ++generation;
            g.unlock();
            ready.notify_all();
            g.lock();
            finished.wait(g,[&]{return !remaining;});
            if (failure) std::rethrow_exception(failure);
        } else {
            for (int d=0;d<4;++d) {
                HIP_OK(hipSetDevice(d));
                enqueue(d,nullptr,pinned);
            }
        }
        int winner=0;
        for (int d=0;d<4;++d) {
            if (!parallel) {
                HIP_OK(hipSetDevice(d));
                HIP_OK(hipStreamSynchronize(part[d].stream));
            }
            if (best[d].id<0 || best[d].id>=rows) throw std::runtime_error("invalid sharded scores");
            if (best[d].score>best[winner].score) winner=d;
        }
        return winner*rows+best[winner].id;
    }
    std::array<cdf_detail::Shard,4> shards() const {
        std::array<cdf_detail::Shard,4> shards;
        for (int d=0;d<4;++d) {
            const auto& p=part[d];
            shards[d]={d,p.stream,p.scores,p.picks};
        }
        return shards;
    }
    int sample_full(int winner, double* host, double temp, uint64_t seed) const {
        return cdf_detail::sample(shards(),best[winner/rows].score,host,temp,seed);
    }
    void gather(float* scores) {
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipMemcpy(scores+d*rows,part[d].scores,rows*4,hipMemcpyDeviceToHost));
        }
    }
};
