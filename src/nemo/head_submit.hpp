#pragma once
// Included inside nemo::d13_queue. The host test substitutes hipSetDevice.
inline void pause_cpu() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

// Draft quarters 1 and 2 are skipped on restart. At wrap an ancient
// nonzero flag must not be mistaken for this epoch. Only the issuer
// advances epochs, after the last launch has signalled completion.
inline uint32_t advance(uint32_t& epoch, uint32_t* const (&done)[4]) {
    if (!++epoch) {
        for (auto* flag:done) __atomic_store_n(flag,0u,__ATOMIC_RELEASE);
        ++epoch;
    }
    return epoch;
}

// Mode 3: three persistent workers pinned once to remote GPUs so parallel
// head submission skips per-call hipSetDevice and long cross-GPU BARRIER_AND.
struct ParallelSubmit {
    int devs[3];
    std::thread workers[3];
    std::mutex mu;
    std::condition_variable cv;
    uint64_t gen=0;
    bool stop=false;
    void (*fn)(void*,int)=nullptr;
    void* ctx=nullptr;
    std::atomic<int> remaining{0};
    std::array<std::exception_ptr,3> errs{};

    ParallelSubmit(int d0, int d1, int d2): devs{d0,d1,d2} {
        std::atomic<int> ready{0};
        std::array<std::exception_ptr,3> init_err{};
        try {
            for (int k=0;k<3;++k) {
                workers[k]=std::thread([this,k,&ready,&init_err] {
                    try {
                        HIP_OK(hipSetDevice(devs[k]));
                    } catch (...) {
                        init_err[k]=std::current_exception();
                        ready.fetch_add(1,std::memory_order_release);
                        return;
                    }
                    ready.fetch_add(1,std::memory_order_release);
                    uint64_t seen=0;
                    for (;;) {
                        void (*job_fn)(void*,int)=nullptr;
                        void* job_ctx=nullptr;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk,[&]{ return stop || gen!=seen; });
                            if (stop) return;
                            seen=gen;
                            job_fn=fn;
                            job_ctx=ctx;
                        }
                        try {
                            job_fn(job_ctx,devs[k]);
                        } catch (...) {
                            errs[k]=std::current_exception();
                        }
                        remaining.fetch_sub(1,std::memory_order_release);
                    }
                });
            }
        } catch (...) {
            // Some workers may already be joinable if the next spawn fails.
            shutdown();
            throw;
        }
        while (ready.load(std::memory_order_acquire)<3) pause_cpu();
        for (auto& e:init_err) {
            if (e) { shutdown(); std::rethrow_exception(e); }
        }
    }
    void shutdown() {
        { std::lock_guard<std::mutex> lk(mu); stop=true; }
        cv.notify_all();
        for (auto& t:workers) if (t.joinable()) t.join();
    }
    ~ParallelSubmit() { shutdown(); }

    template<class LocalFn>
    void run(void (*remote_fn)(void*,int), void* remote_ctx, LocalFn&& local_fn) {
        errs={};
        remaining.store(3,std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            fn=remote_fn;
            ctx=remote_ctx;
            ++gen;
        }
        cv.notify_all();
        std::exception_ptr local_err;
        try { local_fn(); } catch (...) { local_err=std::current_exception(); }
        while (remaining.load(std::memory_order_acquire)!=0) pause_cpu();
        if (local_err) std::rethrow_exception(local_err);
        for (auto& e:errs) if (e) std::rethrow_exception(e);
    }
};
