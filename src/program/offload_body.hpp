#pragma once
#include <chrono>
#include <cstring>
#include <thread>
#include <cstdio>
#include <memory>
#include <stdexcept>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace strata::program {
// This object is distinct from the committed GPU3 drafter. No head or selector
// is constructed here, and even the optional PP3 return lands in a dead buffer.
class OffloadBody {
    using Clock = std::chrono::steady_clock;
    using Draft = core::dflash2_qwen::Drafter;
    static constexpr int width = core::dflash2_qwen::kWidth;
    static constexpr int taps = core::dflash2_qwen::kTapWidth;
    std::unique_ptr<Draft> body;
    uint16_t *input = nullptr, *output = nullptr, *discard = nullptr;
    cudaStream_t landing{};
    cudaEvent_t arrival[2]{};
    struct Completion {
        uint32_t *host=nullptr, *device=nullptr;
        void init() {
            check(hipHostMalloc((void**)&host,64,hipHostMallocMapped | hipHostMallocCoherent));
            check(cudaHostGetDevicePointer((void**)&device,host,0));
        }
        void reset() const { __atomic_store_n(host,0u,__ATOMIC_RELEASE); }
    } returned, landed;
    int copied = 0;
    Clock::time_point started;
    double pack_ms = 0, submit_ms = 0;
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
#if defined(__x86_64__) && defined(__GNUC__)
    __attribute__((target("avx,f16c")))
    static void pack(const float* src, uint16_t* dst, int n) {
        for (int i=0; i<n; i+=8)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+i), _mm256_cvtps_ph(_mm256_loadu_ps(src+i),0));
    }
#else
    static void pack(const float*, uint16_t*, int) { throw std::runtime_error("F16C required"); }
#endif
public:
    bool late=false;
    int dev=-1, gate=-1, mode=-1, n=0, passes=0, wire=0;
    void init(const char* config, const char* path, const std::string& target) {
        char extra;
        if (std::sscanf(config,"%d:%d:%d:%d:%d:%d%c",&dev,&gate,&mode,&n,&passes,&wire,&extra)!=6 ||
            (dev!=0 && dev!=1) || gate<dev || gate>2 || (mode!=0 && mode!=5 && mode!=6) ||
            (n!=4 && n!=8) || (passes!=1 && passes!=4) || (wire!=0 && wire!=1) || (!mode && wire))
            throw std::invalid_argument("OFF13 dev:gate:layers:B:serial:wire expected");
#if defined(__x86_64__) && defined(__GNUC__)
        if (!__builtin_cpu_supports("f16c")) throw std::runtime_error("F16C required");
#endif
        late=std::getenv("STRATA_OFF13_EAGER")!=nullptr;
        if (late && (dev!=0 || gate!=2 || (mode && mode!=5) || n!=8 || passes!=1 ||
                     std::getenv("STRATA_OFF13_QUEUE") || std::getenv("STRATA_OFF13_DEFER")))
            throw std::invalid_argument("late probe requires PP2 -> PP0 single B8");
        const core::OnDevice on(dev);
        size_t before=0, after=0, total=0;
        check(cudaMemGetInfo(&before,&total));
        core::dflash2_qwen::Borrow options;
        options.host_embed=true;
        options.body_only=true;
        body=std::make_unique<Draft>(path,target,dev,options);
        check(cudaMallocHost(reinterpret_cast<void**>(&input),128*taps*sizeof(uint16_t)));
        if (late) returned.init();
        if (wire) {
            check(cudaMallocHost(reinterpret_cast<void**>(&output),n*width*sizeof(uint16_t)));
            const core::OnDevice receiver(3);
            if (late) landed.init();
            check(cudaStreamCreateWithFlags(&landing,cudaStreamNonBlocking));
            for (auto& ev:arrival) check(cudaEventCreate(&ev));
            check(cudaMalloc(&discard,n*width*sizeof(uint16_t)));
        }
        check(cudaMemGetInfo(&after,&total));
        std::fprintf(stderr,"OFF13_READY %s body_bytes=%zu taps_per_row=%d wire_bytes=%d head=none\n",
                     config,before>after?before-after:0,taps*2,wire*n*width*2);
    }
    ~OffloadBody() {
        if (body) {
            const core::OnDevice on(dev);
            if (cudaStreamSynchronize(body->stream())!=cudaSuccess) return;
            if (returned.host) (void)cudaFreeHost(returned.host);
            body.reset();
        }
        const core::OnDevice receiver(3);
        if (landing && cudaStreamSynchronize(landing)!=cudaSuccess) return;
        for (auto ev:arrival) if (ev) (void)cudaEventDestroy(ev);
        if (landing) (void)cudaStreamDestroy(landing);
        if (landed.host) (void)cudaFreeHost(landed.host);
        if (discard) (void)cudaFree(discard);
        if (input) (void)cudaFreeHost(input);
        if (output) (void)cudaFreeHost(output);
    }
    void reset() { body->reset(); }
    void enqueue_after(cudaEvent_t ready) {
        const core::OnDevice on(dev);
        check(cudaStreamWaitEvent(body->stream(),ready,0));
    }
    // Queue in parallel with GPU3's ordinary context update. Await the private
    // encode only after the canonical stream drains, before staging reuse.
    void mirror(const float* host, int64_t p, int rows) {
        if (copied || rows<1 || rows>128) throw std::logic_error("mirror staging reuse");
        started=Clock::now();
        pack(host,input,rows*taps);
        pack_ms=elapsed(started);
        body->mirror(input,p,rows);
        submit_ms=elapsed(started);
        copied=rows;
    }
    void drain(bool initial) {
        const auto start=Clock::now();
        float dma=0, encode=0;
        body->mirror_done(dma,encode);
        const double wait=elapsed(start);
        std::fprintf(stderr,"MIR13 %d %d %.6f %.6f %.6f %.6f %.6f %.6f\n",int(initial),copied,
                     pack_ms,submit_ms,dma,encode,wait,elapsed(started));
        copied=0;
    }
    // No HIP query or GPU wait in the coupled window. A signaled stream
    // has passed its DMA and final timing event before releasing the CPU.
    static void await(const uint32_t* word, uint32_t expected, Clock::time_point deadline) {
        unsigned polls=0;
        while (__atomic_load_n(word,__ATOMIC_ACQUIRE)!=expected) {
            if (!(++polls & 4095u) && Clock::now()>=deadline)
                throw std::runtime_error("eager probe timeout");
#if defined(__x86_64__)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
    }
    void partial(const uint16_t* mailbox, int64_t p, int rows, int anchor, core::dflash2_qwen::Timing& t) {
        if (copied || rows<1 || rows>8) throw std::logic_error("partial staging reuse");
        if (!mode) return;
        const core::OnDevice on(dev);
        returned.reset();
        t.replay=5;
        body->provisional(mailbox,p,rows,anchor,t,output);
        kernels::eager_done(returned.device,body->stream());
    }
    void complete_partial(Clock::time_point deadline) {
        if (!mode) return;
        await(returned.host,1,deadline);
        if (wire) {
            const core::OnDevice receiver(3);
            landed.reset();
            check(cudaEventRecord(arrival[0],landing));
            check(cudaMemcpyAsync(discard,output,n*width*sizeof(uint16_t),cudaMemcpyHostToDevice,landing));
            check(cudaEventRecord(arrival[1],landing));
            kernels::eager_done(landed.device,landing);
            await(landed.host,1,deadline);
        }
    }
    void partial_times(core::dflash2_qwen::Timing& t, float& dma, float& encode) const {
        if (!mode) return;
        body->drain_body(t,wire,true);
        body->provisional_times(dma,encode);
        if (wire) {
            const core::OnDevice receiver(3);
            float upload=0;
            check(cudaEventElapsedTime(&upload,arrival[0],arrival[1]));
            t.selector_ms=upload;
        }
    }
    bool defer() const {
        return mode && !wire && passes==1 && std::getenv("STRATA_OFF13_DEFER");
    }
    bool drain(core::dflash2_qwen::Timing& t) const {
        const core::OnDevice on(dev);
        auto status=cudaStreamQuery(body->stream());
        if (status!=cudaSuccess && status!=cudaErrorNotReady) check(status);
        body->drain_body(t,false);
        return status==cudaSuccess;
    }
    void run(const std::array<int,4>& anchors, int64_t p, core::dflash2_qwen::Timing& sum) {
        if (!mode) return;
        if (defer()) {
            sum.replay=mode;
            body->replay_body(anchors[0],p,n,sum,nullptr,true);
            return;
        }
        for (int j=0; j<passes; ++j) {
            core::dflash2_qwen::Timing t{};
            t.replay=mode;
            body->replay_body(anchors[j],p,n,t,output);
            sum.layers_ms+=t.layers_ms;
            for (int i=0; i<mode; ++i) sum.layer_ms[i]+=t.layer_ms[i];
            if (wire) {
                // Host bounce, no peer access/PP3 kernels, never write real head input.
                const core::OnDevice receiver(3);
                check(cudaEventRecord(arrival[0],landing));
                check(cudaMemcpyAsync(discard,output,n*width*sizeof(uint16_t),cudaMemcpyHostToDevice,landing));
                check(cudaEventRecord(arrival[1],landing));
                check(cudaEventSynchronize(arrival[1]));
                float dma=0;
                check(cudaEventElapsedTime(&dma,arrival[0],arrival[1]));
                sum.total_ms+=t.total_ms;
                sum.selector_ms+=dma;
            }
        }
    }
};
} // namespace strata::program
