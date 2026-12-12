#pragma once
#include <chrono>
#include <array>
#include <cmath>
#include <fstream>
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
// is constructed here. The PP3 return stays private until a causal hit.
class OffloadBody {
    using Clock = std::chrono::steady_clock;
    using Draft = core::dflash2_qwen::Drafter;
    static constexpr int width = core::dflash2_qwen::kWidth;
    static constexpr int taps = core::dflash2_qwen::kTapWidth;
    std::unique_ptr<Draft> body;
    uint16_t *input = nullptr, *output = nullptr, *payload = nullptr;
    cudaStream_t landing{}, consumer_stream{};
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
    bool late=false, causal=false, use=false, exact=false, audit=false;
    size_t wire_bytes() const { return n*width*(exact ? sizeof(float) : sizeof(uint16_t)); }
    int cut=5;
    // After worker join the canonical drafter may consume the scaled payload
    // only on a keyed hit. Any half Inf/NaN falls back to a fresh ask.
    const uint16_t* residual(cudaStream_t consumer) {
        if (!use || !wire || !consumer || (consumer_stream && consumer_stream!=consumer)) return nullptr;
        for (int i=0; i<n*width; ++i) {
            if (exact) {
                if (!std::isfinite(reinterpret_cast<const float*>(output)[i])) return nullptr;
            } else if ((output[i]&0x7c00)==0x7c00) return nullptr;
        }
        const core::OnDevice receiver(3);
        consumer_stream=consumer;
        check(cudaStreamWaitEvent(consumer,arrival[1],0));
        return payload;
    }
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
        const char* kind=std::getenv("STRATA_EXACT14");
        exact=kind!=nullptr;
        audit=exact && !std::strcmp(kind,"check");
        const char* price=std::getenv("STRATA_PRICE14");
        if (exact && ((!audit && std::strcmp(kind,"run")) || !price || std::strcmp(price,"last") ||
                      !std::getenv("STRATA_OFF13_CAUSAL") || std::getenv("STRATA_OFF13_FIT")))
            throw std::invalid_argument("exact tap requires run/check, last, causal, no fit");
        if (const char* arm=std::getenv("STRATA_OFF13_CAUSAL")) {
            causal=true;
            use=std::strcmp(arm,"use")==0;
            const char* fit=std::getenv("STRATA_OFF13_FIT");
            const char* layers=std::getenv("STRATA_OFF13_CUT");
            if (!late || !wire || (!use && std::strcmp(arm,"sham")) || (!exact && !fit) || !layers ||
                *layers<'1' || *layers>'5' || layers[1] || !std::getenv("STRATA_Q4_WIDTH_DIAGNOSTIC") ||
                std::strcmp(std::getenv("STRATA_Q4_WIDTH_DIAGNOSTIC"),"record"))
                throw std::invalid_argument("causal requires adaptive record, eager wire, fit, cut=1..5 and sham/use");
            cut=*layers-'0';
            if (exact) {
                if (cut>3) throw std::invalid_argument("exact cut=1..3");
                body->fit_suffix(nullptr,cut);
                std::fprintf(stderr,"EXACT14_READY %s cut=%d mode=%s fp32=1\n",arm,cut,kind);
            } else {
                std::array<float,8*width> coefficients{};
                std::ifstream in(fit,std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(coefficients.data()),sizeof(coefficients)) || in.peek()!=EOF)
                    throw std::invalid_argument("causal fit size");
                for (float v:coefficients) if (!std::isfinite(v)) throw std::invalid_argument("causal fit nonfinite");
                body->fit_suffix(coefficients.data(),cut);
                std::fprintf(stderr,"CAUSAL13_READY %s cut=%d fit_bytes=%zu adaptive=1\n",arm,cut,sizeof(coefficients));
            }
        }
        if (!exact) check(cudaMallocHost(reinterpret_cast<void**>(&input),128*taps*sizeof(uint16_t)));
        if (late) returned.init();
        if (wire) {
            check(cudaMallocHost(reinterpret_cast<void**>(&output),wire_bytes()));
            const core::OnDevice receiver(3);
            if (late) landed.init();
            check(cudaStreamCreateWithFlags(&landing,cudaStreamNonBlocking));
            for (auto& ev:arrival) check(cudaEventCreate(&ev));
            check(cudaMalloc(&payload,wire_bytes()));
        }
        check(cudaMemGetInfo(&after,&total));
        std::fprintf(stderr,"OFF13_READY %s body_bytes=%zu taps_per_row=%d wire_bytes=%d head=none\n",
                     config,before>after?before-after:0,taps*(exact ? 4 : 2),int(wire*wire_bytes()));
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
        // OffloadBody dies before the canonical drafter. An interrupted ask
        // may still read payload even after the landing DMA has completed.
        // If the consumer cannot be drained, retain PP3 resources until exit.
        if (consumer_stream && cudaStreamSynchronize(consumer_stream)!=cudaSuccess) return;
        for (auto ev:arrival) if (ev) (void)cudaEventDestroy(ev);
        if (landing) (void)cudaStreamDestroy(landing);
        if (landed.host) (void)cudaFreeHost(landed.host);
        if (payload) (void)cudaFree(payload);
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
        if (!exact) pack(host,input,rows*taps);
        pack_ms=elapsed(started);
        body->mirror(exact ? static_cast<const void*>(host) : input,p,rows,exact);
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
    void partial(const uint16_t* mailbox, int64_t p, int rows, int anchor, core::dflash2_qwen::Timing& t, const float* last) {
        if (copied || rows<1 || rows>8) throw std::logic_error("partial staging reuse");
        if (!mode) return;
        const core::OnDevice on(dev);
        returned.reset();
        t.replay=cut;
        body->provisional(mailbox,p,rows,anchor,t,output,last);
        kernels::eager_done(returned.device,body->stream());
    }
    void complete_partial(Clock::time_point deadline) {
        if (!mode) return;
        await(returned.host,1,deadline);
        if (wire) {
            const core::OnDevice receiver(3);
            landed.reset();
            check(cudaEventRecord(arrival[0],landing));
            check(cudaMemcpyAsync(payload,output,wire_bytes(),cudaMemcpyHostToDevice,landing));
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
                check(cudaMemcpyAsync(payload,output,wire_bytes(),cudaMemcpyHostToDevice,landing));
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
