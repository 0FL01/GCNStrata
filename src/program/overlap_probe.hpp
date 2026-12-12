#pragma once
#include <array>
#include "offload_body.hpp"
#include <atomic>
#include <chrono>
#include <thread>
#include <stdexcept>

namespace strata::program {
// Host worker waits on the selected owner graph-end event. No GPU wait
// kernel or head helper; the private half-context mirror is already fenced.
class OverlapProbe {
    using Clock = std::chrono::steady_clock;
    struct Stamp { cudaEvent_t begin{}, end{}; float ms{}; bool submitted{}; } pp[4];
    core::Verifier& ver;
    core::Verifier::Submit submitted;
    core::Verifier::LateProbe hooks;
    double helpers{}, submitted_at{};
    std::thread worker;
    Clock::time_point start;
    double launch{}, done{}, queued{}, woke{};
    std::atomic<bool> failed{false};
    core::dflash2_qwen::Timing timing{};
    double now() const { return std::chrono::duration<double, std::milli>(Clock::now()-start).count(); }
public:
    explicit OverlapProbe(core::Verifier& v) : ver(v) {}
    ~OverlapProbe() {
        ver.observe_submit(nullptr);
        if (worker.joinable()) worker.join();
        for (int i=0; i<4; ++i) if (pp[i].begin) {
            const core::OnDevice on(i);
            (void)cudaEventDestroy(pp[i].begin);
            if (pp[i].end) (void)cudaEventDestroy(pp[i].end);
        }
    }
    bool begin(OffloadBody& draft, const int32_t* tokens, int T, int64_t p) {
        const int gate=draft.gate;
        // Sample queue time rather than confusing host wakeup with GPU service.
        // Only same-device events. In the sham the waited stream is drained by
        // the next mirror or teardown; the PP graph is independently fenced.
        const bool enqueue=std::getenv("STRATA_OFF13_QUEUE")!=nullptr;
        if (enqueue && gate != draft.dev) return false;
        std::array<int,4> anchors{};
        for (int i=0; i<4; ++i) anchors[i]=tokens[i%T];
        timing = {};
        helpers=-1; // odd widths have no target TP4 publication
        if (draft.late) {
            if (T<1 || T>8) return false;
            hooks.before_helpers=[this]{ helpers=now(); };
            // Called on the PP2 owner only AFTER this epoch's sink event record.
            // The ring cannot be reused until finish joins this worker.
            hooks.staged=[this,&draft,p,T,anchor=tokens[T-1]](cudaEvent_t ev) {
                if (worker.joinable()) { failed=true; return; }
                queued=now();
                try {
                    worker=std::thread([this,&draft,p,T,anchor,ev] {
                        try {
                            woke=now();
                            const auto deadline=Clock::now()+std::chrono::seconds(5);
                            {
                                const core::OnDevice on(2);
                                OffloadBody::await([&]{return cudaEventQuery(ev);},deadline);
                            }
                            launch=now();
                            draft.partial(p,T,anchor,timing);
                            submitted_at=now();
                            draft.complete_partial(deadline);
                            done=now();
                        } catch (const std::exception& e) {
                            std::fprintf(stderr,"late replay: %s\n",e.what());
                            failed=true;
                        }
                    });
                } catch (...) { failed=true; }
            };
        }
        for (int i=0; i<4; ++i) {
            const core::OnDevice on(i);
            auto& stage = pp[i];
            stage.submitted = false;
            if (!stage.begin && (cudaEventCreate(&stage.begin)!=cudaSuccess || cudaEventCreate(&stage.end)!=cudaSuccess)) return false;
        }
        submitted = [this,&draft,anchors,p,gate,enqueue](int dev, cudaStream_t stream) {
            if (dev<0 || dev>=4 || cudaEventRecord(pp[dev].end,stream)!=cudaSuccess) { failed=true; return; }
            pp[dev].submitted = true;
            if (draft.late || dev!=gate) return;
            queued=now();
            try {
                worker = std::thread([this,&draft,anchors,p,gate,enqueue] {
                    try {
                        woke=now();
                        {
                            const core::OnDevice on(gate);
                            if (enqueue) draft.enqueue_after(pp[gate].end);
                            else if (cudaEventSynchronize(pp[gate].end)!=cudaSuccess) { failed=true; return; }
                        }
                        launch = now();
                        draft.run(anchors,p,timing);
                        done = now();
                    } catch (const std::exception& e) {
                        std::fprintf(stderr,"overlap replay: %s\n",e.what());
                        failed=true;
                    }
                });
            } catch (...) { failed=true; }
        };
        ver.observe_submit(&submitted,draft.late ? &hooks : nullptr);
        start = Clock::now();
        for (int i=0; i<4; ++i) {
            const core::OnDevice on(i);
            if (cudaEventRecord(pp[i].begin,ver.owner_stream(i))!=cudaSuccess) return false;
        }
        return true;
    }
    bool finish(bool ok, int T, int64_t p, const OffloadBody& draft) {
        const double verify = now();
        ver.observe_submit(nullptr);
        if (!worker.joinable()) return false;
        worker.join();
        if (!ok || failed) return false;
        const double joined_worker=now();
        if (draft.late) {
            if ((T%2==0) != (helpers>=0)) return false;
            float dma=0,encode=0;
            try { draft.partial_times(timing,dma,encode); }
            catch (const std::exception& e) { std::fprintf(stderr,"late timing: %s\n",e.what()); return false; }
            std::fprintf(stderr,"LATE13 %lld %d %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %d %d\n",
                         (long long)p,T,launch,submitted_at,done,helpers,verify,joined_worker,dma,encode,
                         timing.layers_ms,timing.total_ms,timing.selector_ms,helpers<0 ? -1 : int(done<=helpers),int(done<=verify));
        }
        if (draft.defer()) {
            try {
                // No completion timestamp for already finished device work.
                // Censor at verify; late rows include host drain overhead.
                const bool ready=draft.drain(timing);
                std::fprintf(stderr,"DEFER13 %d %.5f\n",int(ready),done);
                done=ready ? verify : now();
            } catch (...) { return false; }
        }
        const double joined = draft.late ? joined_worker : now();
        for (int i=0; i<4; ++i) {
            const core::OnDevice on(i);
            auto& stage = pp[i];
            if (!stage.submitted || cudaEventElapsedTime(&stage.ms,stage.begin,stage.end)!=cudaSuccess) return false;
        }
        const auto& l = timing.layer_ms;
        std::fprintf(stderr,"OFF13 %lld %d %d %d %d %d %d %d %.5f %.5f %.5f %.5f %.5f %.5f "
                     "%.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f\n",
            (long long)p,T,draft.dev,draft.gate,draft.mode,draft.n,draft.passes,draft.wire,
            verify,joined,queued,woke,launch,done,pp[0].ms,pp[1].ms,pp[2].ms,pp[3].ms,
            timing.layers_ms,timing.total_ms,timing.selector_ms,l[0],l[1],l[2],l[3],l[4],l[5]);
        return true;
    }
};
} // namespace strata::program
