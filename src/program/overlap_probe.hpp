#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <stdexcept>

namespace strata::program {
// Single-request PP4 experiment, NOT a lookahead proposer. The pending anchor and
// committed prefix are known. Previous real ask finished and its result is copied
// out. This worker exclusively borrows the idle drafter (including TP4 scratch)
// until join. No context writes, no pending tap reads, no result publication.
class OverlapProbe {
    using Clock = std::chrono::steady_clock;
    struct Stamp { cudaEvent_t begin{}, end{}; float ms{}; bool submitted{}; } pp[4];
    core::Verifier& ver;
    core::Verifier::Submit submitted;
    std::thread worker;
    Clock::time_point start;
    double launch{}, done{};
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
            cudaEventDestroy(pp[i].begin);
            if (pp[i].end) cudaEventDestroy(pp[i].end);
        }
    }
    bool begin(core::dflash2_qwen::Drafter& draft, int anchor, int64_t p, int gate, int mode) {
        timing = {};
        timing.replay = mode;
        for (int i=0; i<4; ++i) {
            const core::OnDevice on(i);
            auto& stage = pp[i];
            stage.submitted = false;
            if (!stage.begin && (cudaEventCreate(&stage.begin)!=cudaSuccess || cudaEventCreate(&stage.end)!=cudaSuccess)) return false;
        }
        submitted = [this,&draft,anchor,p,gate,mode](int dev, cudaStream_t stream) {
            if (dev<0 || dev>=4 || cudaEventRecord(pp[dev].end,stream)!=cudaSuccess) { failed=true; return; }
            pp[dev].submitted = true;
            if (dev!=std::max(0,gate)) return;
            try {
                worker = std::thread([this,&draft,anchor,p,gate,mode] {
                    try {
                        if (gate>=0) {
                            const core::OnDevice on(gate);
                            if (cudaEventSynchronize(pp[gate].end)!=cudaSuccess) { failed=true; return; }
                        }
                        launch = now();
                        if (mode>=0) (void)draft.ask(anchor,p,8,&timing);
                        done = now();
                    } catch (const std::exception& e) {
                        std::fprintf(stderr,"overlap replay: %s\n",e.what());
                        failed=true;
                    }
                });
            } catch (...) { failed=true; }
        };
        ver.observe_submit(&submitted);
        start = Clock::now();
        for (int i=0; i<4; ++i) {
            const core::OnDevice on(i);
            if (cudaEventRecord(pp[i].begin,ver.owner_stream(i))!=cudaSuccess) return false;
        }
        return true;
    }
    bool finish(bool ok, int T, int64_t p, int gate, int mode) {
        const double verify = now();
        ver.observe_submit(nullptr);
        if (!worker.joinable()) return false;
        worker.join();
        const double joined = now();
        if (!ok || failed) return false;
        for (int i=0; i<4; ++i) {
            const core::OnDevice on(i);
            auto& stage = pp[i];
            if (!stage.submitted || cudaEventElapsedTime(&stage.ms,stage.begin,stage.end)!=cudaSuccess) return false;
        }
        const auto& l = timing.layer_ms;
        std::fprintf(stderr,"OV13 %lld %d %d %d %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f\n",
            (long long)p,T,gate,mode,verify,joined,launch,done,pp[0].ms,pp[1].ms,pp[2].ms,pp[3].ms,
            timing.layers_ms,timing.head_ms,timing.selector_ms,l[0],l[1],l[2],l[3],l[4],l[5]);
        return true;
    }
};
} // namespace strata::program
