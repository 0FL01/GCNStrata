#pragma once
#include <array>
#include "offload_body.hpp"
#include "branch_placement.hpp"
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
    BranchPlacement placement;
    core::Verifier& ver;
    core::Verifier::Submit submitted;
    core::Verifier::LateProbe hooks;
    double helpers{}, submitted_at{}, decision{};
    std::thread worker;
    Clock::time_point start;
    double launch{}, done{}, queued{}, woke{};
    int group_end{};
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
    bool on_time() const { return decision>0 && done<=decision; }
    bool begin(OffloadBody& draft, const int32_t* tokens, int T, int64_t p, int k=0, int predicted=-1) {
        const int gate=draft.gate;
        if (draft.causal && (k<1 || k>T || predicted<0 || predicted>=core::dflash2_qwen::kVocab)) return false;
        if (draft.causal && !placement.prepare()) {
            std::fprintf(stderr,"causal: expected pinned host and independent physical worker CPU\n");
            return false;
        }
        const int rows=draft.causal ? k : T;
        const int anchor=draft.causal ? predicted : tokens[T-1];
        // Sample queue time rather than confusing host wakeup with GPU service.
        // Only same-device events. In the sham the waited stream is drained by
        // the next mirror or teardown; the PP graph is independently fenced.
        const bool enqueue=std::getenv("STRATA_OFF13_QUEUE")!=nullptr;
        if (enqueue && gate != draft.dev) return false;
        std::array<int,4> anchors{};
        for (int i=0; i<4; ++i) anchors[i]=tokens[i%T];
        timing = {};
        decision=0;
        helpers=-1; // odd widths have no target TP4 publication
        uint32_t *box=nullptr, *last=nullptr;
        if (draft.late) {
            box=ver.eager_box();
            if (!box || T<1 || T>8 || worker.joinable()) return false;
            // Single in-flight window. Prior run drained PP2 and finish joined
            // the consumer (including PP0 DMA) before this reset. No captured
            // node resets the box, so first-window and replay flags cannot race.
            if (draft.exact) {
                last=ver.eager_box(3);
                if (!last || last==box) return false;
                // Both owner graphs (including any intervening unprobed
                // window) are drained by run. Reset every possible end,
                // including repeated widths and request boundaries.
                for (int i=1;i<=8;++i) {
                    __atomic_store_n(box+i,0u,__ATOMIC_RELEASE);
                    __atomic_store_n(last+i,0u,__ATOMIC_RELEASE);
                }
            } else __atomic_store_n(box,0u,__ATOMIC_RELEASE);
            hooks.before_helpers=[this,measure=draft.causal]{
                helpers=now();
                if (measure) placement.poll=sched_getcpu();
            };
        }
        for (int i=0; i<4; ++i) {
            const core::OnDevice on(i);
            auto& stage = pp[i];
            stage.submitted = false;
            if (!stage.begin && (cudaEventCreate(&stage.begin)!=cudaSuccess || cudaEventCreate(&stage.end)!=cudaSuccess)) return false;
        }
        submitted = [this,&draft,anchors,p,gate,enqueue,box,last,T,rows,anchor](int dev, cudaStream_t stream) {
            if (dev<0 || dev>=4 || cudaEventRecord(pp[dev].end,stream)!=cudaSuccess) { failed=true; return; }
            pp[dev].submitted = true;
            if (dev!=gate) return;
            queued=now();
            try {
                worker = std::thread([this,&draft,anchors,p,gate,enqueue,box,last,T,rows,anchor] {
                    try {
                        if (draft.causal) placement.pin();
                        woke=now();
                        if (box) {
                            const auto deadline=Clock::now()+std::chrono::seconds(5);
                            if (last) {
                                // MICRO4 even groups have two rows. Odd widths
                                // may use a different partition; wait for T.
                                const int end=T%2 ? T : (rows+1)/2*2;
                                group_end=end;
                                OffloadBody::await(box+end,T,deadline);
                                OffloadBody::await(last+end,T,deadline);
                            } else OffloadBody::await(box,T,deadline);
                            launch=now();
                            if (draft.causal) {
                                placement.at_ready=sched_getcpu();
                                placement.cpu_start=BranchPlacement::cpu_ms();
                            }
                            draft.partial(reinterpret_cast<const uint16_t*>(box+16),p,rows,anchor,timing,last ? reinterpret_cast<const float*>(last+16) : nullptr);
                            submitted_at=now();
                            if (draft.causal) placement.cpu_submit=BranchPlacement::cpu_ms();
                            draft.complete_partial(deadline);
                            done=now();
                            if (draft.causal) {
                                placement.cpu_done=BranchPlacement::cpu_ms();
                                placement.at_done=BranchPlacement::singleton();
                            }
                            return;
                        }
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
    void accepted() {
        decision=now();
        ver.observe_submit(nullptr);
    }
    double exposed_ms=0;
    bool finish(bool ok, int T, int64_t p, const OffloadBody& draft) {
        const double join_start=now();
        const double verify=decision ? decision : join_start;
        ver.observe_submit(nullptr);
        if (!worker.joinable()) return false;
        worker.join();
        if (!ok || failed) return false;
        const double joined_worker=now();
        exposed_ms=joined_worker-join_start;
        if (draft.causal) {
            const auto& c=placement;
            if (!c.valid(helpers>=0)) { std::fprintf(stderr,"causal: branch CPU placement changed\n"); return false; }
            std::fprintf(stderr,"PIN13 %lld %d %d %d %d %d %ld %ld %ld %ld %.6f %.6f %.6f %.6f\n",
                         (long long)p,T,c.host,c.poll,c.at_ready,c.at_done,c.main_core.pkg,c.main_core.core,
                         c.branch_core.pkg,c.branch_core.core,submitted_at-launch,c.cpu_submit-c.cpu_start,
                         done-launch,c.cpu_done-c.cpu_start);
        }
        if (draft.late) {
            if (draft.exact) std::fprintf(stderr,"TAP14 %lld %d %d %d %.6f %.6f %d\n",
                (long long)p,T,draft.cut,group_end,done-launch,verify-launch,int(on_time()));
            if ((T%2==0) != (helpers>=0)) return false;
            float dma=0,encode=0;
            try { draft.partial_times(timing,dma,encode); }
            catch (const std::exception& e) { std::fprintf(stderr,"late timing: %s\n",e.what()); return false; }
            std::fprintf(stderr,"EAGER13 %lld %d %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %d %d\n",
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
