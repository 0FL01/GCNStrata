#pragma once

#include "strata/program/mtp_prefill_schedule.hpp"
#include "strata/core/mtp.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace strata::program::mtp_schedule {

// Owns only a stable FP32 snapshot, not model weights, session state or streams.
// Declared before Pipeline; root Prefill's completion hook retires every callback
// before either object can be destroyed. No GPU allocation occurs in a request.
class DeviceBackend {
    core::MtpDrafter& mtp_;
    float* snapshot_=nullptr;
    const float* source_=nullptr;
    int device_=-1;
    bool trace_=false;
    cudaEvent_t begin_=nullptr,end_=nullptr;
    bool interval_=false;
    double gpu_interval_ms_=0;
    uint64_t ready_before_wait_=0,notready_before_wait_=0,intervals_=0;
    int64_t first_=0;
    using Clock=std::chrono::steady_clock;
    double snapshot_ms_=0, enqueue_ms_=0, wait_ms_=0;

    static double elapsed(Clock::time_point t) {
        return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
    }
    [[noreturn]] static void fatal(const char* operation, cudaError_t rc) {
        std::fprintf(stderr,"MTP prefill pipe: device failure at %s: %s\n",operation,cudaGetErrorString(rc));
        std::fflush(stderr);std::fflush(stdout);std::_Exit(1);
    }
    static void check(cudaError_t rc,const char* operation) {
        if(rc!=cudaSuccess) fatal(operation,rc);
    }
public:
    class Owner {
        int previous_=-1;
    public:
        explicit Owner(int device) {
            check(cudaGetDevice(&previous_),"owner query");
            check(cudaSetDevice(device),"owner selection");
        }
        ~Owner() {check(cudaSetDevice(previous_),"owner restore");}
        Owner(const Owner&)=delete;
        Owner& operator=(const Owner&)=delete;
    };
    explicit DeviceBackend(core::MtpDrafter& mtp):mtp_(mtp) {}
    DeviceBackend(const DeviceBackend&)=delete;
    DeviceBackend& operator=(const DeviceBackend&)=delete;
    [[noreturn]] void unretired() const {
        std::fprintf(stderr,"MTP prefill pipe: destruction with an active completion obligation\n");
        std::fflush(stderr);std::fflush(stdout);std::_Exit(1);
    }
    ~DeviceBackend() {
        if(!snapshot_) return;
        const Owner on(device_);
        check(cudaStreamSynchronize(mtp_.stream()),"destruction drain");
        if(begin_) check(cudaEventDestroy(begin_),"begin event free");
        if(end_) check(cudaEventDestroy(end_),"end event free");
        check(cudaFree(snapshot_),"snapshot free");
    }
    bool prepare(const float* source,int64_t capacity,int device,Mode mode,bool trace,std::string& err) {
        if(mode==Mode::off) return true;
        if(snapshot_ || !source || capacity!=kRows || device!=3 || mtp_.device()!=device ||
           mtp_.max_t()!=4 || mtp_.prefill_group()!=8 || !mtp_.stream()) {
            err="MTP prefill pipe: invalid owned residual binding";return false;
        }
        const auto t0=Clock::now();
        const Owner on(device);
        size_t before=0,after=0,total=0;
        check(cudaMemGetInfo(&before,&total),"startup memory before");
        const cudaError_t rc=cudaMalloc(reinterpret_cast<void**>(&snapshot_),kBytes);
        if(rc!=cudaSuccess) {err=std::string("MTP prefill pipe: 128MiB snapshot allocation: ")+cudaGetErrorString(rc);return false;}
        device_=device;source_=source;trace_=trace;
        if(trace_) {
            check(cudaEventCreate(&begin_),"begin event allocation");
            check(cudaEventCreate(&end_),"end event allocation");
        }
        if(!mtp_.reserve_prefill(kRows,err,true)) return false;
        check(cudaStreamSynchronize(mtp_.stream()),"startup capture drain");
        check(cudaMemGetInfo(&after,&total),"startup memory after");
        std::fprintf(stderr,"MTP_SCHEDULE_STARTUP v=1 mode=%d device=%d capacity_rows=4096 width=8192 "
                     "snapshot_bytes=%zu max_t=4 prefill_group=8 free_before=%llu free_after=%llu "
                     "startup_ms=%.6f\n",int(mode),device_,kBytes,
                     (unsigned long long)before,(unsigned long long)after,elapsed(t0));
        return true;
    }
    void begin() {
        snapshot_ms_=enqueue_ms_=wait_ms_=gpu_interval_ms_=0;
        ready_before_wait_=notready_before_wait_=intervals_=0;
        first_=mtp_.first_needed();
    }
    bool snapshot(const float* source,int64_t rows,int64_t pos,uint64_t& bytes,std::string& err) {
        bytes=0;
        if(!snapshot_ || source!=source_ || rows<1 || rows>kRows || pos<0 || first_!=mtp_.first_needed() ||
           pos>std::numeric_limits<int64_t>::max()-rows) {
            err="MTP prefill pipe: residual binding or extent changed";return false;
        }
        const Owner on(device_);
        const int64_t offset=first_input(rows,pos,first_);
        bytes=size_t(rows-offset)*kWidth*sizeof(float);
        const auto t0=trace_ ? Clock::now() : Clock::time_point{};
        if(bytes) {
            check(cudaMemcpyAsync(snapshot_+size_t(offset)*kWidth,source+size_t(offset)*kWidth,
                                  size_t(bytes),cudaMemcpyDeviceToDevice,mtp_.stream()),"residual snapshot");
            // Source m.R may be overwritten as soon as on_chunk returns. Only
            // the new copy is waited here; the original graphs follow below.
            check(cudaStreamSynchronize(mtp_.stream()),"source release");
        }
        if(trace_) snapshot_ms_+=elapsed(t0);
        return true;
    }
    bool enqueue(const int32_t* tokens,int64_t rows,int64_t pos,std::string& err) {
        const Owner on(device_);
        const auto t0=trace_ ? Clock::now() : Clock::time_point{};
        interval_=false;
        if(trace_) check(cudaEventRecord(begin_,mtp_.stream()),"consumer interval begin");
        const bool ok=mtp_.prefill(snapshot_,tokens,rows,pos,err,false);
        if(trace_ && ok) {
            check(cudaEventRecord(end_,mtp_.stream()),"consumer interval end");
            interval_=true;
        }
        if(trace_) enqueue_ms_+=elapsed(t0);
        return ok;
    }
    bool wait(std::string&) {
        const Owner on(device_);
        const auto t0=trace_ ? Clock::now() : Clock::time_point{};
        if(trace_) {
            const cudaError_t ready=cudaStreamQuery(mtp_.stream());
            if(ready==cudaSuccess) ++ready_before_wait_;
            else if(ready==cudaErrorNotReady) ++notready_before_wait_;
            else check(ready,"consumer completion query");
        }
        check(cudaStreamSynchronize(mtp_.stream()),"consumer completion");
        if(interval_) {
            float ms=0;
            check(cudaEventElapsedTime(&ms,begin_,end_),"consumer interval elapsed");
            gpu_interval_ms_+=ms;++intervals_;interval_=false;
        }
        if(trace_) wait_ms_+=elapsed(t0);
        return true;
    }
    void report(Mode mode,const Counters& c,bool ok,bool pending,bool active) const {
        if(!trace_) return;
        std::fprintf(stderr,"MTP_SCHEDULE v=1 run=%llu request=%llu mode=%d device=%d pos=%lld requested_rows=%lld first_needed=%lld "
                     "queued_rows=%lld completed_rows=%lld submitted=%llu published=%llu "
                     "copy_bytes=%llu drains=%llu forced_sync=%llu pending=%d active=%d "
                     "host_snapshot_ms=%.6f host_enqueue_ms=%.6f host_consumer_wait_ms=%.6f "
                     "gpu_interval_ms=%.6f intervals=%llu ready_before_wait=%llu notready_before_wait=%llu "
                     "frontier=%s status=%s\n",
                     (unsigned long long)c.run,(unsigned long long)c.request,int(mode),device_,
                     (long long)c.begin,(long long)c.requested,(long long)first_,
                     (long long)(c.queued-c.begin),(long long)(c.completed-c.begin),
                     (unsigned long long)c.submitted,(unsigned long long)c.published,
                     (unsigned long long)c.copy_bytes,(unsigned long long)c.drains,
                     (unsigned long long)c.forced_sync,int(pending),int(active),
                     snapshot_ms_,enqueue_ms_,wait_ms_,gpu_interval_ms_,(unsigned long long)intervals_,
                     (unsigned long long)ready_before_wait_,(unsigned long long)notready_before_wait_,
                     c.completed==c.begin+c.requested ? "full" : "partial",ok ? "drained" : "failed");
    }
};

} // namespace strata::program::mtp_schedule
