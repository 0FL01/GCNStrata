#pragma once
// Included inside namespace nemo, before Session. Host ownership of the pass
// that outlives its cycle (see trail.hpp). Exactly one thread issues stage 0
// at any time: whoever takes over first joins task.

// Read once. Unset or 0 keeps every D18 fence, thread and receipt.
const char* const d19_value=std::getenv("NEMO_D19_FAST");
const std::string_view d19_name=d19_value ? d19_value : "0";
const bool d19_fast=d19_name=="1";
// Everything lane C still needs after decode() has returned.
struct Follower {
    std::promise<void> ready;  // the locals of decode() are no longer in use
    bool armed=false;          // banks reserved, stage 0 still to be issued
    int id=-1, pos=0;
    engram::Context path;
};
struct Late {
    bool on=false;
    bool active=false;         // task may still be issuing stage 0 of C
    bool cut=false;            // the last pass was abandoned part way
    std::shared_future<int> task;
    std::atomic<int> order{trail::Run};
    float* rows=nullptr;       // coherent stage-0 edges, by position % 3
    hipEvent_t landed[2]={};   // the edge of C is visible, by position % 2
    hipEvent_t mark[trail::lead]={};
    hipEvent_t parked=nullptr; // first half of stage 2 for B (stream order suffices)
    // NEMO_CHAIN_TIMES. exposed: GPU 0 still owed C when the next ID was known.
    long runs=0, exposed[2]={}, cuts=0, blocks=0, redone=0;
    double wait_ms=0;

    Late()=default;
    Late(const Late&)=delete;
    Late& operator=(const Late&)=delete;
    ~Late() {
        for (auto e:landed) if (e) (void)hipEventDestroy(e);
        for (auto e:mark) if (e) (void)hipEventDestroy(e);
        if (parked) (void)hipEventDestroy(parked);
        if (rows) (void)hipHostFree(rows);
    }
    void open() {
        // Consumed after an event, not a stream fence: needs coherent memory.
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&rows),3*size_t(wide)*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        HIP_OK(hipSetDevice(0));
        for (auto& e:landed) HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableTiming)); // publishes the edge
        for (auto& e:mark) HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableTiming|hipEventDisableSystemFence));
        HIP_OK(hipSetDevice(2));
        HIP_OK(hipEventCreateWithFlags(&parked,hipEventDisableTiming|hipEventDisableSystemFence));
        on=true;
    }
    static bool reached(hipEvent_t e) {
        const auto status=hipEventQuery(e);
        if (status==hipErrorNotReady) {
            (void)hipGetLastError(); // must not surface as a launch error
            return false;
        }
        HIP_OK(status);
        return true;
    }
    // Join the issuing thread. Its GPU work may still be running.
    void join(int how) {
        if (!active) return;
        order=how;
        active=false;
        const auto pass=std::move(task);
        task=std::shared_future<int>();
        pass.wait();
        order=trail::Run;
        (void)pass.get();
    }
    void report() const {
        std::cerr<<"d19 trail n="<<runs<<" exposed_hit="<<exposed[1]<<" exposed_miss="<<exposed[0]
                 <<" cuts="<<cuts<<" blocks_saved="<<blocks<<" redone="<<redone
                 <<" b_wait_ms="<<wait_ms/std::max(1l,runs)<<std::endl;
    }
};
