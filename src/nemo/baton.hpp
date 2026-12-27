#pragma once
// Included inside namespace nemo, before head.hpp.
//
// The verified token is one serial chain: S0, S1, S2, S3, four head shards.
// The stock runtime starts each link only after the host saw the previous
// fence, and issues the head to one GPU after another. Here a link is queued
// ahead behind its producer's event, so the GPUs hand over by themselves.
// Same kernels, inputs and stream order; only the host leaves the path.
namespace baton_detail {
__global__ void hold(int* out,long long cycles) {
    const long long start=clock64();
    while (clock64()-start<cycles) {}
    if (!threadIdx.x) *out=1;
}
}
struct Baton {
    struct Streams { hipStream_t stage, fork, target, draft; };
    bool on=false;
    bool follower=false;
    bool gate[4]={};  // stage d may wait on its GPU for stage d-1
    bool shard[4]={}; // head shard d may wait on its GPU for stage 3
    hipEvent_t landed[4]={}; // stage d finished and its edge is visible
    // NEMO_CHAIN_TIMES only. Late: the producer had already landed when its
    // successor was completely queued (or, for the head, about to be).
    long early=0, late=0, heads=0, head_late=0;

    // off (default) | stages | head | all, for same-ELF comparisons.
    static std::string_view mode() {
        const char* p=std::getenv("NEMO_BATON");
        const std::string_view name=p?p:"off";
        if (name!="off" && name!="stages" && name!="head" && name!="all")
            throw std::runtime_error("invalid NEMO_BATON");
        return name;
    }
    Baton()=default;
    Baton(const Baton&)=delete;
    Baton& operator=(const Baton&)=delete;
    ~Baton() {
        for (auto e:landed) if (e) (void)hipEventDestroy(e);
        if (box) (void)hipHostFree(box);
    }
    void open(const std::array<Streams,4>& streams) {
        const auto name=mode();
        if (name=="off") return;
        // Another GPU reads these rows without a host fence in between: use
        // coherent memory rather than the cacheable prefill edges. Only one
        // verified token exists at a time, so one row per edge is enough.
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&box),(4*size_t(wide)+width)*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        for (int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            // Keep the system fence (unlike Fork): it publishes the edge.
            HIP_OK(hipEventCreateWithFlags(&landed[d],hipEventDisableTiming));
            // HIP multiplexes streams over a few hardware queues. A waiting
            // gate stalls every stream behind it, so never gate a queue that
            // concurrent speculative work also uses.
            const auto& s=streams[d];
            int* out=nullptr;
            HIP_OK(hipMalloc(&out,2*sizeof(int)));
            try {
                // Pay the lazy kernel setup before the queue test.
                for (auto stream:{s.stage,s.fork,s.target,s.draft}) {
                    baton_detail::hold<<<1,1,0,stream>>>(out,0);
                    HIP_OK(hipGetLastError());
                    HIP_OK(hipStreamSynchronize(stream));
                }
                gate[d]=name!="head" && d && !shared(d,s.stage,s.draft,out) && !shared(d,s.fork,s.draft,out);
                shard[d]=name!="stages" && !shared(d,s.stage,s.target,out) && !shared(d,s.fork,s.target,out);
            } catch (...) { (void)hipFree(out); throw; }
            HIP_OK(hipFree(out));
        }
        follower=gate[2] && std::getenv("NEMO_D18_FOLLOW");
        on=true;
        std::cerr<<"baton="<<name<<" gates="<<gate[1]<<gate[2]<<gate[3]
                 <<" shards="<<shard[0]<<shard[1]<<shard[2]<<shard[3]<<'\n';
    }
    // Residual after stage d, or the final hidden for d==3.
    float* edge(int d) const { return box+size_t(d)*wide; }
    // Only live in steady cycles, after previous B1 is already committed.
    float* next() const { return edge(3)+width; }
    void follow(int d,hipStream_t consumer) const { HIP_OK(hipStreamWaitEvent(consumer,landed[d],0)); }
    void settle(int d) const { HIP_OK(hipEventSynchronize(landed[d])); }
    bool reached(int d) const {
        const auto status=hipEventQuery(landed[d]);
        if (status==hipErrorNotReady) {
            (void)hipGetLastError(); // must not surface as a launch error
            return false;
        }
        HIP_OK(status);
        return true;
    }
    // Draft picks may share the target shards' hardware queues (GPU 0 has six
    // streams) and always share the copy engines with their gated receipts.
    // Queue the head only after C's last pick, normally >1 ms before S3 ends.
    // If a slow draft misses that, S3 has landed and nothing is left to block.
    template<class F> void quiet(F picked) const {
        if (!(shard[0] || shard[1] || shard[2] || shard[3])) return;
        while (!picked() && !reached(3)) std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
private:
    float* box=nullptr;
    // b finished while a still held its queue => independent queues.
    // A host stall can only report a false positive, which disables a gate.
    bool shared(int d,hipStream_t a,hipStream_t b,int* out) {
        for (int i=0;i<2;++i) {
            baton_detail::hold<<<1,1,0,a>>>(out,1ll<<22);
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(landed[d],a));
            baton_detail::hold<<<1,1,0,b>>>(out+1,0);
            HIP_OK(hipGetLastError());
            HIP_OK(hipStreamSynchronize(b));
            const bool waited=reached(d);
            HIP_OK(hipStreamSynchronize(a));
            if (!waited) return false;
        }
        return true;
    }
};
