#pragma once
// Included inside nemo, after moe.hpp. Routed experts of a block may live on
// another card: same kernels and weights, hence the same bits, but the route
// no longer competes with the mixer for the block's own HBM. The shared expert
// stays home. Edges are 12 KiB rows through pinned host memory (no P2P across
// the host's PCIe switches) ordered by cross-device events.
//
// Every wait is queued after its event was recorded, so dependencies only point
// back in enqueue order and cannot form a cycle, even on one hardware queue.
// Sharing still costs time: a route waiting for another card would block an
// unrelated stream behind it. ROCclr shares queues beyond GPU_MAX_HW_QUEUES
// (default 4), hence the explicit lab requirement below.
__global__ void relay(float4* __restrict__ dst, const float4* __restrict__ src, int count) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<count) dst[i]=src[i];
}

namespace remote_detail {
// Memory-neutral owner per block, from tools/think_cpu/robust.py; -1 keeps home.
constexpr std::array<signed char,44> owner{
#include "remote_map.inc"
};
constexpr bool balanced() {
    int n[4]={};
    for (int i=0;i<44;++i) {
        const auto& b=architecture::graph.blocks[i];
        if (owner[i]<-1 || owner[i]>3 || (owner[i]>=0 && !b.moe)) return false;
        if (owner[i]>=0) { ++n[owner[i]]; --n[b.device]; }
    }
    return !n[0] && !n[1] && !n[2] && !n[3];
}
static_assert(balanced(),"remote map must keep every card's bank count");
constexpr int queues=12; // default + stage + fork + two heads + MTP + batch + three links, rounded up
inline bool enabled() {
    static const bool on=[] {
        const char* p=std::getenv("NEMO_REMOTE_ROUTE");
        if (!p || std::string_view(p)!="1") return false;
        const char* q=std::getenv("GPU_MAX_HW_QUEUES");
        if (!q || std::atoi(q)<queues) throw std::runtime_error("NEMO_REMOTE_ROUTE requires GPU_MAX_HW_QUEUES>=12");
        return true;
    }();
    return on;
}
inline int home_or(int block) {
    const int d=architecture::graph.blocks[block].device;
    return enabled() && owner[block]>=0 ? owner[block] : d;
}
} // namespace remote_detail

// Per owner card: workspace and stream for whole prefill tiles. One tile at a
// time; single-token requests use per-link streams and per-block buffers.
struct RouteHost {
    int device;
    float *scratch=nullptr, *input=nullptr;
    hipStream_t stream{};
    std::mutex busy;
    explicit RouteHost(int d): device(d) {
        HIP_OK(hipSetDevice(d));
        HIP_OK(hipMalloc(&scratch,sizeof(moe_detail::BatchScratch)));
        HIP_OK(hipMalloc(&input,size_t(tile_rows)*width*sizeof(float)));
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        q8i::workspace(stream);
    }
    RouteHost(const RouteHost&)=delete;
    ~RouteHost() {
        (void)hipSetDevice(device);
        (void)hipStreamDestroy(stream);
        (void)hipFree(input); (void)hipFree(scratch);
    }
};
struct RemoteBank {
    RouteHost& host;
    Layer layer;
    MoE moe;
    float* input;
    static Layer prepare(Model& m,int block,int ctx,RouteHost& h) {
        HIP_OK(hipSetDevice(h.device));
        return {m,"blk."+std::to_string(block)+".",ctx,h.scratch};
    }
    RemoteBank(Model& m,int block,int ctx,RouteHost& h):
        host(h),layer(prepare(m,block,ctx,h)),moe(layer,MoE::Part::Route),input(layer.alloc(width)) {}
};

// Rows written by one card and read by another, reused for every block with no
// host synchronization between uses. Ask for fine-grained memory explicitly:
// without the flag, coherence depends on the runtime default, and a cached line
// of the previous block would be a silent wrong result.
inline float* shared_rows(size_t floats) {
    float* p=nullptr;
    HIP_OK(hipHostMalloc(&p,floats*sizeof(float),hipHostMallocPortable | hipHostMallocCoherent));
    return p;
}

// Per home stage. Requests of one stage are issued and joined in block order,
// so one pinned request/reply pair is enough: the fork stream finishes reading
// a reply before it can publish the next request.
struct RouteLink {
    int home;
    std::array<RouteHost*,4> hosts;
    std::array<hipStream_t,4> stream{};
    std::array<hipEvent_t,4> replied{};
    hipEvent_t sent{};
    float *request=nullptr, *reply=nullptr, *rows=nullptr;
    // System-scope release: both sides touch host memory.
    static void event(hipEvent_t* e) { HIP_OK(hipEventCreateWithFlags(e,hipEventDisableTiming)); }
    RouteLink(int d,const std::array<std::unique_ptr<RouteHost>,4>& all): home(d) {
        for (int i=0;i<4;++i) {
            hosts[i]=all[i].get();
            if (i==home) continue;
            HIP_OK(hipSetDevice(i));
            HIP_OK(hipStreamCreateWithFlags(&stream[i],hipStreamNonBlocking));
            event(&replied[i]);
        }
        HIP_OK(hipSetDevice(home));
        event(&sent);
        constexpr size_t count=size_t(tile_rows)*width;
        request=shared_rows(count);
        reply=shared_rows(count);
        HIP_OK(hipMalloc(&rows,count*sizeof(float)));
    }
    RouteLink(const RouteLink&)=delete;
    ~RouteLink() {
        for (int i=0;i<4;++i) if (stream[i]) {
            (void)hipSetDevice(i);
            (void)hipStreamDestroy(stream[i]); (void)hipEventDestroy(replied[i]);
        }
        (void)hipSetDevice(home);
        (void)hipEventDestroy(sent);
        (void)hipHostFree(request); (void)hipHostFree(reply); (void)hipFree(rows);
    }
    static void copy(float* dst,const float* src,hipStream_t s) {
        relay<<<width/1024,256,0,s>>>(reinterpret_cast<float4*>(dst),reinterpret_cast<const float4*>(src),width/4);
        HIP_OK(hipGetLastError());
    }
    // One token. `fork` is the home side stream and already waits for the
    // shortcut; on return it will hold the routed row in `out`. Enqueue only.
    void single(RemoteBank& bank,const float* shortcut,float* out,hipStream_t fork) {
        const int d=bank.host.device;
        copy(request,shortcut,fork);
        HIP_OK(hipEventRecord(sent,fork));
        HIP_OK(hipSetDevice(d));
        HIP_OK(hipStreamWaitEvent(stream[d],sent,0));
        copy(bank.input,request,stream[d]);
        bank.moe.route(bank.input,stream[d]);
        copy(reply,bank.moe.routed,stream[d]);
        HIP_OK(hipEventRecord(replied[d],stream[d]));
        HIP_OK(hipSetDevice(home));
        HIP_OK(hipStreamWaitEvent(fork,replied[d],0));
        copy(out,reply,fork);
    }
    // A prefill tile. The caller has queued the mixer, so the host may block.
    void tile(RemoteBank& bank,const float* shortcut,float* out,int n,hipStream_t fork) {
        const size_t bytes=size_t(n)*width*sizeof(float);
        HIP_OK(hipMemcpyAsync(request,shortcut,bytes,hipMemcpyDeviceToHost,fork));
        HIP_OK(hipStreamSynchronize(fork));
        auto& h=bank.host;
        {
            std::lock_guard<std::mutex> guard(h.busy);
            HIP_OK(hipSetDevice(h.device));
            HIP_OK(hipMemcpyAsync(h.input,request,bytes,hipMemcpyHostToDevice,h.stream));
            bank.moe.batch_route(h.input,n,h.stream);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpyAsync(reply,bank.moe.scratch->h,bytes,hipMemcpyDeviceToHost,h.stream));
            HIP_OK(hipStreamSynchronize(h.stream));
        }
        HIP_OK(hipSetDevice(home));
        HIP_OK(hipMemcpyAsync(out,reply,bytes,hipMemcpyHostToDevice,fork));
    }
};
