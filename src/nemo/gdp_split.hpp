#pragma once
// Included inside nemo, after remote.hpp. Lab: NEMO_SPLIT_GDP=restart|all.
//
// The GDP input projection is the longest kernel of a block's main path. Its
// last `moved` K rows can run on a card that is idle at that moment while home
// projects the rest. A Q8 output row is an independent reduction over the same
// input row, so both parts keep the bits of the whole matrix. Only immutable
// weights are replicated: recurrence, bank ring and checkpoints stay home.
//
// Single-token decode only. Rows travel through pinned host memory, and as in
// remote.hpp every wait is queued after its event was recorded, so waits cannot
// form a cycle. The main stream joins before the first consumer (prepare).

// Which pass owns the stage. None: B and C of a restart, prefill, siblings.
enum class Assist { None=-1, Steady=0, Restart=1 };

namespace split_detail {
using Map=std::array<signed char,44>;
constexpr std::array<Map,2> map{{
#include "split_map.inc"
}};
constexpr bool valid(const Map& m) {
    for (int i=0;i<44;++i) {
        const auto& b=architecture::graph.blocks[i];
        // GPU 0 has the least free memory at 500K: it never holds a replica.
        if (m[i]!=-1 && (m[i]<1 || m[i]>3 || m[i]==b.device || b.mixer!=architecture::Mixer::GDP)) return false;
    }
    return true;
}
static_assert(valid(map[0]) && valid(map[1]),"invalid GDP helper map");
constexpr int min_queues=16; // remote.hpp's ten + side stream + three helper streams, rounded up
enum class Mode { Off, Restart, All };
inline Mode mode() {
    static const Mode value=[] {
        const char* p=std::getenv("NEMO_SPLIT_GDP");
        const std::string_view v=p ? p : "0";
        if (v=="0") return Mode::Off;
        if (v!="restart" && v!="all") throw std::runtime_error("NEMO_SPLIT_GDP expects 0, restart or all");
        const char* q=std::getenv("GPU_MAX_HW_QUEUES");
        if (!q || std::atoi(q)<min_queues) throw std::runtime_error("NEMO_SPLIT_GDP requires GPU_MAX_HW_QUEUES>=16");
        return v=="all" ? Mode::All : Mode::Restart;
    }();
    return value;
}
inline int helper(Assist pass,int block) {
    if (pass==Assist::None || mode()==Mode::Off) return -1;
    if (pass==Assist::Steady && mode()!=Mode::All) return -1;
    return map[int(pass)][block];
}
} // namespace split_detail

// Per home stage. A stage issues and joins its blocks in order, so one pinned
// request/reply pair is enough: the side stream has copied a reply before it can
// publish the next request, and no helper writes before it sees that request.
struct SplitLink {
    static constexpr int rows=gdp_detail::moved;
    static_assert(rows%16==0); // whole CTAs of the helper kernel
    struct Card {
        hipStream_t stream{};
        hipEvent_t replied{};
        float *input=nullptr, *output=nullptr;
    };
    int home;
    Assist pass=Assist::None; // set by the pass that currently owns the stage
    hipStream_t side{};
    hipEvent_t sent{}, done{};
    std::array<Card,4> card{};
    std::array<std::array<void*,4>,44> bank{};
    float *request=nullptr, *reply=nullptr;

    explicit SplitLink(int d): home(d) {
        HIP_OK(hipSetDevice(home));
        HIP_OK(hipStreamCreateWithFlags(&side,hipStreamNonBlocking));
        RouteLink::event(&sent);
        // Recorded and awaited on the home card only.
        HIP_OK(hipEventCreateWithFlags(&done,hipEventDisableTiming | hipEventDisableSystemFence));
        request=shared_rows(width);
        reply=shared_rows(rows);
    }
    SplitLink(const SplitLink&)=delete;
    ~SplitLink() {
        for (int d=0;d<4;++d) {
            auto& c=card[d];
            if (!c.stream) continue;
            (void)hipSetDevice(d);
            (void)hipStreamDestroy(c.stream); (void)hipEventDestroy(c.replied);
            (void)hipFree(c.input); (void)hipFree(c.output);
            for (auto& b:bank) if (b[d]) (void)hipFree(b[d]);
        }
        (void)hipSetDevice(home);
        (void)hipStreamDestroy(side);
        (void)hipEventDestroy(sent); (void)hipEventDestroy(done);
        (void)hipHostFree(request); (void)hipHostFree(reply);
    }
    // k: all GGUF rows of the block's gdp_k. Leaves the home card selected.
    void add(int block,int d,const void* k) {
        if (bank[block][d]) return;
        auto& c=card[d];
        HIP_OK(hipSetDevice(d));
        if (!c.stream) {
            HIP_OK(hipStreamCreateWithFlags(&c.stream,hipStreamNonBlocking));
            RouteLink::event(&c.replied);
            HIP_OK(hipMalloc(&c.input,width*sizeof(float)));
            HIP_OK(hipMalloc(&c.output,rows*sizeof(float)));
        }
        constexpr size_t row=width/32*sizeof(QBlock), bytes=rows*row;
        const auto v=q8i::convert(static_cast<const unsigned char*>(k)+(gdp_detail::nk-rows)*row,bytes,width,rows);
        HIP_OK(hipMalloc(&bank[block][d],bytes));
        HIP_OK(hipMemcpy(bank[block][d],v.data(),bytes,hipMemcpyHostToDevice));
        HIP_OK(hipSetDevice(home));
    }
    static void copy(float* dst,const float* src,int floats,hipStream_t s) {
        const int count=floats/4;
        relay<<<(count+255)/256,256,0,s>>>(reinterpret_cast<float4*>(dst),reinterpret_cast<const float4*>(src),count);
        HIP_OK(hipGetLastError());
    }
    // `ready` was recorded on the main stream once x was complete. When `done`
    // fires, the moved rows are in `out`. Enqueue only.
    void single(int block,int d,const float* x,float* out,hipEvent_t ready) {
        auto& c=card[d];
        HIP_OK(hipStreamWaitEvent(side,ready,0));
        copy(request,x,width,side);
        HIP_OK(hipEventRecord(sent,side));
        HIP_OK(hipSetDevice(d));
        HIP_OK(hipStreamWaitEvent(c.stream,sent,0));
        copy(c.input,request,width,c.stream);
        q8i::launch_prefetch<width/32,8,3>(bank[block][d],c.input,c.output,rows,c.stream);
        HIP_OK(hipGetLastError());
        copy(reply,c.output,rows,c.stream);
        HIP_OK(hipEventRecord(c.replied,c.stream));
        HIP_OK(hipSetDevice(home));
        HIP_OK(hipStreamWaitEvent(side,c.replied,0));
        copy(out,reply,rows,side);
        HIP_OK(hipEventRecord(done,side));
    }
};
