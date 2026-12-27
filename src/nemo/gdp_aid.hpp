#pragma once
// Included inside namespace nemo. GPU2 is idle during a masked restart's
// verified S0. Only duplicate K weights; keep all recurrent state on GPU0.
namespace gdp_detail {
__global__ void project_k(const void* wk,const float* x,float* k) {
    q8i::fused<true>(wk,x,k,nk,blockIdx.x*q8i::fused_rows);
}
}
struct GdpAid {
    static constexpr int nk=gdp_detail::nk;
    static_assert(nk==wide && gdp_detail::nq%q8i::fused_rows==0 && nk%q8i::fused_rows==0);
    struct Plane {
        const void* wk=nullptr;
        hipEvent_t input{}, result{};
    } planes[architecture::cuts[1]];
    hipStream_t peer{};
    float *box=nullptr, *x=nullptr, *k=nullptr;
    size_t calls=0;
    GdpAid()=default;
    GdpAid(const GdpAid&)=delete;
    ~GdpAid() {
        for (auto& p:planes) for (auto e:{p.input,p.result}) if (e) (void)hipEventDestroy(e);
        if (box) (void)hipHostFree(box);
    }
    void open(Layer& storage,hipStream_t stream) {
        peer=stream;
        HIP_OK(hipSetDevice(2));
        x=storage.alloc(width);
        k=storage.alloc(nk);
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&box),(width+nk)*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        for (int i=1;i<architecture::cuts[1];++i) {
            if (architecture::graph.blocks[i].mixer!=architecture::Mixer::GDP) continue;
            planes[i].wk=storage.get("blk."+std::to_string(i)+".gdp_k.weight");
            HIP_OK(hipEventCreateWithFlags(&planes[i].result,hipEventDisableTiming));
        }
        HIP_OK(hipSetDevice(0));
        for (auto& p:planes) if (p.wk) HIP_OK(hipEventCreateWithFlags(&p.input,hipEventDisableTiming));
    }
    // Record both directions with system fences. Submit the entire round trip
    // before S2 can queue its baton wait. S0 consumes K before publishing the
    // next input, so even a provisional pass needs just one pair of rows.
    void send(int idx,const float* local,hipStream_t s) {
        auto& p=planes[idx];
        move_rows(box,local,width,hipMemcpyDeviceToHost,s);
        HIP_OK(hipEventRecord(p.input,s));
        HIP_OK(hipSetDevice(2));
        HIP_OK(hipStreamWaitEvent(peer,p.input,0));
        move_rows(x,box,width,hipMemcpyHostToDevice,peer);
        gdp_detail::project_k<<<nk/q8i::fused_rows,512,0,peer>>>(p.wk,x,k);
        HIP_OK(hipGetLastError());
        move_rows(box+width,k,nk,hipMemcpyDeviceToHost,peer);
        HIP_OK(hipEventRecord(p.result,peer));
        HIP_OK(hipSetDevice(0));
    }
    void join(int idx,GDP& g,const float* local,float* y,hipStream_t s) {
        using namespace gdp_detail;
        auto* raw=g.slot;
        project<true><<<(integer_rows-nk)/q8i::fused_rows,512,0,s>>>(
            g.wq,nullptr,g.wv,g.wd,g.wb,g.wg,local,raw,raw+channels,raw+channels+heads,raw+token_words-nv);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamWaitEvent(s,planes[idx].result,0));
        move_rows(raw+nq,box+width,nk,hipMemcpyHostToDevice,s);
        g.finish(raw,y,s);
        ++calls;
    }
};
