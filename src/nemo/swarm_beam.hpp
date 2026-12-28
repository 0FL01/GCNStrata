#pragma once
// Inside nemo. The C3 head uses only cards 0 and 3. Borrow the two idle
// target queues for the late S0 and early S3 fronts, not for recurrent state.
namespace gdp_detail {
// Every CTA still owns the same 16 complete rows as project. Transfer K
// alone on a plain mixer, K and V when a local expert route competes for HBM.
template<bool Peer,bool Values>
__global__ void beam_rows(const void* wq,const void* wk,const void* wv,const void* wd,
                          const void* wb,const void* wg,const float* x,float* raw) {
    constexpr int remote=nk+(Values ? steps*nv : 0);
    int i=blockIdx.x*q8i::fused_rows;
    if constexpr (Peer) {
        if (i<nk) q8i::fused<true>(wk,x,raw,nk,i);
        else q8i::fused<true>(wv,x,raw+nk,steps*nv,i-nk);
    } else {
        project_at(i<nq ? i : i+remote,wq,nullptr,wv,wd,wb,wg,x,raw,raw+channels,
                   raw+channels+heads,raw+token_words-nv);
    }
}
} // namespace gdp_detail

struct SwarmBeam {
    struct Link final : GDP::Front {
        GDP* g=nullptr;
        int owner,peer;
        hipStream_t stream;
        hipEvent_t sent=nullptr,done=nullptr;
        const void *k,*v;
        float *x,*kv,*box=nullptr;
        void open(Block& b,Stage& helper,hipStream_t queue) {
            using namespace gdp_detail;
            g=b.gdp.get();
            if (!g) throw std::logic_error("expected beam mixer");
            owner=architecture::graph.blocks[b.idx].device;
            peer=helper.device;
            stream=queue;
            HIP_OK(hipSetDevice(owner));
            HIP_OK(hipEventCreateWithFlags(&sent,hipEventDisableTiming));
            helper.select();
            HIP_OK(hipEventCreateWithFlags(&done,hipEventDisableTiming));
            auto& l=helper.global;
            k=l.get(b.l.prefix+"gdp_k.weight");
            v=b.moe ? l.get(b.l.prefix+"gdp_v.weight") : nullptr;
            x=l.alloc(width+nk+steps*nv);
            kv=x+width;
            HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&box),(width+nk+steps*nv)*sizeof(float),
                                 hipHostMallocPortable|hipHostMallocCoherent));
        }
        ~Link() {
            if (sent) (void)hipEventDestroy(sent);
            if (done) (void)hipEventDestroy(done);
            if (box) (void)hipHostFree(box);
        }
        template<bool Values>
        void run(const float* input,float* raw,hipStream_t s) {
            using namespace gdp_detail;
            constexpr int n=nk+(Values ? steps*nv : 0), tile=q8i::fused_rows;
            static_assert(n%tile==0 && n%4==0);
            // Both events carry system fences. The owner joins before advance,
            // so even the host landing strip is dead before this link is reused.
            move_rows(box,input,width,hipMemcpyDeviceToHost,s);
            HIP_OK(hipEventRecord(sent,s));
            beam_rows<false,Values><<<(integer_rows-n)/tile,512,0,s>>>(
                g->wq,nullptr,g->wv,g->wd,g->wb,g->wg,input,raw);
            HIP_OK(hipGetLastError());
            HIP_OK(hipSetDevice(peer));
            HIP_OK(hipStreamWaitEvent(stream,sent,0));
            move_rows(x,box,width,hipMemcpyHostToDevice,stream);
            beam_rows<true,Values><<<n/tile,512,0,stream>>>(nullptr,k,v,nullptr,nullptr,nullptr,x,kv);
            HIP_OK(hipGetLastError());
            // K+V exceeds move_rows' small-transfer cutoff; keep the relay
            // on the compute queue rather than going through SDMA.
            relay<<<(n/4+255)/256,256,0,stream>>>(reinterpret_cast<float4*>(box+width),
                                                   reinterpret_cast<const float4*>(kv),n/4);
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(done,stream));
            HIP_OK(hipSetDevice(owner));
            HIP_OK(hipStreamWaitEvent(s,done,0));
            relay<<<(n/4+255)/256,256,0,s>>>(reinterpret_cast<float4*>(raw+nq),
                                              reinterpret_cast<const float4*>(box+width),n/4);
            HIP_OK(hipGetLastError());
        }
        void project(const float* input,float* raw,hipStream_t s) override {
            if (v) run<true>(input,raw,s);
            else run<false>(input,raw,s);
        }
    } links[8];
    SwarmBeam(std::array<std::unique_ptr<Stage>,4>& stages,SplitHead& head,const Baton& baton) {
        int before;
        HIP_OK(hipGetDevice(&before));
        int i=0;
        for (int b:{7,8,10,11,32,33,35,36}) {
            const int d=architecture::graph.blocks[b].device, peer=d==0 ? 1 : 2;
            if (!baton.shard[peer]) throw std::runtime_error("beam requires isolated target queues");
            links[i++].open(*stages[d]->blocks.at(b-cuts[d]),*stages[peer],head.part[peer].stream);
        }
        HIP_OK(hipSetDevice(before));
    }
    struct Scope {
        SwarmBeam* beam;
        explicit Scope(SwarmBeam* b):beam(b) { if (beam) for (auto& l:beam->links) l.g->beam=&l; }
        ~Scope() { if (beam) for (auto& l:beam->links) l.g->beam=nullptr; }
    };
};
