#pragma once
// Included inside namespace nemo, before helix.hpp. NEMO_D19_ALTO only.
//
// Stage 0 of the next token is the one stage nobody can start before the draw.
// A draft can guess that token, but it knows neither the distribution of the
// target nor its uniform. Six blocks before the end both exist:
//
//   - the residual entering the tail (block 38) is the target itself;
//   - the client answered our T with its next S, whose seed fixes the draw.
//
// Read that residual with the real output norm and the 64 Ki fast head rows,
// draw from it exactly as ColdHead will, and run stage 0 of the result as the
// reversible alternate. The exact head is untouched and always decides.
inline constexpr char alto_flag[]="NEMO_D19_ALTO", alto_live='1', alto_measure='2';
inline constexpr char alto_norm[]="output_norm.weight", alto_read[]="output_wide_read.weight";
inline constexpr char alto_bad_flag[]="NEMO_D19_ALTO is 1 (live) or 2 (measure, never launch)";
inline constexpr char alto_bad_graph[]="Alto requires the Lite tail and four event-gated head shards";
namespace alto_detail {
// wide_norm<false> plus a host-side shift. Proposal only, no target reader.
__global__ void reread(const float* r,const float* shift,const float* read,const float* gain,float* y) {
    __shared__ float sums[4];
    const int tid=threadIdx.x;
    float a[12], ss=0;
#pragma unroll
    for (int j=0;j<12;++j) {
        const int i=j*256+tid;
        a[j]=read[0]*r[i]+read[1]*r[i+width]+read[2]*r[i+2*width];
        ss+=a[j]*a[j];
    }
    for (int d=32;d;d>>=1) ss+=__shfl_down(ss,d,64);
    if (!(tid%64)) sums[tid/64]=ss;
    __syncthreads();
    const float inv=rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width+1e-5f);
#pragma unroll
    for (int j=0;j<12;++j) {
        const int i=j*256+tid;
        y[i]=a[j]*inv*gain[i]+shift[i];
    }
}
} // namespace alto_detail

struct Alto {
    using Best=top_detail::Best;
    static constexpr int hot=lexical::sail::hot, fast=lexical::simplex64::fast;
    static constexpr int window=128;
    const bool live;
    const SplitHead& split;
    struct Part {
        const float *read=nullptr, *gain=nullptr;
        float *input=nullptr, *scores=nullptr;
        hipEvent_t seen=nullptr;
    } part[4];
    // Per edge slot: the residual [wide], then the shift used to read it.
    float* rows=nullptr;
    Best* receipt=nullptr;
    std::vector<hipEvent_t> landed;
    std::array<Best,topk_detail::capacity> items;
    // The last blocks add a mean the exit cannot know. Follow it over recent
    // committed tokens; it only ever moves a proposal.
    std::array<float,width> shift;
    float read[3];
    const float* gain;
    int learned=0, last=-1;

    static bool wanted() {
        const char* p=std::getenv(alto_flag);
        if (!p) return false;
        if ((*p!=alto_live && *p!=alto_measure) || p[1]) throw std::runtime_error(alto_bad_flag);
        return true;
    }
    Alto(Model& model,std::array<std::unique_ptr<Stage>,4>& stages,const SplitHead& head,const Baton& baton,int slots):
        live(*std::getenv(alto_flag)==alto_live),split(head),landed(slots),
        gain(static_cast<const float*>(model.data(alto_norm))) {
        bool ready=!head.transit_order.empty();
        for (int d=0;d<4;++d) ready=ready && baton.shard[d];
#ifdef NEMO_HYPERLOOP_LITE
        ready=ready && bool(stages[3]->tail);
#else
        ready=false;
#endif
        if (!ready) throw std::runtime_error(alto_bad_graph);
        reset();
        const auto* raw=static_cast<const float*>(model.data(alto_read));
        for (int k=0;k<3;++k) read[k]=1.f/(1.f+std::exp(-raw[k]));
        for (int d=0;d<4;++d) {
            auto& stage=*stages[d];
            stage.select();
            auto& p=part[d];
            p.read=wide_read(stage.global,alto_read);
            p.gain=stage.global.f32(alto_norm);
            p.input=stage.global.alloc(width);
            p.scores=stage.global.alloc(hot);
            HIP_OK(hipEventCreateWithFlags(&p.seen,hipEventDisableTiming));
            HIP_OK(hipDeviceSynchronize());
        }
        // Still on GPU 3, the only writer of the exit rows.
        for (auto& e:landed) HIP_OK(hipEventCreateWithFlags(&e,hipEventDisableTiming));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&rows),size_t(slots)*(wide+width)*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&receipt),fast*sizeof(Best),
                             hipHostMallocPortable|hipHostMallocCoherent));
    }
    Alto(const Alto&)=delete;
    ~Alto() { // Helix has drained all four devices
        for (auto& p:part) if (p.seen) (void)hipEventDestroy(p.seen);
        for (auto e:landed) if (e) (void)hipEventDestroy(e);
        if (rows) (void)hipHostFree(rows);
        if (receipt) (void)hipHostFree(receipt);
    }
    float* row(int slot) const { return rows+size_t(slot)*(wide+width); }
    void reset() { shift.fill(0); learned=0; last=-1; }
    // settled: the exact head input of the token whose exit is in row(last).
    void learn(const float* settled) {
        const float* r=row(last);
        std::array<float,width> x;
        double ss=0;
        for (int i=0;i<width;++i) {
            x[i]=read[0]*r[i]+read[1]*r[i+width]+read[2]*r[i+2*width];
            ss+=double(x[i])*x[i];
        }
        const float inv=float(1/std::sqrt(ss/width+1e-5));
        learned=std::min(learned+1,window);
        for (int i=0;i<width;++i) shift[i]+=(settled[i]-x[i]*inv*gain[i]-shift[i])/learned;
    }
    // Queue ahead of the exact head of this token, on the same four streams:
    // no new hardware queue, and nothing here can wait for stage 3 to finish.
    // Stage 3 of the slot must be completely issued.
    void listen(int slot,const float* settled) {
        if (settled) learn(settled);
        std::copy(shift.begin(),shift.end(),row(slot)+wide);
        for (int d:{1,2,3,0}) {
            HIP_OK(hipSetDevice(d));
            auto& p=part[d];
            const auto s=split.part[d].stream;
            const auto span=lexical::sail::spans[d];
            HIP_OK(hipStreamWaitEvent(s,landed[slot],0));
            alto_detail::reread<<<1,256,0,s>>>(row(slot),row(slot)+wide,p.read,p.gain,p.input);
            split.transit[d].run(p.input,p.scores,hot,s);
            topk_detail::shortlist<topk_detail::keep,false,128,true><<<hot/(4*128),256,0,s>>>(
                p.scores,receipt+span.first,span.base);
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(p.seen,s));
        }
        last=slot;
    }
    // Negative: a crowded or special tile. No second read for a proposal.
    int draw(uint64_t seed) {
        const int n=cold_draw::unpack<topk_detail::keep>(receipt,fast,split.transit_order.data(),
            std::log(ColdHead::min_p),items.data(),int(items.size()));
        return n<1 ? -1 : cold_draw::draw(items.data(),n,seed);
    }
};
