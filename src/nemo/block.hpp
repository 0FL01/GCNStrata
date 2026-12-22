#pragma once
#include "memory.hpp"

namespace nemo {
__global__ void embedding(const QBlock* table, const int* ids, float* r) {
    const QBlock* row=table+size_t(ids[blockIdx.y])*(width/32);
    r+=blockIdx.y*wide;
    int i = blockIdx.x * 256 + threadIdx.x;
    float v = __half2float(row[i/32].d) * row[i/32].q[i%32];
    r[i] = r[i+width] = r[i+2*width] = v;
}

// Read and normalize in one CTA. Null read is a plain RMSNorm (MTP).
__device__ float logistic(float x) { return 1.f/(1.f+expf(-x)); }
__global__ void norm(const float* r, const float* read, const float* gain, float* y) {
    r+=blockIdx.x*(read?wide:width); y+=blockIdx.x*width;
    __shared__ float sums[4];
    int tid = threadIdx.x;
    float a[12], ss = 0;
#pragma unroll
    for (int j=0; j<12; ++j) {
        int i = j*256+tid;
        a[j] = read ? logistic(read[0])*r[i]+logistic(read[1])*r[i+width]+logistic(read[2])*r[i+2*width] : r[i];
        ss += a[j]*a[j];
    }
    for (int d=32; d; d>>=1) ss += __shfl_down(ss,d,64);
    if (!(tid%64)) sums[tid/64]=ss;
    __syncthreads();
    float inv = rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width + 1e-5f);
#pragma unroll
    for (int j=0; j<12; ++j) y[j*256+tid]=a[j]*inv*gain[j*256+tid];
}
// One residual lane update, shared by update and the fused decode update+norm.
// Explicit contraction (the D4 code generation of the former expression):
// x*(1 - 0.1*logistic(-retain)) fused over u*(2*logistic(write)).
__device__ __forceinline__ float blend_with(float x, float u, float keep, float lw) {
    return fmaf(x, keep, u * (lw + lw));
}
__device__ __forceinline__ float blend(float x, float u, float write, float retain) {
    return blend_with(x, u, fmaf(logistic(-retain), -0.1f, 1.f), logistic(write));
}
__global__ void update(float* r, const float* u, const float* write, const float* retain) {
    int i=blockIdx.x*256+threadIdx.x;
    r+=blockIdx.y*wide; u+=blockIdx.y*width;
    for (int k=0; k<3; ++k) {
        float& x=r[k*width+i];
        x = blend(x,u[i],write[k],retain[k]);
    }
}
#include "wide.hpp"
struct Residual {
    const float *read, *gain, *write, *retain;
    Residual(Layer& l, const std::string& stem):
        read(wide_read(l,stem+"_read.weight")), gain(l.f32(stem+"_norm.weight")),
        write(l.f32(stem+"_write.weight")), retain(l.f32(stem+"_retain.weight")) {}
    void input(const float* r, float* x, hipStream_t s, int n) { wide_input(r,read,gain,x,s,n); }
    void add(float* r, const float* y, hipStream_t s, int n) { update<<<dim3(12,n),256,0,s>>>(r,y,write,retain); }
};

#include "tail_norm.hpp"
#include "chain.hpp"
#include "gdp.hpp"
#include "dsa.hpp"
#include "moe.hpp"
#include "remote.hpp"
#include "gdp_split.hpp"
#include "mtp.hpp"

#include "diagnostics/trace.hpp"
// The shortcut has no dependency on the current mixer. Its source
// must be materialized before the mixer mutates the three residual lanes.
// A stage owns a pair of events because it issues blocks in order and joins
// every branch before beginning the next one.
struct Fork {
    hipStream_t stream{};
    hipEvent_t ready{}, done{};
    Fork() {
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        HIP_OK(hipEventCreateWithFlags(&ready,hipEventDisableTiming | hipEventDisableSystemFence));
        HIP_OK(hipEventCreateWithFlags(&done,hipEventDisableTiming | hipEventDisableSystemFence));
    }
    ~Fork() {
        (void)hipStreamDestroy(stream);
        (void)hipEventDestroy(ready);
        (void)hipEventDestroy(done);
    }
};

struct Block {
    int idx;
    Layer l;
    std::unique_ptr<GDP> gdp;
    std::unique_ptr<TargetDSA> dsa;
    std::unique_ptr<MoE> moe;
    std::unique_ptr<RemoteBank> bank; // routed experts on another card
    RouteLink* link=nullptr;
    std::unique_ptr<Dense> dense;
    std::unique_ptr<Residual> mixer, ffn;
    const float *sc_read=nullptr, *sc_gain=nullptr;
    float *x, *y, *shortcut;
    Fork* side=nullptr; // stage fork, for prefill tiles of a remote bank
    SplitLink* assist=nullptr; // GDP input shared with a helper card
    std::unique_ptr<dsa_detail::Front> front; // lab NEMO_DSA_FRONT
    std::unique_ptr<TailNorm> tail; // lab NEMO_TAIL_NORM
    Block(Model& m, int i, int ctx, float* scratch, float* buf): idx(i), l(m,"blk."+std::to_string(i)+".",ctx,scratch) {
        x=buf; y=x+tile_rows*width; shortcut=y+tile_rows*width;
        const auto spec=architecture::graph.blocks[i];
        if (spec.mixer==architecture::Mixer::Dense) dense=std::make_unique<Dense>(l);
        else {
            mixer=std::make_unique<Residual>(l,"attn");
            if (spec.mixer==architecture::Mixer::DSA) dsa=std::make_unique<TargetDSA>(l);
            else gdp=std::make_unique<GDP>(l);
            if (spec.moe) {
                moe=std::make_unique<MoE>(l,remote_detail::home_or(i)==spec.device ? MoE::Part::All : MoE::Part::Shared);
                sc_read=wide_read(l,"moe_sc_read.weight"); sc_gain=l.f32("moe_sc_norm.weight");
            }
        }
        if (dense || moe) ffn=std::make_unique<Residual>(l,"ffn");
        if (dsa && moe && dsa_detail::front_enabled()) front=std::make_unique<dsa_detail::Front>(l);
        if (mixer && tail_level()) tail=std::make_unique<TailNorm>(l,*mixer,ffn.get());
    }
    // The norm this block opens with, for the projection that runs before it.
    void first_norm(Tail& t) const {
        const Residual& n=mixer ? *mixer : *ffn;
        t.read=n.read; t.gain=n.gain; t.x=x;
        if (moe) { t.sc_read=sc_read; t.sc_gain=sc_gain; t.shortcut=shortcut; }
    }
    // After the shortcut is ready: leave the routed row in moe->routed (one
    // token) and signal fork->done. The mixer runs meanwhile.
    void route_one(const float* input, float* out, Fork* fork) {
        if (bank) link->single(*bank,input,out,fork->stream);
        else moe->route(input,fork->stream);
    }
    // Single-token path with deferred residual updates: each update is folded
    // into the next norm of the same residual (possibly in the next block).
    // next: the block the caller runs right after this one on the same r, if
    // any. With NEMO_TAIL_NORM this block may already issue its first norm.
    void step(float* r, int pos, hipStream_t s, Fork* fork, Pending& p, const Block* next=nullptr) {
        if (mixer) {
            pending_norm(r,p,mixer->read,mixer->gain,x,moe?sc_read:nullptr,moe?sc_gain:nullptr,shortcut,s);
            const int helper=gdp && assist ? split_detail::helper(assist->pass,idx) : -1;
            if (moe || helper>=0) {
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventRecord(fork->ready,s));
            }
            if (helper>=0) {
                // Home rows first: they start at once and need no other card.
                gdp->input<gdp_detail::moved>(x,s);
                HIP_OK(hipGetLastError());
                assist->single(idx,helper,x,gdp->moved_rows(),fork->ready);
            }
            const bool early=front && front->on && pos>=dsa_detail::top;
            if (moe) {
                HIP_OK(hipStreamWaitEvent(fork->stream,fork->ready,0));
                if (early) { // K, V and Q ahead of the route; attention joins them
                    dsa->branch(x,pos,fork->stream);
                    HIP_OK(hipGetLastError());
                    HIP_OK(hipEventRecord(front->cached,fork->stream));
                }
                route_one(shortcut,moe->routed,fork);
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventRecord(fork->done,fork->stream));
            }
            Tail fold;
            const Tail* after=nullptr;
            if (tail && tail->level && (ffn || next)) {
                fold=tail->update(r,tail->mixer,nullptr);
                if (ffn) { fold.read=ffn->read; fold.gain=ffn->gain; fold.x=x; }
                else next->first_norm(fold);
                after=&fold;
            }
            if (helper>=0) {
                HIP_OK(hipStreamWaitEvent(s,assist->done,0));
                gdp->advance(y,s,after);
            } else if (gdp) gdp->run(x,y,pos,s,after);
            else if (early) dsa->run_front(x,y,pos,*front,s,after);
            else dsa->run(x,y,pos,s,after);
            HIP_OK(hipGetLastError());
            if (after) { p=Pending{}; p.folded=true; }
            else p={y,nullptr,mixer->write,mixer->retain};
        }
        if (ffn) {
            pending_norm(r,p,ffn->read,ffn->gain,x,nullptr,nullptr,nullptr,s);
            const float* routed=nullptr;
            Tail fold;
            const Tail* after=nullptr;
            if (moe && tail && tail->level>1 && next) {
                fold=tail->update(r,tail->ffn,moe->routed);
                next->first_norm(fold);
                after=&fold;
            }
            if (dense) dense->run(x,y,s);
            else { moe->finish(x,y,s,fork->done,false,after); routed=moe->routed; }
            HIP_OK(hipGetLastError());
            if (after) { p=Pending{}; p.folded=true; }
            else p={y,routed,ffn->write,ffn->retain};
        }
    }
    void run(float* r, int pos, int n, hipStream_t s, Fork* fork, Pending* p=nullptr, const Block* next=nullptr) {
        if (p && n==1) return step(r,pos,s,fork,*p,next);
        const bool dual = bool(moe);
        if (dual) wide_norm<true><<<n,256,0,s>>>(r,mixer->read,mixer->gain,x,sc_read,sc_gain,shortcut);
        const bool far=bank && n>1;
        if (moe && (fork || far)) {
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord((fork?fork:side)->ready,s));
            HIP_OK(hipStreamWaitEvent((fork?fork:side)->stream,(fork?fork:side)->ready,0));
            if (!far) {
                route_one(shortcut,moe->routed,fork);
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventRecord(fork->done,fork->stream));
            }
        }
        if (mixer) {
            if (!dual) mixer->input(r,x,s,n);
            if (n==1) {
                if (gdp) gdp->run(x,y,pos,s);
                else dsa->run(x,y,pos,s);
            } else if (gdp) gdp->batch(x,y,pos,n,s);
            else dsa->batch(x,y,pos,n,s);
            HIP_OK(hipGetLastError());
            mixer->add(r,y,s,n);
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"mix",idx,r+t*wide,wide,s);
        }
        if (ffn) {
            ffn->input(r,x,s,n);
            if (n==1) {
                if (dense) dense->run(x,y,s);
                else moe->finish(x,y,s,fork->done);
            } else if (dense) dense->batch(x,y,n,s);
            else if (far) {
                // The mixer is queued; the shared expert joins the reply.
                link->tile(*bank,shortcut,link->rows,n,side->stream);
                HIP_OK(hipEventRecord(side->done,side->stream));
                HIP_OK(hipStreamWaitEvent(s,side->done,0));
                moe->finish_batch(link->rows,x,y,n,s);
            } else moe->batch(shortcut,x,y,n,s);
            HIP_OK(hipGetLastError());
            ffn->add(r,y,s,n);
        }
        if (trace) for (int t=0;t<n;++t) dump(pos+t,"b",idx,r+t*wide,wide,s);
    }
};


} // namespace nemo
