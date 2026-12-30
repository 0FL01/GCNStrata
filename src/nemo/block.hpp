#pragma once
#include "memory.hpp"
#include <hip/hip_ext.h>
#include "mx_codec.hpp"

namespace nemo {
template<bool gathered>
__global__ void embedding(const QBlock* table, const int* ids, float* r) {
    const QBlock* row=table+size_t(gathered ? blockIdx.y : ids[blockIdx.y])*(width/32);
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
// Keep the first update (including its rounding) identical to D14.
__global__ void scaled_update(float* r,const float* u,const float* write,const float* retain,const float* scale) {
    const int i=blockIdx.x*256+threadIdx.x;
    r+=blockIdx.y*wide;
    const float v=u[blockIdx.y*width+i];
    for(int k=0;k<3;++k) {
        float& x=r[k*width+i];
        const float y=blend(x,v,write[k],retain[k]);
        x=scale[k]==1.f ? y : fmaf(scale[k],y-x,x);
    }
}
// Use the producer dispatch's stop event instead of a separate record.
// Keep flags zero (ordered launch), never use a start event as a dependency.
// Deduce the argument storage types from the kernel, including typed nulls.
template<class T> struct LaunchArg { using type=T; };
template<class... T>
void publish_kernel(void (*kernel)(T...), unsigned blocks, unsigned threads, hipStream_t s,
                    hipEvent_t stop, typename LaunchArg<T>::type... args) {
    void* argv[]={&args...};
    HIP_OK(hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), dim3(blocks), dim3(threads),
                              argv, 0, s, nullptr, stop, 0));
}
#include "wide.hpp"
struct Residual {
    const float *read, *gain, *write, *retain;
    Residual(Layer& l, const std::string& stem):
        read(wide_read(l,stem+"_read.weight")), gain(l.f32(stem+"_norm.weight")),
        write(l.f32(stem+"_write.weight")), retain(l.f32(stem+"_retain.weight")) {}
    void input(const float* r, float* x, hipStream_t s, int n) { wide_input(r,read,gain,x,s,n); }
    void add(float* r, const float* y, hipStream_t s, int n, const float* scale=nullptr) {
        if(scale) scaled_update<<<dim3(12,n),256,0,s>>>(r,y,write,retain,scale);
        else update<<<dim3(12,n),256,0,s>>>(r,y,write,retain);
    }
};

#include "flex.hpp"
#include "dank.hpp"
#include "bread.hpp"
#include "halfwit.hpp"
#include "basalt.hpp"
#include "gdp.hpp"
#include "dsa.hpp"
#include "moe.hpp"

#include "diagnostics/trace.hpp"
// The shortcut has no dependency on the current mixer. Its source
// must be materialized before the mixer mutates the three residual lanes.
// A stage owns a pair of events because it issues blocks in order and joins
// every branch before beginning the next one.
struct Fork {
    q8i::BatchStream owner;
    hipStream_t stream{};
    hipEvent_t ready{}, done{};
    float* separate=nullptr;
    explicit Fork(Layer& global) {
        static_assert(TargetDSA::work_slots>=gdp_detail::batch_words);
        static_assert(gdp_detail::batch_words>=tile_rows*moe_detail::hidden);
        if (mi50_plan() && !trace) separate=global.alloc(TargetDSA::work_slots);
        stream=owner.open(separate!=nullptr);
        HIP_OK(hipEventCreateWithFlags(&ready,hipEventDisableTiming | hipEventDisableSystemFence));
        HIP_OK(hipEventCreateWithFlags(&done,hipEventDisableTiming | hipEventDisableSystemFence));
    }
    // Consume every generation with the same cross-stream wait as stock.
    // The branch may finish arbitrarily late; no timing assumption here.
    void start() {
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamWaitEvent(stream,ready,0));
    }
    void route(MoE& moe, const float* shortcut) {
        moe.route(shortcut,stream,done);
        HIP_OK(hipGetLastError());
    }
    ~Fork() {
        (void)hipEventDestroy(ready);
        (void)hipEventDestroy(done);
    }
};

#include "mtp.hpp"

struct Block {
    int idx;
    Layer l;
    std::unique_ptr<GDP> gdp;
    std::unique_ptr<TargetDSA> dsa;
    std::unique_ptr<MoE> moe;
    std::unique_ptr<Dense> dense;
    std::unique_ptr<Residual> mixer, ffn;
    const float *sc_read=nullptr, *sc_gain=nullptr;
    float *x, *y, *shortcut;
    std::unique_ptr<dsa_detail::Front> front;
    dank::Op ff_in;
    size_t early_runs=0;
    basalt::Op& site(basalt::Pair p) {
        auto n=p.name;
        if(gdp){
            if(n=="gdp_out")return gdp->out_delta;
            if(n=="gdp_q")return gdp->dq;
            if(n=="gdp_k")return gdp->dk_;
            if(n=="gdp_v")return gdp->dv_;
            if(n=="gdp_decay")return gdp->dd;
            if(n=="gdp_beta")return gdp->db;
            if(n=="gdp_gate")return gdp->dg;
        }
        if(dense){
            if(n=="ffn_up")return dense->ba_up;
            if(n=="ffn_down")return dense->ba_down;
        }
        if(dsa){
            if(n=="attn_k")return dsa->ba_k;
            if(n=="attn_v")return dsa->ba_v;
            if(n=="attn_q")return dsa->ba_q;
            if(n=="attn_output")return dsa->ba_o;
        }
        if(moe){
            if(n=="ffn_up_shexp")return moe->ba_up;
            if(n=="ffn_down_shexp")return moe->ba_down;
            if(n=="moe_down_proj")return moe->ba_compress;
            if(n=="moe_up_proj")return moe->ba_expand;
        }
        throw std::runtime_error("bad W2-E site");
    }
    Block(Model& m, int i, int ctx, float* scratch, float* buf): idx(i), l(m,"blk."+std::to_string(i)+".",ctx,scratch) {
        x=buf; y=x+tile_rows*width; shortcut=y+tile_rows*width;
        const auto spec=architecture::graph.blocks[i];
        if (spec.mixer==architecture::Mixer::Dense) dense=std::make_unique<Dense>(l);
        else {
            mixer=std::make_unique<Residual>(l,"attn");
            if (spec.mixer==architecture::Mixer::DSA) dsa=std::make_unique<TargetDSA>(l);
            else gdp=std::make_unique<GDP>(l);
            if (spec.moe) {
                moe=std::make_unique<MoE>(l);
                sc_read=wide_read(l,"moe_sc_read.weight"); sc_gain=l.f32("moe_sc_norm.weight");
            }
        }
        if (dsa && moe && mi50_plan()) front=std::make_unique<dsa_detail::Front>(l);
        if(basalt::enabled()) {
            auto t=std::getenv("NEMO_STATE_TEST");
            if(!t || std::string_view(t)!="1" || wit::enabled() || bread::enabled() || dank::enabled() ||
               flex::Writer::enabled() || flex::Writer::shared())throw std::runtime_error("W2-E requires isolated C1");
            if(basalt::xray() && (std::getenv("NEMO_D22_BASALT") || std::getenv("NEMO_D22_FOCUS") ||
                                  std::getenv("NEMO_D22_SECTION")))throw std::runtime_error("mixed X65");
            auto [begin,end]=basalt::sites();
            for(auto p=begin;p!=end;++p)if(p->idx==i)site(*p).load(l,*p);
        }
        if(bread::enabled()) {
            if(dsa)for(int j=0;j<4;j++) dsa->adapter[j].load(l,i,bread::Key(j));
            if(moe)for(int j=0;j<2;j++) moe->adapter[j].load(l,i,bread::Key(j+bread::Up));
        }
        if(moe)moe->wit_down.load(l,i);
        ff_in.load(l,i);
        if(moe)moe->ff_out.load(l,i,true);
        if (dense || moe) ffn=std::make_unique<Residual>(l,"ffn");
    }
    // Single-token path with deferred residual updates: each update is folded
    // into the next norm of the same residual (possibly in the next block).
    void step(float* r, int pos, hipStream_t s, Fork* fork, Pending& p) {
        if (mixer) {
            pending_norm(r,p,mixer->read,mixer->gain,x,moe?sc_read:nullptr,moe?sc_gain:nullptr,shortcut,s,
                         moe ? fork->ready : nullptr);
            const bool early=front && pos>=dsa_detail::top;
            if (moe) {
                fork->start();
                if (early) {
                    ++early_runs;
                    dsa->branch(x,pos,fork->stream,front->cached);
                    HIP_OK(hipGetLastError());
                }
                fork->route(*moe,shortcut);
            }
            if (gdp) gdp->run(x,y,pos,s);
            else if (early) dsa->run_front(x,y,pos,*front,s);
            else dsa->run(x,y,pos,s);
            HIP_OK(hipGetLastError());
            p={y,nullptr,mixer->write,mixer->retain};
        }
        if (ffn) {
            pending_norm(r,p,ffn->read,ffn->gain,x,nullptr,nullptr,nullptr,s);
            ff_in.apply(x,x,1,s);
            const float* routed=nullptr;
            if (dense) dense->run(x,y,s);
            else { moe->finish(x,y,s,fork->done,false); routed=moe->routed; }
            HIP_OK(hipGetLastError());
            p={y,routed,ffn->write,ffn->retain};
        }
    }
    void run(float* r, int pos, int n, hipStream_t s, Fork* fork, Pending* p=nullptr, const float* scale=nullptr) {
        if (p && n==1) return step(r,pos,s,fork,*p);
        // The grouped route owns the entire ordinary stage scratch. GDP and
        // then the shared expert reuse a separate slab on the main stream.
        // Allow a full DSA scratch overlay only when reserved on this stream.
        if (n!=1 && (!moe || !fork || !fork->separate || !moe_detail::grouped(n,moe->up.raw!=nullptr)))
            fork=nullptr;
        const bool dual = bool(moe);
        if (dual && fork)
            publish_kernel(wide_norm<true>,n,256,s,fork->ready,r,mixer->read,mixer->gain,x,sc_read,sc_gain,shortcut);
        else if (dual) wide_norm<true><<<n,256,0,s>>>(r,mixer->read,mixer->gain,x,sc_read,sc_gain,shortcut);
        if (moe && fork) {
            fork->start();
            if (n==1) fork->route(*moe,shortcut);
            else {
                moe->batch_route(shortcut,n,fork->stream);
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventRecord(fork->done,fork->stream));
            }
        }
        if (mixer) {
            if (!dual) mixer->input(r,x,s,n);
            if (n==1) {
                if (gdp) gdp->run(x,y,pos,s);
                else dsa->run(x,y,pos,s);
            } else if (gdp) gdp->batch(x,y,pos,n,s,fork ? fork->separate : nullptr);
            else dsa->batch(x,y,pos,n,s,fork ? fork->separate : nullptr);
            HIP_OK(hipGetLastError());
            mixer->add(r,y,s,n,scale);
            if(scale) scale+=3;
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"mix",idx,r+t*wide,wide,s);
        }
        if (ffn) {
            ffn->input(r,x,s,n);
            ff_in.apply(x,x,n,s);
            if (n==1) {
                if (dense) dense->run(x,y,s);
                else moe->finish(x,y,s,fork->done);
            } else if (dense) dense->batch(x,y,n,s);
            else if (fork) moe->batch_finish(x,y,n,s,fork->separate,fork->done);
            else moe->batch(shortcut,x,y,n,s);
            HIP_OK(hipGetLastError());
            ffn->add(r,y,s,n,scale);
        }
        if (trace) for (int t=0;t<n;++t) dump(pos+t,"b",idx,r+t*wide,wide,s);
    }
};


} // namespace nemo
