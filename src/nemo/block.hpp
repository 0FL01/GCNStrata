#pragma once
#include "memory.hpp"
#include "mx_codec.hpp"

namespace nemo {
// BF16 embedding is a gather, not a dot product. Widen by appending
// sixteen zero bits. Target replicates into three streams; MTP uses one.
template<bool target>
__global__ void bf_embedding(const void* packed, float* dst) {
    const int col=blockIdx.x*256+threadIdx.x;
    const uint32_t bits=static_cast<const uint16_t*>(packed)[blockIdx.y*width+col];
    const float v=__uint_as_float(bits<<16);
    dst+=blockIdx.y*(target?wide:width)+col;
    dst[0]=v;
    if constexpr(target) dst[width]=dst[2*width]=v;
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

#include "gdp.hpp"
#include "dsa.hpp"
#include "moe.hpp"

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
    size_t early_runs=0;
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
        if (dense || moe) ffn=std::make_unique<Residual>(l,"ffn");
    }
    // On the last stage scaled writes must stay explicit. Index attention
    // is still independent of the routed part once input norms are complete.
    bool launch_route(int pos,hipStream_t s,Fork& fork,const float* gate,RouteFactor factor) {
        const bool early=front && pos>=dsa_detail::top;
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventRecord(fork.ready,s));
        HIP_OK(hipStreamWaitEvent(fork.stream,fork.ready,0));
        if (early) {
            ++early_runs;
            dsa->branch(x,pos,fork.stream);
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(front->cached,fork.stream));
        }
        moe->route(shortcut,fork.stream,gate,factor);
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventRecord(fork.done,fork.stream));
        return early;
    }
    // Single-token path with deferred residual updates: each update is folded
    // into the next norm of the same residual (possibly in the next block).
    void step(float* r, int pos, hipStream_t s, Fork* fork, Pending& p, const float* gate_r, float* gate_shortcut, const float* read_r, RouteFactor factor) {
        if (mixer) {
            if (gate_r) {
                wide_norm<true><<<1,256,0,s>>>(gate_r,mixer->read,mixer->gain,x,sc_read,sc_gain,gate_shortcut);
                HIP_OK(hipGetLastError());
            }
            if (read_r) wide_norm<true><<<1,256,0,s>>>(read_r,mixer->read,mixer->gain,x,sc_read,sc_gain,shortcut);
            else pending_norm(r,p,mixer->read,mixer->gain,x,moe?sc_read:nullptr,moe?sc_gain:nullptr,shortcut,s);
            const bool early=moe && launch_route(pos,s,*fork,gate_r?gate_shortcut:nullptr,factor);
            if (gdp) gdp->run(x,y,pos,s);
            else if (early) dsa->run_front(x,y,pos,*front,s);
            else dsa->run(x,y,pos,s);
            HIP_OK(hipGetLastError());
            p={y,nullptr,mixer->write,mixer->retain};
        }
        if (ffn) {
            pending_norm(r,p,ffn->read,ffn->gain,x,nullptr,nullptr,nullptr,s);
            const float* routed=nullptr;
            if (dense) dense->run(x,y,s);
            else { moe->finish(x,y,s,fork->done,false); routed=moe->routed; }
            HIP_OK(hipGetLastError());
            p={y,routed,ffn->write,ffn->retain};
        }
    }
    void run(float* r, int pos, int n, hipStream_t s, Fork* fork, Pending* p=nullptr, const float* scale=nullptr,
             const float* gate_r=nullptr, float* gate_shortcut=nullptr, const float* read_r=nullptr,
             RouteFactor factor=RouteFactor::Full) {
        if (factor!=RouteFactor::Full && (idx!=38 || !gate_r || read_r || scale))
            throw std::runtime_error("invalid B38 route factor");
        const bool dual = bool(moe);
        if ((gate_r || read_r) && (!dual || (gate_r && !gate_shortcut) || (p && *p))) throw std::runtime_error("invalid route override");
        if (p && n==1) return step(r,pos,s,fork,*p,gate_r,gate_shortcut,read_r,factor);
        if (dual) {
            if (gate_r) {
                wide_norm<true><<<n,256,0,s>>>(gate_r,mixer->read,mixer->gain,x,sc_read,sc_gain,gate_shortcut);
                HIP_OK(hipGetLastError());
            }
            // Alter the two normalized reads, never the pointer receiving the residual update.
            wide_norm<true><<<n,256,0,s>>>(read_r ? read_r : r,mixer->read,mixer->gain,x,sc_read,sc_gain,shortcut);
        }
        const float* route_gate = gate_r ? gate_shortcut : nullptr;
        const bool early=n==1 && moe && fork && launch_route(pos,s,*fork,route_gate,factor);
        if (mixer) {
            if (!dual) mixer->input(r,x,s,n);
            if (n==1) {
                if (gdp) gdp->run(x,y,pos,s);
                else if (early) dsa->run_front(x,y,pos,*front,s);
                else dsa->run(x,y,pos,s);
            } else if (gdp) gdp->batch(x,y,pos,n,s);
            else dsa->batch(x,y,pos,n,s);
            HIP_OK(hipGetLastError());
            mixer->add(r,y,s,n,scale);
            if(scale) scale+=3;
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"mix",idx,r+t*wide,wide,s);
        }
        if (ffn) {
            ffn->input(r,x,s,n);
            if (n==1) {
                if (dense) dense->run(x,y,s);
                else moe->finish(x,y,s,fork->done);
            } else if (dense) dense->batch(x,y,n,s);
            else moe->batch(shortcut,x,y,n,s,route_gate,factor);
            HIP_OK(hipGetLastError());
            ffn->add(r,y,s,n,scale);
        }
        if (trace) for (int t=0;t<n;++t) dump(pos+t,"b",idx,r+t*wide,wide,s);
    }
};


} // namespace nemo
