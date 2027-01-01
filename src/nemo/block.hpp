#pragma once
#include "memory.hpp"
#include "repeat.hpp"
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
    repeat::Gains gains{};
    bool adjusted=false;
    void input(const float* r, float* x, hipStream_t s, int n) { wide_input(r,read,gain,x,s,n); }
    void add(float* r, const float* y, hipStream_t s, int n, const float* scale=nullptr, bool ordinary=false) {
        if(adjusted && !ordinary) repeat::apply<<<dim3(12,n),256,0,s>>>(r,y,gains);
        else if(scale) scaled_update<<<dim3(12,n),256,0,s>>>(r,y,write,retain,scale);
        else update<<<dim3(12,n),256,0,s>>>(r,y,write,retain);
    }
};

#include "bread.hpp"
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
    // Only BatchScratch competes with the mixer for the main slab. Serial
    // batch, model conversion and Engram may still use all 100 MiB.
    static constexpr size_t route_slots=18ull<<20; // 72 MiB
    static constexpr size_t total=route_slots+TargetDSA::parallel_slots;
    explicit Fork(Layer& global) {
        static_assert(sizeof(moe_detail::BatchScratch)<=route_slots*sizeof(float));
        static_assert(total>=scratch_words && TargetDSA::parallel_slots>=gdp_detail::batch_words);
        static_assert(gdp_detail::batch_words>=tile_rows*moe_detail::hidden);
        const bool overlap=mi50_plan() && !trace;
        global.scratch=global.alloc(overlap ? total : scratch_words);
        if (overlap) separate=global.scratch+route_slots;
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
    size_t early_runs=0;
    Block(Model& m, int i, int ctx, float* scratch, float* buf, const TargetDSA* first=nullptr): idx(i), l(m,"blk."+std::to_string(i)+".",ctx,scratch) {
        x=buf; y=x+tile_rows*width; shortcut=y+tile_rows*width;
        const auto spec=architecture::graph.blocks[i];
        if (spec.mixer==architecture::Mixer::Dense) dense=std::make_unique<Dense>(l);
        else {
            mixer=std::make_unique<Residual>(l,"attn");
            if (spec.mixer==architecture::Mixer::DSA) dsa=std::make_unique<TargetDSA>(l,first);
            else gdp=std::make_unique<GDP>(l);
            if (spec.moe) {
                moe=std::make_unique<MoE>(l);
                sc_read=wide_read(l,"moe_sc_read.weight"); sc_gain=l.f32("moe_sc_norm.weight");
            }
        }
        if (bread::enabled()) {
            if(dsa)for(int j=0;j<4;j++) dsa->adapter[j].load(l,i,bread::Key(j));
            if(moe)for(int j=0;j<2;j++) moe->adapter[j].load(l,i,bread::Key(j+bread::Up));
        }
        if (dsa && moe && mi50_plan()) front=std::make_unique<dsa_detail::Front>(l);
        if (dense || moe) ffn=std::make_unique<Residual>(l,"ffn");
    }
    // A repeat aliases only weights and scratch serialized by the stage.
    // Clone before ring_init. Layer owns new histories, not virtual weights.
    int visit=0,last_single=-1;
    const float* damping=nullptr;
    size_t singles=0,batch_rows=0,sparse=0;
    Block(const Block& b,int pass): idx(b.idx), l(b.l.model,b.l.prefix,b.l.ctx,b.l.scratch),
        sc_read(b.sc_read), sc_gain(b.sc_gain), x(b.x), y(b.y), shortcut(b.shortcut), visit(pass) {
        if(b.gdp) {
            gdp=std::make_unique<GDP>(*b.gdp);
            gdp->history=l.state(b.l.states.at(0).count);
            gdp->matrix=l.state(b.l.states.at(1).count);
        }
        if(b.dsa) {
            dsa=std::make_unique<TargetDSA>(*b.dsa);
            dsa->q=l.alloc(dsa_detail::heads*dsa_detail::dim);
            dsa->selected=reinterpret_cast<int*>(l.alloc(dsa_detail::top));
            dsa->cache=l.cache(b.l.caches.at(0).count);
            dsa->index=l.cache(b.l.caches.at(1).count);
        }
        if(b.moe) {
            moe=std::make_unique<MoE>(*b.moe);
            moe->ids=reinterpret_cast<int*>(l.alloc(moe_detail::picks));
            moe->routed=l.alloc(width);
        }
        if(b.dense) dense=std::make_unique<Dense>(*b.dense);
        if(b.mixer) mixer=std::make_unique<Residual>(*b.mixer);
        if(b.ffn) ffn=std::make_unique<Residual>(*b.ffn);
    }
    std::unique_ptr<repeat::Edge> edge;
    float *pre=nullptr, *route0=nullptr;
    size_t corrections=0;
    float* second=nullptr;
    const float* routed(int n) const {return n==1 ? moe->routed : moe->scratch->h;}
    void revise(float* r,const float* write,int n,hipStream_t s) {
        repeat::feedback_input<<<dim3(12,n),256,0,s>>>(pre,write,*edge);
        wide_input(pre,sc_read,sc_gain,shortcut,s,n);
        if(n==1) moe->route(shortcut,s);
        else moe->batch_route(shortcut,n,s);
        if(repeat::plan().inject(idx))
            repeat::correct<<<dim3(12,n),256,0,s>>>(r,routed(n),route0,*edge);
        HIP_OK(hipGetLastError());
        corrections+=n;
    }
    void damp() {
        const auto& p=repeat::plan();
        if(p.rule==repeat::query) {
            if(visit || bool(dsa)!=(idx==19)) throw std::logic_error("D26 query layout");
            if(dsa) {
                pre=l.alloc(tile_rows*wide);
                second=l.alloc(tile_rows*width);
            }
        } else if(p.rule==repeat::feedback) {
            if(!mixer || visit || bool(moe)!=(idx!=18)) throw std::logic_error("D26 edge layout");
            if(moe && (!p.pipe || p.inject(idx))) {
                edge=std::make_unique<repeat::Edge>(l.model,idx,p.echo);
                pre=l.alloc(tile_rows*wide);
                route0=l.alloc(tile_rows*width);
            }
        } else if(p.rule==repeat::matched || p.rule==repeat::projection) {
            for(auto* u:{mixer.get(),ffn.get()}) if(u) {
                u->gains=repeat::gains(l.model,idx,u==ffn.get(),visit);
                u->adjusted=true;
            }
        } else {
            float gain[6]; std::fill_n(gain,6,1.f/p.passes);
            auto* table=l.alloc(6);
            HIP_OK(hipMemcpy(table,gain,sizeof(gain),hipMemcpyHostToDevice));
            damping=table;
        }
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
            const float* routed=nullptr;
            if (dense) dense->run(x,y,s);
            else { moe->finish(x,y,s,fork->done,false); routed=moe->routed; }
            HIP_OK(hipGetLastError());
            p={y,routed,ffn->write,ffn->retain};
        }
    }
    void run(float* r, int pos, int n, hipStream_t s, Fork* fork, Pending* p=nullptr, const float* scale=nullptr, bool ordinary=false, float* tapped=nullptr) {
        if (damping || (mixer && mixer->adjusted) || (ffn && ffn->adjusted) ||
            (repeat::plan().corrector() && repeat::plan().covers(idx))) {
            if(p) flush(r,*p,s);
            p=nullptr; // do not let the fused decode path bypass the rule
            scale=damping;
            last_single=n==1 ? pos : -1;
            if(n==1) ++singles; else batch_rows+=n;
            if(dsa) sparse+=std::max(0,pos+n-std::max(pos,dsa_detail::top));
        }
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
            if(tapped && second) {
                // Probe from the provisional post-attention residual, but
                // commit a single write to the original input. The shortcut
                // and all keys (including this row) stay on the native path.
                HIP_OK(hipMemcpyAsync(pre,r,n*wide*sizeof(float),hipMemcpyDeviceToDevice,s));
                mixer->add(pre,y,s,n);
                mixer->input(pre,x,s,n);
                dsa->reread(x,second,pos,n,s,fork ? fork->separate : nullptr);
                repeat::midpoint<<<12*n,256,0,s>>>(y,second,repeat::plan().echo);
                HIP_OK(hipGetLastError());
                corrections+=n;
            } else if(tapped) HIP_OK(hipMemcpyAsync(tapped,y,n*width*sizeof(float),hipMemcpyDeviceToDevice,s));
            mixer->add(r,y,s,n,scale,ordinary);
            if(scale) scale+=3;
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"mix",idx,r+t*wide,wide,s);
        }
        if (ffn) {
            ffn->input(r,x,s,n);
            if (n==1) {
                if (dense) dense->run(x,y,s);
                else moe->finish(x,y,s,fork->done);
            } else if (dense) dense->batch(x,y,n,s);
            else if (fork) moe->batch_finish(x,y,n,s,fork->separate,fork->done);
            else moe->batch(shortcut,x,y,n,s);
            HIP_OK(hipGetLastError());
            ffn->add(r,y,s,n,scale,ordinary);
        }
        if (trace) for (int t=0;t<n;++t) dump(pos+t,"b",idx,r+t*wide,wide,s);
    }
};


} // namespace nemo
