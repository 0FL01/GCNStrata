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

#include "gdp.hpp"
#include "dsa.hpp"
#include "moe.hpp"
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

struct Reread {
    Observation& cursor;
    const int* ids;
    int window;
    bool second;
    float gain;
};

// Match the normal projected attention RMS before interpolating. A paid
// zero-gain control must leave the original output bitwise untouched.
__global__ void mix_observation(float* y,const float* obs,float gain) {
    __shared__ float part[4];
    const int t=threadIdx.x;
    float a=0,b=0;
    for(int i=t;i<width;i+=256) { a+=y[i]*y[i]; b+=obs[i]*obs[i]; }
    float yy=dsa_detail::sum256(a,part);
    float oo=dsa_detail::sum256(b,part);
    float scale=sqrtf((yy+1e-8f)/(oo+1e-8f));
    if(gain!=0) for(int i=t;i<width;i+=256) y[i]+=gain*(scale*obs[i]-y[i]);
}

struct Block {
    int idx;
    Layer l;
    std::unique_ptr<GDP> gdp;
    std::unique_ptr<TargetDSA> dsa;
    std::shared_ptr<MoE> moe;
    std::unique_ptr<Dense> dense;
    std::shared_ptr<Residual> mixer, ffn;
    const float *sc_read=nullptr, *sc_gain=nullptr;
    float *x, *y, *shortcut;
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
        if (dense || moe) ffn=std::make_unique<Residual>(l,"ffn");
    }
    // A second visit shares weights and transient workspace. All GPU work
    // is serialized by the owning stage and rejoins before scratch reuse.
    int visit=1;
    Block(const Block& src,int depth):idx(src.idx),l(src.l.model,src.l.prefix,src.l.ctx,src.l.scratch),
        moe(src.moe),mixer(src.mixer),ffn(src.ffn),
        sc_read(src.sc_read),sc_gain(src.sc_gain),x(src.x),y(src.y),shortcut(src.shortcut),visit(depth) {
        if(src.dsa) {
            // Query, selection and reduction scratch are stream-local; only
            // the two append-only arrays survive a visit. Register in KV,
            // index order on this block for digest, RAM and snapshot walks.
            dsa=std::make_unique<TargetDSA>(*src.dsa);
            dsa->cache=l.cache(dsa_detail::row_slots<true>);
            dsa->index=l.cache(dsa_detail::index_stride);
            return;
        }
        gdp=std::make_unique<GDP>(*src.gdp);
        gdp->ring_flush();
        gdp->history=l.state(src.l.states[0].count);
        gdp->matrix=l.state(src.l.states[1].count);
        gdp->read_history=gdp->read_matrix=gdp->next_history=gdp->next_matrix=nullptr;
    }
    // After ordinary DSA and before applying the mixer update. Keep the
    // original batch queries at the head of work; the rest of the attention
    // scratch is dead until the FFN. No append, index projection or selection.
    void reread(const Reread& plan,const float* r,int pos,int n,hipStream_t s) {
        using namespace dsa_detail;
        static_assert(tile_rows*heads*dim+wide <= TargetDSA::work_slots);
        auto& obs=plan.cursor;
        for(int t=0;t<n;++t) {
            obs.consume(l.model.think,plan.ids[t],pos+t,plan.window);
            if(!obs.active()) continue;
            const int start=obs.start(top), count=obs.end-start;
            if(start<0 || count<=0 || count>top || obs.end>=pos+t)
                throw std::runtime_error("invalid causal observation range");
            float* normal=y+t*width;
            const float* query=n==1 ? dsa->q : dsa->work+t*heads*dim;
            if(plan.second) {
                float* temp=dsa->work+n*heads*dim;
                HIP_OK(hipMemcpyAsync(temp,r+t*wide,wide*sizeof(float),hipMemcpyDeviceToDevice,s));
                mixer->add(temp,normal,s,1);
                mixer->input(temp,dsa->qin,s,1);
                q8(dsa->wq,dsa->qin,dsa->q,width,heads*dim,s);
                query=dsa->q;
            }
            // Fixed end even in a tile containing later controls or proposals.
            TargetDSA::attend_rows(query,dsa->cache+start*row_slots<true>,nullptr,dsa->o,
                                   count,1,dsa->partial,heads*(top/tile)*stride,s);
            q8(dsa->wo,dsa->o,dsa->qin,heads*dim,width,s);
            mix_observation<<<1,256,0,s>>>(normal,dsa->qin,plan.gain);
            HIP_OK(hipGetLastError());
        }
    }
    // Single-token path with deferred residual updates: each update is folded
    // into the next norm of the same residual (possibly in the next block).
    void step(float* r, int pos, hipStream_t s, Fork* fork, Pending& p, const Reread* plan) {
        if (mixer) {
            pending_norm(r,p,mixer->read,mixer->gain,x,moe?sc_read:nullptr,moe?sc_gain:nullptr,shortcut,s);
            if (moe) {
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventRecord(fork->ready,s));
                HIP_OK(hipStreamWaitEvent(fork->stream,fork->ready,0));
                moe->route(shortcut,fork->stream);
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventRecord(fork->done,fork->stream));
            }
            if (gdp) gdp->run(x,y,pos,s);
            else dsa->run(x,y,pos,s);
            HIP_OK(hipGetLastError());
            if(plan) reread(*plan,r,pos,1,s);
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
    void run(float* r, int pos, int n, hipStream_t s, Fork* fork, Pending* p=nullptr, const Reread* plan=nullptr) {
        if (p && n==1) return step(r,pos,s,fork,*p,plan);
        const bool dual = bool(moe);
        if (dual) wide_norm<true><<<n,256,0,s>>>(r,mixer->read,mixer->gain,x,sc_read,sc_gain,shortcut);
        if (moe && fork) {
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(fork->ready,s));
            HIP_OK(hipStreamWaitEvent(fork->stream,fork->ready,0));
            moe->route(shortcut,fork->stream);
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(fork->done,fork->stream));
        }
        if (mixer) {
            if (!dual) mixer->input(r,x,s,n);
            if (n==1) {
                if (gdp) gdp->run(x,y,pos,s);
                else dsa->run(x,y,pos,s);
            } else if (gdp) gdp->batch(x,y,pos,n,s);
            else dsa->batch(x,y,pos,n,s);
            HIP_OK(hipGetLastError());
            if(plan) reread(*plan,r,pos,n,s);
            mixer->add(r,y,s,n);
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"mix",idx,r+t*wide,wide,s);
        }
        if (ffn) {
            ffn->input(r,x,s,n);
            if (n==1) {
                if (dense) dense->run(x,y,s);
                else moe->finish(x,y,s,fork->done);
            } else if (dense) dense->batch(x,y,n,s);
            else moe->batch(shortcut,x,y,n,s);
            HIP_OK(hipGetLastError());
            ffn->add(r,y,s,n);
        }
        if (trace) for (int t=0;t<n;++t) dump(pos+t,"b",idx,r+t*wide,wide,s);
    }
};


} // namespace nemo
