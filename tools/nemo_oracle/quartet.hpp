#pragma once
#include <future>

// Four T=1 ranks. Full Blocks remain allocated for the same-ELF oracle;
// the timed TP path touches only compact local GDP, shared and MX planes
// plus replicated router/compress/expand, GDP Out and residual parameters.
namespace quartet_probe {
using namespace nemo;
using namespace nemo::gdp_detail;
namespace mx=moe_detail;
using span_probe::layers;
using span_probe::frames;
using span_probe::append;
using twin_probe::Image;
using twin_probe::verify;
constexpr int ways=4,H=heads/ways,local=mx::hidden/ways,part=mx::latent/ways;
static_assert(H==6 && local==1024 && part==192 && mx::picks==10);

// One writer per (edge,rank,stripe); no reuse until all streams drain.
// A CTA always publishes before waiting, including on the fork stream.
// No inter-CTA waits on this device. Bound even a missing queue/peer;
// never consume an unready slot, and reject the entire trial on the host.
struct alignas(64) Door { unsigned ready,failed; };
template<int N,int C> struct Link {
    struct Side { float data[N]; Door door[C]; } side[ways];
    __device__ bool join(int rank,int b) {
        __threadfence_system();
        __syncthreads();
        auto& me=side[rank].door[b];
        const int t=threadIdx.x;
        if(!t) __hip_atomic_store(&me.ready,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        unsigned ok=1;
        if(t<ways && t!=rank) {
            ok=0;
            for(int i=0;i<8192 && !ok;++i)
                ok=__hip_atomic_load(&side[t].door[b].ready,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);
        }
        if(!__syncthreads_or(!ok)) return true;
        if(!t) me.failed=1;
        return false;
    }
    void check(int edge,const char* label) const {
        for(int d=0;d<ways;++d) for(int b=0;b<C;++b) {
            auto& bell=side[d].door[b];
            if(!bell.ready || bell.failed) throw std::runtime_error(std::string(label)+" handshake edge="+
                std::to_string(edge)+" rank="+std::to_string(d)+" stripe="+std::to_string(b));
        }
    }
};
struct Edge {
    Link<H*dv,2> gate;
    Link<mx::picks*mx::latent,mx::picks> rows;
    Link<part,1> mix;
    Link<width,8> shared;
};
__device__ float finish(const float (&a)[ways]) { return (a[0]+a[2])+(a[1]+a[3]); }

__global__ void gate(Edge* e,int rank,float* x) {
    const int i=blockIdx.x*part+threadIdx.x;
    static_assert(H*dv==2*part);
    e->gate.side[rank].data[i]=x[rank*H*dv+i];
    if(!e->gate.join(rank,blockIdx.x)) return;
#pragma unroll
    for(int d=0;d<ways;++d) if(d!=rank) x[d*H*dv+i]=e->gate.side[d].data[i];
}
__global__ void shared_sum(Edge* e,int rank,float* x) {
    const int i=blockIdx.x*(2*part)+threadIdx.x;
    static_assert(width==8*2*part);
    float own[2];
#pragma unroll
    for(int j=0;j<2;++j) e->shared.side[rank].data[i+j*part]=own[j]=x[i+j*part];
    if(!e->shared.join(rank,blockIdx.x)) return;
#pragma unroll
    for(int j=0;j<2;++j) {
        float a[ways];
#pragma unroll
        for(int d=0;d<ways;++d) a[d]=d==rank?own[j]:e->shared.side[d].data[i+j*part];
        x[i+j*part]=finish(a);
    }
}
// Reduce-scatter one pick per CTA. Keep only the owner's 192 finished
// columns in HBM, at their canonical offsets for the independent oracle.
__global__ void scatter(Edge* e,int rank,float* rows) {
    const int i=blockIdx.x*mx::latent+threadIdx.x, o=i+rank*part;
#pragma unroll
    for(int d=0;d<ways;++d) e->rows.side[rank].data[i+d*part]=rows[i+d*part];
    if(!e->rows.join(rank,blockIdx.x)) return;
    float a[ways];
#pragma unroll
    for(int d=0;d<ways;++d) a[d]=d==rank?rows[o]:e->rows.side[d].data[o];
    rows[o]=finish(a);
}
// Move 192 mixed words, not 10 x 768 partial rows per peer. Match
// mix_norm's ordered FMA chain, then its three-column, four-wave norm.
__global__ void mix(Edge* e,int rank,const float* rows,const float* weights,const float* norm,float* out) {
    __shared__ float all[mx::latent],partial[4];
    const int t=threadIdx.x;
    if(t<part) {
        float v=0;
#pragma unroll
        for(int k=0;k<mx::picks;++k) v=fmaf(weights[k],rows[k*mx::latent+rank*part+t],v);
        e->mix.side[rank].data[t]=all[rank*part+t]=v;
    }
    if(!e->mix.join(rank,0)) return;
    if(t<part) {
#pragma unroll
        for(int d=0;d<ways;++d) if(d!=rank) all[d*part+t]=e->mix.side[d].data[t];
    }
    __syncthreads();
    float a=all[t],b=all[t+256],c=all[t+512];
    float ss=mx::sum_wave(a*a+b*b+c*c);
    if(!(t&63)) partial[t/64]=ss;
    __syncthreads();
    ss=(partial[0]+partial[1])+(partial[2]+partial[3]);
    float inv=rsqrtf(ss/mx::latent+1.e-5f);
#pragma unroll
    for(int j=0;j<3;++j) out[t+j*256]=all[t+j*256]*inv*norm[t+j*256];
}

// Compact GGUF at load, before any router runs. Up owns 32 consecutive
// output rows at a time; Down owns the matching 32-column block. Store
// literal E8M0 bytes to keep escapes independent of the old wave geometry.
constexpr int count=mx::bank_blocks/ways;
template<bool Up> __global__ void slice_mx(const unsigned char* src,mx::Words* w,unsigned char* scales,int rank) {
    constexpr int stride=Up?32*(mx::latent/32):1;
    int i=blockIdx.x*256+threadIdx.x;
    src+=17*((ways*(i/stride)+rank)*stride+i%stride);
    scales[i]=src[0];
    __builtin_memcpy(w+i,src+1,16);
}
template<bool Up> const mx::Words* bank(Layer& l,int rank) {
    constexpr int chunk=mx::bank_blocks/16;
    static_assert(chunk%(ways*32*24)==0 && chunk%(ways*256)==0);
    auto key=l.prefix+(Up?"ffn_up_exps.weight":"ffn_down_exps.weight");
    if(l.model.bytes(key)!=17*size_t(mx::bank_blocks)) throw std::runtime_error("MX extent");
    auto* src=static_cast<const unsigned char*>(l.model.data(key));
    auto* tmp=reinterpret_cast<unsigned char*>(l.workspace(17*chunk/4));
    auto* w=static_cast<mx::Words*>(l.reserve(17*size_t(count)));
    auto* scales=reinterpret_cast<unsigned char*>(w+count);
    for(int i=0;i<mx::bank_blocks;i+=chunk) {
        HIP_OK(hipMemcpy(tmp,src+17*i,17*chunk,hipMemcpyHostToDevice));
        slice_mx<Up><<<chunk/(ways*256),256>>>(tmp,w+i/ways,scales+i/ways,rank);
        HIP_OK(hipGetLastError());
    }
    HIP_OK(hipDeviceSynchronize());
    return w;
}

// mx_single tile with 8 Up or 16 Down lanes per row. Down lane L
// evaluates original blocks 4L+rank and 4L+rank+64, then XOR32..4.
template<bool Up> __global__ void project_mx(const mx::Words* __restrict__ w,const int* ids,
                                           const mx::Packed* packed,float* y) {
    constexpr int rows=Up?local:mx::latent, blocks=(Up?mx::latent:local)/32;
    constexpr int lanes=Up?8:16, rounds=blocks/lanes;
    using Panel=mx::ActivationRow<blocks>;
    __shared__ Panel panel;
    const int t=threadIdx.x,k=blockIdx.y,l=t%lanes,row=(blockIdx.x*128+t)/lanes*2;
    const auto& src=reinterpret_cast<const Panel*>(packed)[Up?0:k];
    mx::Words input;
    float sc;
    if(t<4*blocks) input=src.digit[t/blocks][t%blocks];
    if(t<blocks) sc=src.scale[t];
    const int base=(mx::uniform_load(ids+k)*rows+row)*blocks+l;
    mx::Words code[rounds][2];
    unsigned exp[rounds][2];
#pragma unroll
    for(int j=0;j<rounds;++j) {
#pragma unroll
        for(int r=0;r<2;++r) {
            int i=base+r*blocks+j*lanes;
            code[j][r]=w[i]; exp[j][r]=reinterpret_cast<const unsigned char*>(w+count)[i];
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    if(t<4*blocks) panel.digit[t/blocks][t%blocks]=input;
    if(t<blocks) panel.scale[t]=sc;
    __syncthreads();
    float v[2]={};
#pragma unroll
    for(int j=0;j<rounds;++j) {
        int b=l+j*lanes;
        int hi[2]={},lo[2]={};
#pragma unroll
        for(int q=0;q<8;++q) {
#pragma unroll
            for(int r=0;r<2;++r) {
                unsigned a=mx::mx_single::unpack(code[j][r][q&3]>>(q>=4?4:0));
                hi[r]=__builtin_amdgcn_sdot4(a,panel.digit[q/4][b][q&3],hi[r],false);
                lo[r]=__builtin_amdgcn_sdot4(a,panel.digit[2+q/4][b][q&3],lo[r],false);
            }
        }
#pragma unroll
        for(int r=0;r<2;++r) {
            float dot=float(hi[r]*254+lo[r])*panel.scale[b];
            v[r]+=mx::byte_scale(exp[j][r])*(0.5f*dot);
        }
    }
#pragma unroll
    for(int r=0;r<2;++r) {
#pragma unroll
        for(int d=lanes/2;d;d>>=1) v[r]+=__shfl_xor(v[r],d,64);
        if(!l) y[k*rows+row+r]=Up?mx::activate(v[r]):v[r];
    }
}

struct Shard {
    span_probe::Planes w;
    const q8i::I *up,*down;
    const mx::Words *mu,*md;
    void load(Block& b,int rank) {
        if(!b.gdp) throw std::runtime_error("expected GDP");
        w=span_probe::slice(b.l,rank*H,H);
        if(!b.moe) return;
        up=twin_probe::stripe<ways>(b.l,rank,true);
        down=twin_probe::stripe<ways>(b.l,rank,false);
        mu=bank<true>(b.l,rank);
        md=bank<false>(b.l,rank);
    }
    void route(MoE& m,const float* sc,Edge* e,int rank,Fork& f) {
        auto s=f.stream;
        (m.gate_bf16?mx::route_raw<true>:mx::route_raw<false>)<<<mx::experts/4,256,0,s>>>(
            m.gate,sc,m.logits,m.bias,m.ids,m.weights,m.counter);
        q8(m.compress,sc,m.z,width,mx::latent,s);
        mx::pack<24><<<mx::latent/64,64,0,s>>>(m.z,m.packed);
        project_mx<true><<<dim3(local/32,mx::picks),128,0,s>>>(mu,m.ids,m.packed,m.h);
        mx::pack<32><<<mx::picks*local/64,64,0,s>>>(m.h,m.packed);
        project_mx<false><<<dim3(mx::latent/16,mx::picks),128,0,s>>>(md,m.ids,m.packed,m.rows);
        scatter<<<mx::picks,part,0,s>>>(e,rank,m.rows);
        mix<<<1,256,0,s>>>(e,rank,m.rows,m.weights,m.norm,m.z);
        publish_kernel(q8i::prefetch<24,16,0>,width/32,1024,s,f.done,
                       static_cast<const q8i::I*>(m.expand),reinterpret_cast<const q8i::F*>(m.z),m.routed,width);
        HIP_OK(hipGetLastError());
    }
    void step(Block& b,int rank,float* r,Pending& p,Fork& f,hipStream_t s,Edge* e) {
        auto& g=*b.gdp;
        pending_norm(r,p,b.mixer->read,b.mixer->gain,b.x,b.sc_read,b.sc_gain,b.shortcut,s,b.moe?f.ready:nullptr);
        if(b.moe) { f.start(); route(*b.moe,b.shortcut,e,rank,f); }
        constexpr int rows=H*(dk+steps*dk+steps*dv+dv)+16+((H*steps+15)/16)*16;
        const int o=rank*H;
        auto* raw=g.slot;
        span_probe::project_heads<H><<<rows/16,512,0,s>>>(w,b.x,raw);
        head_step<<<H,1024,0,s>>>(g.matrix,g.matrix,g.history,g.history,raw,
            g.cq+4*o*dk,g.ck+4*o*steps*dk,g.cv+4*o*steps*dv,raw+channels,raw+channels+heads,
            g.a_log+o,g.dt_bias+o,raw+token_words-nv,g.norm+o*dv,g.output+o*dv);
        gate<<<2,part,0,s>>>(e,rank,g.output);
        q8i::launch_prefetch<nv/32,4,2>(g.wo,g.output,b.y,width,s);
        p={b.y,nullptr,b.mixer->write,b.mixer->retain};
        if(!b.moe) return;
        pending_norm(r,p,b.ffn->read,b.ffn->gain,b.x,nullptr,nullptr,nullptr,s);
        auto* h=b.moe->shared_h;
        q8i::launch_prefetch<96,4,3,mx::Activated>(up,b.x,h,local,s);
        twin_probe::striped_down<ways><<<width/32,256,0,s>>>(down,reinterpret_cast<const q8i::F*>(h),b.y);
        shared_sum<<<8,part,0,s>>>(e,rank,b.y);
        HIP_OK(hipStreamWaitEvent(s,f.done,0));
        p={b.y,b.moe->routed,b.ffn->write,b.ffn->retain};
    }
};
using Rank=twin_probe::SpanRank<Edge,Shard>;
using Group=std::array<std::unique_ptr<Rank>,ways>;

// Audit all four exchanges at every edge before benchmarking, including
// pre-Q8 values. In timed runs recheck the final intermediates of every
// block, every residual and every recurrent bank outside the clock.
struct Sample {
    float gate[nv],shared[width],z[mx::latent],routed[width],weights[mx::picks];
    int ids[mx::picks];
    float rows[mx::picks][mx::latent];
};
__global__ void save(Sample* a,const float* g,const float* y,const float* z,const float* routed,
                     const float* weights,const int* ids,const float* rows) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<nv) a->gate[i]=g[i];
    if(i<width) a->shared[i]=y[i];
    if(!rows) return;
    if(i<width) a->routed[i]=routed[i];
    if(i<mx::latent) a->z[i]=z[i];
    if(i<mx::picks) { a->weights[i]=weights[i]; a->ids[i]=ids[i]; }
    a->rows[i/mx::latent][i%mx::latent]=rows[i];
}
template<class R> void issue(R& q,bool tp,Sample* audit,int rank) {
    HIP_OK(hipSetDevice(q.device));
    for(int t=0;t<frames;++t) {
        Pending p;
        auto* r=q.r+t*wide;
        for(int j=0;j<layers;++j) {
            auto& b=*q.blocks[j];
            const int i=t*layers+j;
            if(tp) q.shards[j].step(b,rank,r,p,q.fork,q.stream,q.mail+i);
            else b.step(r,t,q.stream,&q.fork,p);
            if(audit) {
                auto* m=b.moe.get();
                save<<<mx::picks*mx::latent/256,256,0,q.stream>>>(audit+i,b.gdp->output,b.y,
                    m?m->z:nullptr,m?m->routed:nullptr,m?m->weights:nullptr,m?m->ids:nullptr,m?m->rows:nullptr);
            }
            HIP_OK(hipGetLastError());
        }
        flush(r,p,q.stream);
        HIP_OK(hipGetLastError());
    }
    HIP_OK(hipStreamSynchronize(q.stream));
}
Image state(const Group& ranks,int n) {
    Image v;
    for(int j=0;j<layers;++j) {
        auto take=[&](float* GDPRecurrence::*field,int offset,int per) {
            for(int d=0;d<n;++d) {
                HIP_OK(hipSetDevice(d));
                auto& g=*ranks[d]->blocks[j]->gdp;
                append(v,g.*field+offset,(heads/n)*per);
            }
        };
        for(int t=0;t<3;++t) {
            take(&GDPRecurrence::history,t*channels,dk);
            take(&GDPRecurrence::history,t*channels+nq,steps*dk);
            take(&GDPRecurrence::history,t*channels+nq+nk,steps*dv);
        }
        take(&GDPRecurrence::matrix,0,dv*dk);
    }
    return v;
}
Image replica(Rank& q) {
    HIP_OK(hipSetDevice(q.device));
    Image v;
    append(v,q.r,frames*wide);
    for(auto& b:q.blocks) {
        append(v,b->gdp->output,nv);
        if(!b->moe) continue;
        append(v,b->moe->z,mx::latent);
        append(v,b->moe->routed,width);
    }
    append(v,q.blocks.back()->y,width);
    return v;
}
int run(const char* path) {
    int devices=0;
    HIP_OK(hipGetDeviceCount(&devices));
    if(devices!=ways || !mi50_plan() || trace) throw std::runtime_error("need 4 GPUs, NEMO_DECODE_PLAN=mi50 and no trace");
    Model model(path);
    constexpr int edges=frames*layers;
    constexpr size_t bytes=edges*sizeof(Edge);
    Edge* host=nullptr;
    HIP_OK(hipSetDevice(0));
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),bytes,hipHostMallocPortable|hipHostMallocCoherent|hipHostMallocMapped));
    std::unique_ptr<Edge,decltype(&hipHostFree)> storage(host,&hipHostFree);
    Group ranks;
    Sample* audit[ways];
    for(int d=0;d<ways;++d) {
        HIP_OK(hipSetDevice(d));
        hipDeviceProp_t prop{};
        HIP_OK(hipGetDeviceProperties(&prop,d));
        if(std::strncmp(prop.gcnArchName,"gfx906",6)) throw std::runtime_error("need gfx906");
        ranks[d]=std::make_unique<Rank>(model,d,d,host);
        audit[d]=static_cast<Sample*>(ranks[d]->pool.reserve(edges*sizeof(Sample)));
        HIP_OK(hipMemset(audit[d],0,edges*sizeof(Sample)));
    }
    std::vector<float> input(frames*wide);
    std::mt19937 rng(1937);
    for(float& v:input) v=std::uniform_real_distribution<float>(-1.f,1.f)(rng);
    Image ref,canonical;
    std::vector<Sample> oracle(edges),actual(edges);
    auto trial=[&](bool tp,bool capture=false) {
        std::memset(host,0,bytes);
        const int n=tp?ways:1;
        for(int d=0;d<n;++d) ranks[d]->prepare(input);
        // Independent producer per GPU; no host wait between dispatches.
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        std::future<void> workers[ways];
        for(int d=0;d<n;++d) workers[d]=std::async(std::launch::async,[&,d]{
            issue(*ranks[d],tp,capture?audit[d]:nullptr,d);
        });
        for(int d=0;d<n;++d) workers[d].get();
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/frames;
        if(tp) for(int i=0;i<edges;++i) {
            host[i].gate.check(i,"GDP");
            if(!ranks[0]->blocks[i%layers]->moe) continue;
            host[i].rows.check(i,"MX");
            host[i].mix.check(i,"mix"); host[i].shared.check(i,"shared");
        }
        auto banks=state(ranks,n);
        if(canonical.empty()) canonical=banks;

        for(int d=0;d<n;++d) {
            auto v=replica(*ranks[d]);
            if(ref.empty()) ref=v;
            if(!capture) { verify("replica",ref,v); continue; }
            HIP_OK(hipMemcpy(actual.data(),audit[d],edges*sizeof(Sample),hipMemcpyDeviceToHost));
            if(!tp) oracle=actual;
            for(int i=0;i<edges;++i) {
                auto& a=actual[i]; auto& b=oracle[i];
                auto match=[&](const char* name,const void* x,const void* y,size_t bytes) {
                    if(std::memcmp(x,y,bytes)) throw std::runtime_error(std::string(name)+" mismatch at edge "+
                        std::to_string(i)+" rank "+std::to_string(d));
                };
                match("GDP",a.gate,b.gate,sizeof(a.gate));
                match("block output",a.shared,b.shared,sizeof(a.shared));
                if(!ranks[d]->blocks[i%layers]->moe) continue;
                match("ids",a.ids,b.ids,sizeof(a.ids));
                match("weights",a.weights,b.weights,sizeof(a.weights));
                for(int k=0;k<mx::picks;++k) match("MX",a.rows[k]+d*part,b.rows[k]+d*part,part*sizeof(float));
                match("mix",a.z,b.z,sizeof(a.z));
                match("expand",a.routed,b.routed,sizeof(a.routed));
            }
            verify("replica",ref,v);
        }
        verify("state",canonical,banks);
        return us;
    };
    trial(false,true);
    trial(true,true);
    std::vector<double> base,times;
    for(int i=0;i<18;++i) {
        const bool tp=i%4==1 || i%4==2;
        double us=trial(tp);
        (tp?times:base).push_back(us);
        std::printf("%s B15..18 %.2f us/chain\n",tp?"quartet":"base",us);
    }
    std::sort(base.begin(),base.end());
    std::sort(times.begin(),times.end());
    std::printf("quartet=0,1,2,3 audited_edges=%d replica_words=%zu x4 state_words=%zu exact median_us=%.2f->%.2f us/block=%.2f saved_us=%.2f ratio=%.4f\n",
                edges,ref.size(),canonical.size(),base[4],times[4],times[4]/layers,base[4]-times[4],times[4]/base[4]);
    return 0;
}
} // namespace quartet_probe
