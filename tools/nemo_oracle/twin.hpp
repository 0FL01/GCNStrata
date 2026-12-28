#pragma once
// nemo-route --twin: two symmetric T=1 ranks, real B15..18, ideal 5+5 EP.
// This probe intentionally keeps both expert banks resident on BOTH ranks.
// It measures the balanced service time, not the memory or skew of PP2xTP2.
// --owners uses the same allocations but reads expert weights only on
// their static rank, id mod 2. Same ten picks, now physically skewed.
namespace twin_probe {
using namespace nemo;
using namespace nemo::gdp_detail;
namespace mx=moe_detail;
using span_probe::frames;
using span_probe::layers;
constexpr int H=heads/2, picks=mx::picks/2, latent=mx::latent, hidden=mx::hidden;
static_assert(H==12 && picks==5 && hidden==4096 && latent==768);

// Both directions in one dispatch. Each CTA publishes a disjoint stripe
// before it waits; neither a grid barrier nor a peer stream event is needed.
// One system doorbell per CTA, not a stream of 128 PCIe reads per poll.
// Slots are single-use between host drains. On timeout, finish with zeros
// (never load unpublished data); the host rejects the whole trial.
constexpr int lanes=128;
template<int N,int C> struct alignas(64) Link {
    static_assert(N%(C*lanes)==0);
    struct alignas(64) Door { unsigned ready,failed; };
    struct Side { float data[N]; Door door[C]; } side[2];
};
struct alignas(64) Owned {
    struct alignas(64) Ticket { unsigned sender,received,failed; };
    float data[2*picks][latent];
    Ticket ticket[2*picks];
};
// One writer per whole expert. A 5+5 distribution is neither enforced nor
// expected. The owner never publishes a partially accumulated expert row.
__global__ void handoff(Owned* mail,int rank,const int* ids,float* rows) {
    const int k=blockIdx.x, t=threadIdx.x;
    auto& q=mail->ticket[k];
    auto* out=rows+k*latent;
    const unsigned owner=mx::uniform_load(ids+k)&1;
    if (owner==unsigned(rank)) {
        for(int i=t;i<latent;i+=lanes) mail->data[k][i]=out[i];
        __threadfence_system(); __syncthreads();
        if(!t) __hip_atomic_store(&q.sender,owner+1,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        __shared__ unsigned seen;
        if(!t) {
            unsigned value=0;
            for(int j=0;j<8192 && !value;++j)
                value=__hip_atomic_load(&q.sender,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);
            seen=value;
            if(value!=owner+1) q.failed=1;
            q.received=unsigned(rank)+1;
        }
        __syncthreads();
        if(seen==owner+1) for(int i=t;i<latent;i+=lanes) out[i]=mail->data[k][i];
    }
}
struct Edge {
    Owned owned;
    Link<H*dv,2> gate;
    Link<picks*latent,6> experts;
    Link<width,4> shared;
};
template<bool Sum,int N,int C>
__global__ void swap_rows(Link<N,C>* e,int rank,float* x) {
    constexpr int stripe=N/C, count=stripe/lanes;
    const int b=blockIdx.x, t=threadIdx.x, i=b*stripe+t;
    auto& local=e->side[rank];
    auto& peer=e->side[1-rank];
    float a[count];
#pragma unroll
    for(int j=0;j<count;++j) a[j]=x[(Sum?0:rank*N)+i+j*lanes];
#pragma unroll
    for(int j=0;j<count;++j) local.data[i+j*lanes]=a[j];
    __threadfence_system();
    __syncthreads();
    __shared__ unsigned ok;
    if(!t) {
        __hip_atomic_store(&local.door[b].ready,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
        unsigned seen=0;
        for(int k=0;k<8192 && !seen;++k)
            seen=__hip_atomic_load(&peer.door[b].ready,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);
        if(!seen) local.door[b].failed=1;
        ok=seen;
    }
    __syncthreads();
#pragma unroll
    for(int j=0;j<count;++j) {
        float v=ok?peer.data[i+j*lanes]:0.f;
        if constexpr(Sum) x[i+j*lanes]=rank ? v+a[j] : a[j]+v;
        else x[(1-rank)*N+i+j*lanes]=v;
    }
}
template<bool Sum=false,int N,int C>
void exchange(Link<N,C>* e,int rank,float* x,hipStream_t s) {
    swap_rows<Sum,N,C><<<C,lanes,0,s>>>(e,rank,x);
    HIP_OK(hipGetLastError());
}

// Low-bit G32 from 10355419: each physical lane owns Ways*l+rank.
// Preserve all four ascending FMAs; only the final log2(Ways) XORs cross PCIe.
template<int Ways>
__global__ void striped_down(const q8i::I* __restrict__ w,const q8i::F* __restrict__ x,float* y) {
    constexpr int K=hidden/(32*Ways), lanes=32/Ways, S=width*K;
    static_assert(K==4*lanes);
    __shared__ q8i::I a[2*K];
    __shared__ float sc[K];
    const int i=threadIdx.x,l=i%lanes,row=blockIdx.x*32+i/lanes;
    q8i::F v=x[i];
    q8i::I lo[4],hi[4];
    __half ds[4];
#pragma unroll
    for(int p=0;p<4;++p) {
        const int j=row*K+l+p*lanes;
        lo[p]=w[j]; hi[p]=w[S+j]; ds[p]=reinterpret_cast<const __half*>(w+2*S)[j];
    }
    unsigned q; float scale;
    q8i::byte_digits(v,q,scale);
    reinterpret_cast<unsigned*>(a)[i]=q;
    if(!(i%8)) sc[i/8]=scale;
    __syncthreads();
    float z=0;
#pragma unroll
    for(int p=0;p<4;++p) {
        const int j=l+p*lanes;
        z=q8i::update(lo[p],hi[p],__half2float(ds[p]),a[2*j],a[2*j+1],sc[j],z);
    }
#pragma unroll
    for(int d=lanes/2;d;d>>=1) z+=__shfl_xor(z,d,64);
    if(!l) y[row]=z;
}
template<int Ways>
const q8i::I* stripe(Layer& l,int rank,bool up) {
    const auto key=l.prefix+(up?"ffn_up_shexp.weight":"ffn_down_shexp.weight");
    constexpr int local=hidden/Ways;
    const size_t bytes=size_t(width)*(local/32)*sizeof(QBlock);
    if(!l.model.is_q8(key) || l.model.bytes(key)!=Ways*bytes) throw std::runtime_error("shared extent");
    auto* src=static_cast<const unsigned char*>(l.model.data(key));
    std::vector<unsigned char> plain(bytes);
    const size_t stride=sizeof(QBlock)*(up?width:1);
    for(size_t j=0;j<bytes;j+=stride) std::memcpy(plain.data()+j,src+Ways*j+rank*stride,stride);
    auto buf=q8i::convert(plain.data(),bytes,up?width:local,up?local:width);
    auto* p=static_cast<q8i::I*>(l.reserve(bytes));
    HIP_OK(hipMemcpy(p,buf.data(),bytes,hipMemcpyHostToDevice));
    return p;
}

// Same MI50 planes and tiles. At grid.z=1 the kernel's pick index
// starts at zero; offset the ID and final row pointers, not the router.
template<bool Up>
void five(const mx::MxBank& w,const int* ids,const mx::Packed* p,float* y,hipStream_t s) {
    constexpr int tiles=(Up?hidden:latent)/mx::mx_single::tile<Up>;
    mx::project_planes<Up><<<dim3(tiles,picks),mx::mx_single::threads<Up>,0,s>>>(
        static_cast<const mx::Words*>(w.data),w.raw,ids,p,y,w.bias);
}
template<int Rank>
void stripe_experts(MoE& m,hipStream_t s) {
    namespace x=mx::mx_single;
    mx::project_planes<true,Rank><<<dim3(hidden/x::tile<true>,2*picks),x::threads<true>,0,s>>>(
        static_cast<const mx::Words*>(m.up.data),m.up.raw,m.ids,m.packed,m.h,m.up.bias);
    mx::pack<hidden/32><<<2*picks*hidden/64,64,0,s>>>(m.h,m.packed);
    mx::project_planes<false,Rank><<<dim3(latent/x::tile<false>,2*picks),x::threads<false>,0,s>>>(
        static_cast<const mx::Words*>(m.down.data),m.down.raw,m.ids,m.packed,m.rows,m.down.bias);
}
void route(MoE& m,const float* sc,Edge* e,int rank,Fork& f,bool owners) {
    auto s=f.stream;
    const int offset=rank*picks;
    (m.gate_bf16?mx::route_raw<true>:mx::route_raw<false>)<<<mx::experts/4,256,0,s>>>(
        m.gate,sc,m.logits,m.bias,m.ids,m.weights,m.counter);
    q8(m.compress,sc,m.z,width,latent,s);
    mx::pack<latent/32><<<latent/64,64,0,s>>>(m.z,m.packed);
    if(owners) {
        if(rank) stripe_experts<1>(m,s); else stripe_experts<0>(m,s);
        handoff<<<2*picks,lanes,0,s>>>(&e->owned,rank,m.ids,m.rows);
    } else {
        five<true>(m.up,m.ids+offset,m.packed,m.h,s);
        mx::pack<hidden/32><<<picks*hidden/64,64,0,s>>>(m.h,m.packed);
        five<false>(m.down,m.ids+offset,m.packed,m.rows+offset*latent,s);
        exchange(&e->experts,rank,m.rows,s);
    }
    mx::mix_norm<<<1,256,0,s>>>(m.rows,m.weights,m.norm,m.z);
    publish_kernel(q8i::prefetch<24,16,0>,width/32,1024,s,f.done,
                   static_cast<const q8i::I*>(m.expand),reinterpret_cast<const q8i::F*>(m.z),m.routed,width);
    HIP_OK(hipGetLastError());
}

struct Shard {
    bool owners=false;
    span_probe::Planes w;
    const q8i::I *up=nullptr,*down=nullptr;
    void load(Block& b,int rank) {
        w=span_probe::slice(b.l,rank*H,H);
        if(b.moe) { up=stripe<2>(b.l,rank,true); down=stripe<2>(b.l,rank,false); }
    }
    void step(Block& b,int rank,float* r,Pending& p,Fork& f,hipStream_t s,Edge* e) {
        auto& g=*b.gdp;
        pending_norm(r,p,b.mixer->read,b.mixer->gain,b.x,b.sc_read,b.sc_gain,b.shortcut,s,b.moe?f.ready:nullptr);
        if(b.moe) { f.start(); route(*b.moe,b.shortcut,e,rank,f,owners); }
        // Both ranks use zero-based scratch heads with canonical plane pitches.
        constexpr int rows=H*(dk+steps*dk+steps*dv+dv)+16+48;
        const int o=rank*H;
        auto* raw=g.slot;
        span_probe::project_heads<H><<<rows/16,512,0,s>>>(w,b.x,raw);
        head_step<<<H,1024,0,s>>>(g.matrix,g.matrix,g.history,g.history,raw,
            g.cq+4*o*dk,g.ck+4*o*steps*dk,g.cv+4*o*steps*dv,raw+channels,raw+channels+heads,
            g.a_log+o,g.dt_bias+o,raw+token_words-nv,g.norm+o*dv,g.output+o*dv);
        exchange(&e->gate,rank,g.output,s);
        q8i::launch_prefetch<nv/32,4,2>(g.wo,g.output,b.y,width,s);
        p={b.y,nullptr,b.mixer->write,b.mixer->retain};
        if(!b.moe) return;
        pending_norm(r,p,b.ffn->read,b.ffn->gain,b.x,nullptr,nullptr,nullptr,s);
        auto* h=b.moe->shared_h;
        q8i::launch_prefetch<96,4,3,mx::Activated>(up,b.x,h,hidden/2,s);
        striped_down<2><<<width/32,512,0,s>>>(down,reinterpret_cast<const q8i::F*>(h),b.y);
        exchange<true>(&e->shared,rank,b.y,s);
        HIP_OK(hipStreamWaitEvent(s,f.done,0));
        p={b.y,b.moe->routed,b.ffn->write,b.ffn->retain};
    }
};

template<class EdgeType,class ShardType> struct SpanRank {
    int device;
    hipStream_t stream;
    Fork fork;
    Layer pool;
    float* r;
    EdgeType* mail;
    std::array<std::unique_ptr<Block>,layers> blocks;
    ShardType shards[layers];
    // Caller selects the device before Fork construction.
    SpanRank(Model& model,int d,int rank,EdgeType* host):device(d),pool(model,"",1) {
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        void* mapped=nullptr;
        HIP_OK(hipHostGetDevicePointer(&mapped,host,0));
        mail=static_cast<EdgeType*>(mapped);
        r=pool.alloc(frames*wide);
        auto* scratch=pool.alloc(scratch_words);
        auto* buf=pool.alloc(3*tile_rows*width);
        for(int j=0;j<layers;++j) {
            blocks[j]=std::make_unique<Block>(model,15+j,1,scratch,buf);
            shards[j].load(*blocks[j],rank);
        }
        HIP_OK(hipDeviceSynchronize());
    }
    ~SpanRank() { (void)hipSetDevice(device); (void)hipStreamDestroy(stream); }
    void prepare(const std::vector<float>& input) {
        HIP_OK(hipSetDevice(device));
        for(auto& b:blocks) span_probe::reset(b->l);
        HIP_OK(hipMemcpy(r,input.data(),input.size()*sizeof(float),hipMemcpyHostToDevice));
        HIP_OK(hipDeviceSynchronize());
    }
};
using Rank=SpanRank<Edge,Shard>;
using Image=span_probe::Words;
// Final hidden of ALL frames and the last gated/route intermediates on
// BOTH replicas. This also catches a damaged exchange masked by later Q8.
Image replica(Rank& a) {
    HIP_OK(hipSetDevice(a.device));
    Image v;
    span_probe::append(v,a.r,frames*wide);
    for(auto& b:a.blocks) {
        span_probe::append(v,b->gdp->output,nv);
        if(b->moe) {
            span_probe::append(v,b->moe->rows,2*picks*latent);
            span_probe::append(v,b->moe->routed,width);
        }
    }
    return v;
}
Image state(Rank& a,Rank* b) {
    Image v;
    for(int j=0;j<layers;++j) {
        auto take=[&](float* GDPRecurrence::*field,int offset,int per) {
            for(auto* rank:{&a,b}) if(rank) {
                HIP_OK(hipSetDevice(rank->device));
                auto& g=*rank->blocks[j]->gdp;
                span_probe::append(v,g.*field+offset,(b?H:heads)*per);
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
void verify(const char* label,const Image& ref,const Image& v) {
    if(v==ref) return;
    auto diff=std::mismatch(v.begin(),v.end(),ref.begin(),ref.end());
    throw std::runtime_error(std::string(label)+" mismatch at word "+std::to_string(diff.first-v.begin()));
}
int run(const char* path,int first,int second,bool owners=false) {
    if(first==second || !mi50_plan() || trace) throw std::runtime_error("need distinct ranks, NEMO_DECODE_PLAN=mi50 and no trace");
    Model model(path);
    HIP_OK(hipSetDevice(first));
    constexpr size_t bytes=frames*layers*sizeof(Edge);
    Edge* host=nullptr;
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),bytes,hipHostMallocPortable|hipHostMallocCoherent|hipHostMallocMapped));
    std::unique_ptr<Edge,decltype(&hipHostFree)> storage(host,&hipHostFree);
    Rank a(model,first,0,host);
    HIP_OK(hipSetDevice(second));
    Rank b(model,second,1,host);
    Rank* ranks[]={&a,&b};
    if(owners) for(auto* q:ranks) {
        HIP_OK(hipSetDevice(q->device));
        for(int i=0;i<layers;++i) {
            q->shards[i].owners=true;
            // pack() also visits the unused half. Never read uninitialized bytes.
            if(auto& m=q->blocks[i]->moe) HIP_OK(hipMemset(m->h,0,2*picks*hidden*sizeof(float)));
        }
        HIP_OK(hipDeviceSynchronize());
    }
    std::array<unsigned,2*picks+1> histogram{};
    std::vector<float> input(frames*wide);
    std::mt19937 rng(1937);
    for(float& v:input) v=std::uniform_real_distribution<float>(-1.f,1.f)(rng);
    Image ref,canonical;
    auto trial=[&](bool twin) {
        std::memset(host,0,bytes);
        if(twin) b.prepare(input);
        a.prepare(input);
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        for(int t=0;t<frames;++t) {
            Pending p[2];
            for(int j=0;j<layers;++j) {
                if(!twin) {
                    a.blocks[j]->step(a.r+t*wide,t,a.stream,&a.fork,p[0]);
                    continue;
                }
                for(int d=0;d<2;++d) {
                    auto& q=*ranks[d];
                    HIP_OK(hipSetDevice(q.device));
                    q.shards[j].step(*q.blocks[j],d,q.r+t*wide,p[d],q.fork,q.stream,q.mail+t*layers+j);
                    if(j==layers-1) flush(q.r+t*wide,p[d],q.stream);
                    HIP_OK(hipGetLastError());
                }
            }
            if(!twin) { flush(a.r+t*wide,p[0],a.stream); HIP_OK(hipGetLastError()); }
        }
        if(twin) {
            HIP_OK(hipStreamSynchronize(b.stream));
            HIP_OK(hipSetDevice(first));
        }
        HIP_OK(hipStreamSynchronize(a.stream));
        const double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/frames;
        if(twin) for(int i=0;i<frames*layers;++i) {
            auto check_link=[&](auto& link,const char* name) {
                for(auto& side:link.side) for(auto& door:side.door) if(door.failed || !door.ready)
                    throw std::runtime_error(std::string(name)+" handshake failed at edge "+std::to_string(i));
            };
            check_link(host[i].gate,"GDP");
            if(a.blocks[i%layers]->moe) {
                if(owners) {
                    unsigned n=0;
                    for(auto& q:host[i].owned.ticket) {
                        if(q.failed || q.sender<1 || q.sender>2 || q.sender+q.received!=3)
                            throw std::runtime_error("expert ownership mismatch or missed ticket");
                        n+=q.sender==1;
                    }
                    ++histogram[n];
                } else check_link(host[i].experts,"MX");
                check_link(host[i].shared,"shared");
            }
        }
        auto out=replica(a),banks=state(a,twin?&b:nullptr);
        if(ref.empty()) { ref=out; canonical=banks; }
        verify("rank0",ref,out);
        if(twin) verify("rank1",ref,replica(b));
        verify("state",canonical,banks);
        return us;
    };
    trial(false);
    trial(true);
    std::vector<double> base,times;
    for(int i=0;i<18;++i) {
        const bool twin=(i%4==1 || i%4==2);
        double us=trial(twin);
        (twin?times:base).push_back(us);
        std::printf("%s B15..18 %.2f us/chain\n",twin?"twin":"base",us);
    }
    std::sort(base.begin(),base.end());
    std::sort(times.begin(),times.end());
    std::printf("twin=%d,%d replica_words=%zu x2 state_words=%zu exact median_us=%.2f->%.2f saved_us=%.2f ratio=%.4f\n",
                first,second,ref.size(),canonical.size(),base[4],times[4],base[4]-times[4],times[4]/base[4]);
    if(owners) {
        std::printf("static EP (even experts) counts incl warmup by number of picks on first GPU:");
        for(auto n:histogram) std::printf(" %u",n);
        std::printf("\n");
    }
    return 0;
}
} // namespace twin_probe
