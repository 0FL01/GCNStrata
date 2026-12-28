#pragma once
// nemo-route --swarmlet: B15..18, one sequence. Only rank zero has MX.
namespace swarmlet_probe {
using namespace nemo;
using namespace nemo::gdp_detail;
namespace mx=moe_detail;
using span_probe::layers;
using span_probe::frames;
using span_probe::append;
using twin_probe::Image;
using twin_probe::verify;
constexpr int small=6, large=heads-small, half=heads/2;
static_assert(small*dv+mx::latent==large*dv && large*dv==1152 && half*dv==768);
struct Edge {
    twin_probe::Link<large*dv,3> me;
    twin_probe::Link<half*dv,2> m;
};

// Keep every token's outputs for the oracle by directing the original stores
// to distinct rows, not by inserting observations on the critical path.
struct Rows {
    static constexpr int stride=mx::latent+nv+3*width;
    float *data=nullptr,*private_rows=nullptr;
    void init(Layer& l,bool owner) {
        data=l.alloc(frames*stride);
        if(owner) private_rows=l.alloc(frames*mx::picks*mx::latent);
    }
    void poison() {
        HIP_OK(hipMemset(data,0xff,frames*stride*sizeof(float)));
        if(private_rows) HIP_OK(hipMemset(private_rows,0xff,frames*mx::picks*mx::latent*sizeof(float)));
    }
    float* z(int t) const { return data+t*stride; }
    float* gate(int t) const { return z(t)+mx::latent; }
    float* wo(int t) const { return gate(t)+nv; }
    float* routed(int t) const { return wo(t)+width; }
    float* shared(int t) const { return routed(t)+width; }
    void collect(Image& out,bool me) const {
        if(me) append(out,data,frames*stride);
        else for(int t=0;t<frames;++t) append(out,gate(t),nv+width);
    }
};

template<int H,int O>
void heads_step(span_probe::Planes w,GDPRecurrence& g,float* raw,const float* x,float* gate,hipStream_t s) {
    constexpr int rows=span_probe::projected_rows<H>;
    static_assert(O+H<=heads && rows%16==0);
    span_probe::project_heads<H><<<rows/16,512,0,s>>>(w,x,raw);
    // Q/K/V and state start at local head zero; only stationary parameters
    // and the outgoing gate use the global head index.
    head_step<<<H,1024,0,s>>>(g.matrix,g.matrix,g.history,g.history,raw,
        g.cq+4*O*dk,g.ck+4*O*steps*dk,g.cv+4*O*steps*dv,raw+channels,raw+channels+heads,
        g.a_log+O,g.dt_bias+O,raw+token_words-nv,g.norm+O*dv,gate+O*dv);
}

// Publish z, not the expansion, to the local mixer. The owner can run its
// expansion while the exchange and Wo read the same immutable output row.
void route(MoE& m,const float* sc,Fork& f,hipEvent_t mixed) {
    f.start();
    auto s=f.stream;
    (m.gate_bf16?mx::route_raw<true>:mx::route_raw<false>)<<<mx::experts/4,256,0,s>>>(
        m.gate,sc,m.logits,m.bias,m.ids,m.weights,m.counter);
    HIP_OK(hipGetLastError());
    q8(m.compress,sc,m.z,width,mx::latent,s);
    mx::project_pair(m.up,m.down,m.ids,m.z,m.packed,m.h,m.rows,1,s);
    publish_kernel(mx::mix_norm,1,256,s,mixed,m.rows,m.weights,m.norm,m.z);
    publish_kernel(q8i::prefetch<24,16,0>,width/32,1024,s,f.done,
        static_cast<const q8i::I*>(m.expand),reinterpret_cast<const q8i::F*>(m.z),m.routed,width);
}
struct OwnerShard : Rows {
    span_probe::Planes w;
    hipEvent_t mixed{};
    ~OwnerShard() { if(mixed) (void)hipEventDestroy(mixed); }
    void load(Block& b,int) {
        if(!b.gdp || bool(b.moe)!=(b.idx<18)) throw std::runtime_error("unexpected swarmlet topology");
        init(b.l,bool(b.moe));
        if(b.moe) HIP_OK(hipEventCreateWithFlags(&mixed,hipEventDisableTiming | hipEventDisableSystemFence));
        w=span_probe::slice(b.l,0,b.moe?small:half);
    }
    void step(Block& b,int t,float* r,Pending& p,Fork& f,hipStream_t s,Edge* e) {
        auto& g=*b.gdp;
        g.output=gate(t);
        if(b.moe) {
            b.moe->rows=private_rows+t*mx::picks*mx::latent;
            b.moe->z=z(t);
            b.moe->routed=routed(t);
        }
        b.y=b.moe?shared(t):wo(t);
        if(!e) return b.step(r,t,s,&f,p);
        pending_norm(r,p,b.mixer->read,b.mixer->gain,b.x,b.sc_read,b.sc_gain,b.shortcut,s,b.moe?f.ready:nullptr);
        if(b.moe) {
            route(*b.moe,b.shortcut,f,mixed);
            heads_step<small,0>(w,g,g.slot,b.x,g.output,s);
            HIP_OK(hipStreamWaitEvent(s,mixed,0));
            // [z | heads 0..5] <-> [heads 6..23]. No packing or remote sum.
            twin_probe::exchange(&e->me,0,z(t),s);
        } else {
            heads_step<half,0>(w,g,g.slot,b.x,g.output,s);
            twin_probe::exchange(&e->m,0,g.output,s);
        }
        q8i::launch_prefetch<nv/32,4,2>(g.wo,g.output,wo(t),width,s);
        p={wo(t),nullptr,b.mixer->write,b.mixer->retain};
        if(!b.moe) return;
        pending_norm(r,p,b.ffn->read,b.ffn->gain,b.x,nullptr,nullptr,nullptr,s);
        b.moe->finish(b.x,b.y,s,f.done,false);
        p={b.y,b.moe->routed,b.ffn->write,b.ffn->retain};
    }
};
using Owner=twin_probe::SpanRank<Edge,OwnerShard>;

// Peer has no router, expert weights, MX scratch or shortcut projection.
struct PeerShard : Rows {
    Layer l;
    Residual mixer;
    std::unique_ptr<Residual> ffn;
    GDPRecurrence g{};
    span_probe::Planes w;
    const void *out,*expand=nullptr,*up=nullptr,*down=nullptr;
    float *x,*raw,*h=nullptr;
    PeerShard(Model& model,int idx):l(model,"blk."+std::to_string(idx)+".",1),mixer(l,"attn") {
        init(l,false);
        const int n=idx<18?large:half;
        w=span_probe::slice(l,heads-n,n);
        g.cq=l.f32("gdp_q_conv.weight"); g.ck=l.f32("gdp_k_conv.weight"); g.cv=l.f32("gdp_v_conv.weight");
        g.a_log=l.f32("gdp_a_log.weight"); g.dt_bias=l.f32("gdp_dt_bias.weight"); g.norm=l.f32("gdp_o_norm.weight");
        g.history=l.state(3*channels); g.matrix=l.state(n*dv*dk);
        x=l.alloc(width); raw=l.alloc(token_words);
        out=l.get("gdp_out.weight");
        if(idx<18) {
            ffn=std::make_unique<Residual>(l,"ffn");
            expand=l.get("moe_up_proj.weight");
            up=l.get("ffn_up_shexp.weight"); down=l.get("ffn_down_shexp.weight");
            h=l.alloc(mx::hidden);
        }
    }
    void step(int t,float* r,Pending& p,hipStream_t s,Edge* e) {
        pending_norm(r,p,mixer.read,mixer.gain,x,nullptr,nullptr,nullptr,s);
        if(ffn) {
            heads_step<large,small>(w,g,raw,x,gate(t),s);
            twin_probe::exchange(&e->me,1,z(t),s);
            q8(expand,z(t),routed(t),mx::latent,width,s);
        } else {
            heads_step<half,half>(w,g,raw,x,gate(t),s);
            twin_probe::exchange(&e->m,1,gate(t),s);
        }
        q8i::launch_prefetch<nv/32,4,2>(out,gate(t),wo(t),width,s);
        p={wo(t),nullptr,mixer.write,mixer.retain};
        if(!ffn) return;
        pending_norm(r,p,ffn->read,ffn->gain,x,nullptr,nullptr,nullptr,s);
        mx::activated_up(up,x,h,width,mx::hidden,s);
        q8(down,h,shared(t),mx::hidden,width,s);
        p={shared(t),routed(t),ffn->write,ffn->retain};
    }
};

struct Peer {
    int device;
    hipStream_t stream;
    Layer pool;
    float* r;
    Edge* mail;
    std::array<std::unique_ptr<PeerShard>,layers> shards;
    Peer(Model& model,int d,Edge* host):device(d),pool(model,"",1) {
        HIP_OK(hipSetDevice(device));
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        void* mapped=nullptr;
        HIP_OK(hipHostGetDevicePointer(&mapped,host,0));
        mail=static_cast<Edge*>(mapped);
        r=pool.alloc(frames*wide);
        for(int j=0;j<layers;++j) shards[j]=std::make_unique<PeerShard>(model,15+j);
        HIP_OK(hipDeviceSynchronize());
    }
    ~Peer() { (void)hipSetDevice(device); (void)hipStreamDestroy(stream); }
    void prepare(const std::vector<float>& input) {
        HIP_OK(hipSetDevice(device));
        for(auto& q:shards) { span_probe::reset(q->l); q->poison(); }
        HIP_OK(hipMemcpy(r,input.data(),input.size()*sizeof(float),hipMemcpyHostToDevice));
        HIP_OK(hipDeviceSynchronize());
    }
};

Image state(Owner& a,Peer* b) {
    Image v;
    for(int j=0;j<layers;++j) {
        auto take=[&](float* GDPRecurrence::*field,int offset,int per) {
            const int n=b?(a.blocks[j]->moe?small:half):heads;
            HIP_OK(hipSetDevice(a.device));
            append(v,(*a.blocks[j]->gdp).*field+offset,n*per);
            if(b) {
                HIP_OK(hipSetDevice(b->device));
                append(v,b->shards[j]->g.*field+offset,(heads-n)*per);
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

template<class Link> void check_link(const Link& link,int i) {
    for(auto& side:link.side) for(auto& door:side.door) if(door.failed || door.ready!=1)
        throw std::runtime_error("swarmlet handshake failed at edge "+std::to_string(i));
}
int run(const char* path,int first,int second) {
    if(first==second || !mi50_plan() || trace) throw std::runtime_error("need distinct ranks, NEMO_DECODE_PLAN=mi50 and no trace");
    Model model(path);
    HIP_OK(hipSetDevice(first));
    constexpr size_t bytes=frames*layers*sizeof(Edge);
    Edge* host=nullptr;
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),bytes,hipHostMallocPortable|hipHostMallocCoherent|hipHostMallocMapped));
    std::unique_ptr<Edge,decltype(&hipHostFree)> storage(host,&hipHostFree);
    Owner a(model,first,0,host);
    Peer b(model,second,host);
    std::vector<float> input(frames*wide);
    std::mt19937 rng(1937);
    for(float& v:input) v=std::uniform_real_distribution<float>(-1.f,1.f)(rng);
    Image ref,canonical,experts;
    auto trial=[&](bool split) {
        std::memset(host,0,bytes);
        if(split) b.prepare(input);
        HIP_OK(hipSetDevice(first));
        for(auto& shard:a.shards) shard.poison();
        a.prepare(input);
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        for(int t=0;t<frames;++t) {
            Pending p,q;
            for(int j=0;j<layers;++j) {
                int i=t*layers+j;
                if(split) {
                    HIP_OK(hipSetDevice(second));
                    b.shards[j]->step(t,b.r+t*wide,q,b.stream,b.mail+i);
                    if(j==layers-1) flush(b.r+t*wide,q,b.stream);
                    HIP_OK(hipGetLastError());
                    HIP_OK(hipSetDevice(first));
                }
                a.shards[j].step(*a.blocks[j],t,a.r+t*wide,p,a.fork,a.stream,split?a.mail+i:nullptr);
                HIP_OK(hipGetLastError());
            }
            flush(a.r+t*wide,p,a.stream);
            HIP_OK(hipGetLastError());
        }
        HIP_OK(hipStreamSynchronize(a.stream)); // includes all fork joins
        if(split) {
            HIP_OK(hipSetDevice(second));
            HIP_OK(hipStreamSynchronize(b.stream));
        }
        const double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/frames;
        if(split) for(int i=0;i<frames*layers;++i) {
            if(a.blocks[i%layers]->moe) check_link(host[i].me,i);
            else check_link(host[i].m,i);
        }
        HIP_OK(hipSetDevice(first));
        if(!split) {
            // Block::step reuses y for shared-down. Recover the reference Wo
            // separately from the retained stock gates, outside the timer.
            for(int j=0;j<layers;++j) if(a.blocks[j]->moe) for(int t=0;t<frames;++t)
                q8i::launch_prefetch<nv/32,4,2>(a.blocks[j]->gdp->wo,a.shards[j].gate(t),a.shards[j].wo(t),width,a.stream);
            HIP_OK(hipGetLastError());
            HIP_OK(hipStreamSynchronize(a.stream));
        }
        Image out,rows;
        append(out,a.r,frames*wide);
        for(auto& shard:a.shards) {
            shard.collect(out,shard.private_rows!=nullptr);
            if(shard.private_rows) append(rows,shard.private_rows,frames*mx::picks*mx::latent);
        }
        auto banks=state(a,split?&b:nullptr);
        if(ref.empty()) { ref=out; canonical=banks; experts=rows; }
        verify("owner",ref,out);
        verify("owner MX",experts,rows);
        verify("state",canonical,banks);
        if(split) {
            HIP_OK(hipSetDevice(second));
            Image other;
            append(other,b.r,frames*wide);
            for(auto& shard:b.shards) shard->collect(other,bool(shard->ffn));
            verify("peer",ref,other);
        }
        return us;
    };
    trial(false);
    trial(true);
    std::vector<double> base,times;
    for(int i=0;i<18;++i) {
        const bool split=(i%4==1 || i%4==2);
        double us=trial(split);
        (split?times:base).push_back(us);
        std::printf("%s B15..18 %.2f us/chain\n",split?"swarmlet":"base",us);
    }
    std::sort(base.begin(),base.end());
    std::sort(times.begin(),times.end());
    std::printf("swarmlet=%d,%d replica_words=%zu x2 mx_words=%zu state_words=%zu exact median_us=%.2f->%.2f saved_us=%.2f ratio=%.4f\n",
                first,second,ref.size(),experts.size(),canonical.size(),base[4],times[4],base[4]-times[4],times[4]/base[4]);
    return 0;
}
} // namespace swarmlet_probe
