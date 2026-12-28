#pragma once
// --equal: Twin's two 12-head ranks, but both evaluate all ten picks on
// disjoint G32 stripes. Destroy the single-card oracle before TP allocation.
namespace equal_probe {
using namespace nemo;
using namespace nemo::gdp_detail;
namespace mx=moe_detail;
using twin_probe::H;
using twin_probe::Image;
using twin_probe::verify;
using quartet_probe::Sample;
using span_probe::frames;
using span_probe::layers;
constexpr int local=mx::hidden/2, count=mx::bank_blocks/2, edges=frames*layers;
static_assert(local==2048 && count==512*49152 && mx::latent==768 && mx::picks==10);

// Physical index within a half bank -> ordinary GGUF block. Up retains
// complete 32-row tiles. In Down each four-row wave stores [r][j][lane]
// so the two half-waves see adjacent rows and identical activation indices.
template<bool Up> constexpr int source(int i,int rank) {
    if constexpr(Up) return (2*(i/768)+rank)*768+i%768;
    int r=i%256/128,j=i%128/64,l=i%64;
    return i/256*512+(2*r+l/32)*128+2*(l%32)+rank+64*j;
}
template<bool Up> mx::MxBank bank(Layer& l,int rank) {
    auto key=l.prefix+(Up?"ffn_up_exps.weight":"ffn_down_exps.weight");
    if(l.model.bytes(key)!=17*size_t(mx::bank_blocks)) throw std::runtime_error("MX extent");
    auto* src=static_cast<const unsigned char*>(l.model.data(key));
    constexpr int chunk=count/8, used=count+17*chunk;
    static_assert(chunk%768==0 && chunk%256==0 && used/4+4+mx::pages/2<=scratch_words);
    auto* exp=reinterpret_cast<unsigned char*>(l.workspace(used/4+4+mx::pages/2));
    auto* staged=exp+count;
    auto* tally=reinterpret_cast<unsigned*>(exp+used);
    HIP_OK(hipMemset(tally,0,4*sizeof(unsigned)));
    auto* words=static_cast<mx::Words*>(l.reserve(mx::plane_bytes<Up>/2));
    std::vector<unsigned char> packed(17*chunk);
    constexpr int stride=Up?768:1;
    for(int i=0;i<count;i+=chunk) {
        for(int k=0;k<chunk;k+=stride)
            std::memcpy(packed.data()+17*k,src+17*source<Up>(i+k,rank),17*stride);
        HIP_OK(hipMemcpy(staged,packed.data(),packed.size(),hipMemcpyHostToDevice));
        mx::split_mx<<<chunk/256,256>>>(staged,words+i,exp+i);
        mx::check_codes<<<chunk/256,256>>>(staged,words+i,exp+i,tally);
        HIP_OK(hipGetLastError());
    }
    mx::MaskStats image{Up?0u:119u};
    size_t bytes=mx::plane_bytes<Up>/2;
    auto result=mx::attach_planes<Up,count>(words,exp,tally,image,[&](size_t n){bytes+=n;return l.reserve(n);});
    unsigned sum[4];
    HIP_OK(hipMemcpy(sum,tally,sizeof(sum),hipMemcpyDeviceToHost));
    if(sum[0] || sum[2] || sum[1]!=count || sum[3]!=count) throw std::runtime_error("half MX roundtrip: "+key);
    std::printf("equal rank=%d %s blocks=%d escapes=%u bytes=%zu\n",rank,key.c_str(),count,image.escapes,bytes);
    return result;
}
struct Load {
    int rank;
    void operator()(Layer& l,MoE& m) const {
        m.up=bank<true>(l,rank); m.down=bank<false>(l,rank);
        m.shared_up=twin_probe::stripe<2>(l,rank,true);
        m.shared_down=twin_probe::stripe<2>(l,rank,false);
    }
};

// Vector stripes as in the fabric probe. Single-use coherent slots; no
// reads of unready data, no cross-CTA waits. One signal per 2 KiB or less.
struct alignas(128) Door { unsigned ready,failed; };
template<int N> struct Link {
    static_assert(N%4==0);
    static constexpr int groups=(N+511)/512;
    struct Side { q8i::F data[N/4]; Door door[groups]; } side[2];
    void check(int edge,const char* name) const {
        for(auto& s:side) for(auto& d:s.door) if(!d.ready || d.failed)
            throw std::runtime_error(std::string(name)+" handshake failed at edge "+std::to_string(edge));
    }
};
struct Edge {
    Link<H*dv> gate;
    Link<mx::picks*mx::latent> experts;
    Link<width> shared;
};
template<bool Sum,int N> __global__ void swap(Link<N>* e,int rank,q8i::F* x) {
    int b=blockIdx.x,t=threadIdx.x,i=b*128+t;
    auto& me=e->side[rank]; auto& peer=e->side[1-rank];
    q8i::F own{};
    if(i<N/4) me.data[i]=own=x[(Sum?0:rank*N/4)+i];
    __threadfence_system();
    __syncthreads();
    __shared__ unsigned ok;
    if(!t) {
        __hip_atomic_store(&me.door[b].ready,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
        unsigned seen=0;
        for(int k=0;k<8192 && !seen;++k)
            seen=__hip_atomic_load(&peer.door[b].ready,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);
        if(!seen) me.door[b].failed=1;
        ok=seen;
    }
    __syncthreads();
    if(i<N/4 && ok) {
        q8i::F v=peer.data[i];
        if constexpr(Sum) x[i]=rank?v+own:own+v;
        else x[(1-rank)*N/4+i]=v;
    }
}
template<bool Sum=false,int N> void exchange(Link<N>* e,int rank,float* x,hipStream_t s) {
    swap<Sum,N><<<Link<N>::groups,128,0,s>>>(e,rank,reinterpret_cast<q8i::F*>(x));
    HIP_OK(hipGetLastError());
}
void route(MoE& m,const float* sc,Edge* e,int rank,Fork& f) {
    auto s=f.stream;
    (m.gate_bf16?mx::route_raw<true>:mx::route_raw<false>)<<<mx::experts/4,256,0,s>>>(
        m.gate,sc,m.logits,m.bias,m.ids,m.weights,m.counter);
    q8(m.compress,sc,m.z,width,mx::latent,s);
    mx::pack<24><<<mx::latent/64,64,0,s>>>(m.z,m.packed);
    mx::project_planes<true,true><<<dim3(local/32,mx::picks),128,0,s>>>(
        static_cast<const mx::Words*>(m.up.data),m.up.raw,m.ids,m.packed,m.h,m.up.bias);
    mx::pack<64><<<mx::picks*local/64,64,0,s>>>(m.h,m.packed);
    mx::project_planes<false,true><<<dim3(mx::latent/16,mx::picks),256,0,s>>>(
        static_cast<const mx::Words*>(m.down.data),m.down.raw,m.ids,m.packed,m.rows,m.down.bias);
    exchange<true>(&e->experts,rank,m.rows,s);
    mx::mix_norm<<<1,256,0,s>>>(m.rows,m.weights,m.norm,m.z);
    publish_kernel(q8i::prefetch<24,16,0>,width/32,1024,s,f.done,
                   static_cast<const q8i::I*>(m.expand),reinterpret_cast<const q8i::F*>(m.z),m.routed,width);
    HIP_OK(hipGetLastError());
}
struct Shard: twin_probe::Shard {
    void load(Block& b,int rank) {
        if(!b.gdp) throw std::runtime_error("expected GDP");
        if(rank<0) return; // reference only
        w=span_probe::slice(b.l,rank*H,H);
        if(!b.moe) return;
        up=static_cast<const q8i::I*>(b.moe->shared_up);
        down=static_cast<const q8i::I*>(b.moe->shared_down);
    }
};
using Rank=twin_probe::SpanRank<Edge,Shard>;
Sample* audit_buffer(Rank& q) {
    auto* a=static_cast<Sample*>(q.pool.reserve(edges*sizeof(Sample)));
    HIP_OK(hipMemset(a,0,edges*sizeof(Sample)));
    HIP_OK(hipDeviceSynchronize());
    return a;
}
int run(const char* path,int first,int second) {
    if(first==second || !mi50_plan() || trace) throw std::runtime_error("need distinct ranks, NEMO_DECODE_PLAN=mi50 and no trace");
    for(int d:{first,second}) {
        HIP_OK(hipSetDevice(d));
        hipDeviceProp_t prop{};
        HIP_OK(hipGetDeviceProperties(&prop,d));
        if(std::strncmp(prop.gcnArchName,"gfx906",6)) throw std::runtime_error("need gfx906");
    }
    HIP_OK(hipSetDevice(first));
    Model model(path);
    constexpr size_t bytes=edges*sizeof(Edge);
    Edge* host=nullptr;
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),bytes,hipHostMallocPortable|hipHostMallocCoherent|hipHostMallocMapped));
    std::unique_ptr<Edge,decltype(&hipHostFree)> storage(host,&hipHostFree);
    std::vector<float> input(frames*wide);
    std::mt19937 rng(1937);
    for(float& v:input) v=std::uniform_real_distribution<float>(-1.f,1.f)(rng);
    Image ref,canonical;
    std::vector<Sample> oracle(edges),actual(edges);
    using Clock=std::chrono::steady_clock;
    std::vector<double> base,times;
    {
        Rank q(model,first,-1,host);
        auto* audit=audit_buffer(q);
        q.prepare(input);
        quartet_probe::issue(q,false,audit,0);
        HIP_OK(hipMemcpy(oracle.data(),audit,edges*sizeof(Sample),hipMemcpyDeviceToHost));
        ref=twin_probe::replica(q);
        canonical=twin_probe::state(q,static_cast<Rank*>(nullptr));
        for(int i=0;i<9;++i) {
            q.prepare(input);
            auto start=Clock::now();
            quartet_probe::issue(q,false,nullptr,0);
            base.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count()/frames);
            verify("base",ref,twin_probe::replica(q));
            verify("state",canonical,twin_probe::state(q,static_cast<Rank*>(nullptr)));
            std::printf("base B15..18 %.2f us/chain\n",base.back());
        }
    }
    Rank a(model,first,0,host,Load{0});
    auto* left=audit_buffer(a);
    HIP_OK(hipSetDevice(second));
    Rank b(model,second,1,host,Load{1});
    auto* right=audit_buffer(b);
    for(int i=-2;i<9;++i) {
        bool capture=i==-2;
        std::memset(host,0,bytes);
        b.prepare(input); a.prepare(input);
        // Exclude thread creation, not dispatch or either stream drain.
        std::promise<void> ready,go;
        auto peer=std::async(std::launch::async,[&]{
            auto signal=go.get_future();
            ready.set_value();
            signal.wait();
            quartet_probe::issue(b,true,capture?right:nullptr,1);
        });
        ready.get_future().wait();
        auto start=Clock::now();
        go.set_value();
        quartet_probe::issue(a,true,capture?left:nullptr,0);
        peer.get();
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/frames;
        for(int j=0;j<edges;++j) {
            host[j].gate.check(j,"GDP");
            if(!a.blocks[j%layers]->moe) continue;
            host[j].experts.check(j,"MX");
            host[j].shared.check(j,"shared");
        }
        for(int d=0;d<2;++d) {
            verify(d?"rank1":"rank0",ref,twin_probe::replica(d?b:a));
            if(!capture) continue;
            HIP_OK(hipMemcpy(actual.data(),d?right:left,edges*sizeof(Sample),hipMemcpyDeviceToHost));
            for(int j=0;j<edges;++j) {
                auto* x=reinterpret_cast<const unsigned char*>(&actual[j]);
                auto* y=reinterpret_cast<const unsigned char*>(&oracle[j]);
                auto diff=std::mismatch(x,x+sizeof(Sample),y).first-x;
                if(diff!=sizeof(Sample)) throw std::runtime_error("audit mismatch edge="+std::to_string(j)+
                    " rank="+std::to_string(d)+" byte="+std::to_string(diff));
            }
        }
        verify("state",canonical,twin_probe::state(a,&b));
        if(i>=0) {
            times.push_back(us);
            std::printf("equal B15..18 %.2f us/chain\n",us);
        }
    }
    std::sort(base.begin(),base.end()); std::sort(times.begin(),times.end());
    std::printf("equal=%d,%d audited_edges=%d replica_words=%zu x2 state_words=%zu exact median_us=%.2f->%.2f saved_us=%.2f ratio=%.4f\n",
                first,second,edges,ref.size(),canonical.size(),base[4],times[4],base[4]-times[4],times[4]/base[4]);
    return 0;
}
} // namespace equal_probe
