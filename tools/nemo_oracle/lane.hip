// D13 decode schedule: every fused launch against the launches it replaces.
//   nemo-lane                                    synthetic weights, one GPU
//   nemo-lane H5.gguf [PROMPT [IDS [FILE]]]      then one real session, all arms
// Needs NEMO_DECODE_PLAN=mi50; with a model also NEMO_MTP=1 and four GPUs.
// NEMO_CHAIN_TIMES=1 adds the slot times. FILE holds decimal prompt IDs. Any
// bit difference is fatal; times are reported, never judged here.
#include "../../src/nemo/runtime/protocol.hpp"

namespace {
using namespace nemo;
using namespace nemo::moe_detail;
using Clock=std::chrono::steady_clock;
double since(Clock::time_point t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct Times {
    std::vector<double> v;
    double sum() const {return std::accumulate(v.begin(),v.end(),0.);}
    double mean() const {return v.empty() ? 0 : sum()/v.size();}
    double median() const {
        if(v.empty()) return 0;
        auto x=v;
        std::nth_element(x.begin(),x.begin()+x.size()/2,x.end());
        return x[x.size()/2];
    }
};

template<class T> struct Buffer {
    T* p=nullptr;
    size_t n;
    explicit Buffer(size_t count): n(count) {
        HIP_OK(hipMalloc(&p,n*sizeof(T)));
        HIP_OK(hipMemset(p,0,n*sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& v): Buffer(v.size()) {put(v);}
    Buffer(const Buffer&)=delete;
    ~Buffer() {(void)hipFree(p);}
    void put(const std::vector<T>& v) {HIP_OK(hipMemcpy(p,v.data(),n*sizeof(T),hipMemcpyHostToDevice));}
};
template<class T> void same(const char* what,const Buffer<T>& a,const Buffer<T>& b) {
    std::vector<T> x(a.n),y(a.n);
    HIP_OK(hipMemcpy(x.data(),a.p,a.n*sizeof(T),hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(y.data(),b.p,a.n*sizeof(T),hipMemcpyDeviceToHost));
    for(size_t i=0;i<a.n;++i) {
        if(std::is_floating_point<T>::value && !std::isfinite(double(x[i]))) throw std::runtime_error(std::string("nonfinite control: ")+what);
        if(std::memcmp(&x[i],&y[i],sizeof(T))) {
            std::fprintf(stderr,"%s[%zu] stock=%a lane=%a\n",what,i,double(x[i]),double(y[i]));
            throw std::runtime_error("lane mismatch");
        }
    }
}

std::mt19937 rng(1306);
float sample() {return (int(rng()>>8)-8388608)/3700001.f;}
std::vector<unsigned char> dense_q8(int out,int in) {
    const size_t S=size_t(out)*(in/32);
    std::vector<unsigned char> v(34*S);
    for(size_t i=0;i<32*S;++i) v[i]=rng()>>24;
    for(size_t i=0;i<S;++i) {
        const unsigned short scale=0x1800+(rng()>>22); // positive, normal binary16
        std::memcpy(v.data()+32*S+2*i,&scale,2);
    }
    return v;
}
// Split MX layout directly: all codes, mixed scales including the zero one.
__global__ void fill_bank(Words* bank,unsigned seed) {
    const int i=blockIdx.x*256+threadIdx.x;
    unsigned x=seed+unsigned(i)*0x9e3779b9u;
    reinterpret_cast<unsigned char*>(bank+bank_blocks)[i]=i%97 ? 117+(x>>29) : 0;
    Words w;
    for(int j=0;j<4;++j) {
        x^=x<<13; x^=x>>17; x^=x<<5;
        w[j]=x;
    }
    bank[i]=w;
}
struct Bank : Buffer<unsigned char> {
    explicit Bank(unsigned seed): Buffer<unsigned char>(size_t(bank_blocks)*17) {
        fill_bank<<<bank_blocks/256,256>>>(words(),seed);
        HIP_OK(hipGetLastError());
        HIP_OK(hipDeviceSynchronize());
    }
    Words* words() const {return reinterpret_cast<Words*>(p);}
};

struct Weights {
    using Q8=Buffer<unsigned char>;
    static constexpr int dim=dsa_detail::dim, heads=dsa_detail::heads, idim=dsa_detail::idim;
    Bank up{906}, down{3072};
    Q8 compress{dense_q8(latent,embed)}, expand{dense_q8(embed,latent)};
    Q8 wk{dense_q8(dim,embed)}, wv{dense_q8(dim,embed)}, wik{dense_q8(idim,embed)}, wq{dense_q8(heads*dim,embed)};
    Buffer<unsigned short> gate{size_t(experts)*embed};
    Buffer<float> x{size_t(embed)}, shortcut{size_t(embed)}, bias{size_t(experts)}, norm{size_t(latent)};
    Buffer<unsigned> counter{1};
};
struct Row {
    Buffer<float> logits{size_t(experts)}, weights{size_t(picks)}, z{size_t(latent)}, h{size_t(picks)*hidden},
                  rows{size_t(picks)*latent}, mixed{size_t(latent)}, routed{size_t(embed)},
                  kv{size_t(2*Weights::dim)}, q{size_t(Weights::heads)*Weights::dim}, ik{size_t(Weights::idim)};
    Buffer<int> ids{size_t(picks)};
    Buffer<unsigned> packed{size_t(picks)*(hidden/32)*sizeof(Packed)/4};
    Packed* blocks() const {return reinterpret_cast<Packed*>(packed.p);}
};
void stock(const Weights& w,Row& r,bool attention,hipStream_t s) {
    if(attention) dsa_detail::project<false><<<dsa_detail::dense_rows/16,512,0,s>>>(w.wk.p,w.wv.p,w.wik.p,w.wq.p,
        nullptr,nullptr,w.x.p,nullptr,r.kv.p,r.ik.p,r.q.p,nullptr,nullptr);
    route_raw<true><<<experts/4,256,0,s>>>(reinterpret_cast<const float*>(w.gate.p),w.shortcut.p,
        r.logits.p,w.bias.p,r.ids.p,r.weights.p,w.counter.p);
    q8(w.compress.p,w.shortcut.p,r.z.p,embed,latent,s);
    project_pair(w.up.p,w.down.p,r.ids.p,r.z.p,r.blocks(),r.h.p,r.rows.p,1,s);
    mix_norm<<<1,256,0,s>>>(r.rows.p,r.weights.p,w.norm.p,r.mixed.p);
    q8(w.expand.p,r.mixed.p,r.routed.p,latent,embed,s);
    HIP_OK(hipGetLastError());
}
void fused(const Weights& w,Row& r,bool attention,hipStream_t s) {
    lane_front<<<lane_gate+lane_compress+(attention?lane_attention:0),512,0,s>>>(reinterpret_cast<const float*>(w.gate.p),
        w.bias.p,w.compress.p,w.shortcut.p,r.logits.p,r.ids.p,r.weights.p,w.counter.p,r.z.p,
        w.wk.p,w.wv.p,w.wq.p,w.x.p,r.kv.p,r.q.p);
    using namespace mx_single;
    up_pack<<<dim3(hidden/tile<true>,picks),threads<true>,0,s>>>(w.up.words(),r.ids.p,r.z.p,r.blocks());
    down_mix<<<dim3(latent/tile<false>,picks),threads<false>,0,s>>>(w.down.words(),r.ids.p,r.blocks(),
        r.rows.p,r.weights.p,w.norm.p,r.mixed.p,w.counter.p);
    q8(w.expand.p,r.mixed.p,r.routed.p,latent,embed,s);
    HIP_OK(hipGetLastError());
}

void synthetic() {
    HIP_OK(hipSetDevice(0));
    Weights w;
    Row a,b;
    constexpr int cases=16;
    for(int test=0;test<cases;++test) {
        std::vector<unsigned short> gate(w.gate.n);
        std::vector<float> x(embed),shortcut(embed),bias(experts),norm(latent);
        for(auto& g:gate) {
            const float v=test==1 ? 0.f : sample()/64;
            uint32_t bits;
            std::memcpy(&bits,&v,4);
            g=bits>>16;
        }
        for(auto& v:x) v=sample();
        for(auto& v:shortcut) v=test ? sample() : 0.f; // all scores tie, every block is zero
        for(auto& v:bias) v=test<2 ? 0.f : sample()/16;
        for(auto& v:norm) v=sample();
        if(test==2) std::fill_n(shortcut.begin()+64,96,0.f);
        w.gate.put(gate); w.x.put(x); w.shortcut.put(shortcut); w.bias.put(bias); w.norm.put(norm);
        const bool attention=test&1;
        stock(w,a,attention,nullptr);
        fused(w,b,attention,nullptr);
        same("logits",a.logits,b.logits); same("ids",a.ids,b.ids); same("weights",a.weights,b.weights);
        same("latent",a.z,b.z); same("packed",a.packed,b.packed); same("rows",a.rows,b.rows);
        same("mixed",a.mixed,b.mixed); same("routed",a.routed,b.routed);
        if(attention) {same("kv",a.kv,b.kv); same("q",a.q,b.q);}
        unsigned left;
        HIP_OK(hipMemcpy(&left,w.counter.p,4,hipMemcpyDeviceToHost));
        if(left) throw std::runtime_error("counter not reset");
    }
    std::printf("synthetic: %d cases, every intermediate bitwise equal\n",cases);
    hipStream_t s;
    HIP_OK(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
    Times t[2][2];
    for(int i=0;i<440;++i) for(int j=0;j<4;++j) {
        const int k=i&1 ? 3-j : j, lane=k&1, attention=k>>1;
        const auto t0=Clock::now();
        (lane ? fused : stock)(w,lane?b:a,attention,s);
        HIP_OK(hipStreamSynchronize(s));
        if(i>=40) t[attention][lane].v.push_back(1000*since(t0));
    }
    HIP_OK(hipStreamDestroy(s));
    for(int k=0;k<2;++k)
        std::printf("chain alone%s: stock %.1f lane %.1f us (median)\n",k?" + K,V,Q":"",t[k][0].median(),t[k][1].median());
}

struct Arm {const char* name; unsigned mode;};
void reset(Session& s,int base,unsigned mode) {
    d13::mode()=mode;
    s.rewind(base);
    if(int(s.tokens.size())!=base) throw std::runtime_error("lost the prompt checkpoint");
    s.draft->reset_policy();
    s.committed().lexical_window();
}

// Negative control from speed2, not used by the engine. A repeated lane
// pattern keeps the first two products visible after the wave reduction.
using namespace nemo::mtp_detail;
// Attention input and expert shortcut: one row under two gains.
__global__ void split_norm(const float* r, const float* attn_gain, const float* sc_gain,
                           float* x, float* shortcut) {
    __shared__ float sums[4];
    const bool sc = blockIdx.x;
    rms(r, sc ? sc_gain : attn_gain, sc ? shortcut : x, sums);
}
void contraction() {
    constexpr int n=256;
    std::mt19937 local(1309);
    std::vector<float> r(width), gain(width,1.f), x(width), y(width);
    Buffer<float> in(width), g(gain), a(width), b(width), sc(width);
    int changed=0;
    for(int k=0;k<n;++k) {
        for(int j=0;j<2;++j) std::fill_n(r.data()+j*256,256,(1+(local()>>8))*0x1p-24f);
        in.put(r);
        row_norm<<<1,256>>>(in.p,g.p,a.p,nullptr);
        split_norm<<<2,256>>>(in.p,g.p,g.p,b.p,sc.p);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(x.data(),a.p,width*sizeof(float),hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(y.data(),b.p,width*sizeof(float),hipMemcpyDeviceToHost));
        changed+=std::memcmp(x.data(),y.data(),width*sizeof(float))!=0;
    }
    std::printf("retired split_norm differences=%d/%d\n",changed,n);
}

struct Run {Tokens ids,proposals; std::string target,draft; Times hit,miss; double p3[7]={},rs[6]={}; long p3n=0,rsn=0;};
Run decode(Session& s,int base,int count,unsigned mode) {
    reset(s,base,mode);
    std::fill(std::begin(s.p3),std::end(s.p3),0.); s.p3n=0;
    std::fill(std::begin(s.rs),std::end(s.rs),0.); s.rsn=0;
    Run r;
    r.proposals.reserve(3*count);
    for(int i=0;i<count;++i) {
        const int id=s.sample(0,1,0,7,0);
        const bool steady=s.tentative==id && s.tentative2>=0;
        const auto t0=Clock::now();
        s.decode(id,false);
        (steady ? r.hit : r.miss).v.push_back(since(t0));
        r.ids.push_back(id);
        r.proposals.insert(r.proposals.end(),{s.tentative,s.tentative2,s.sibling});
    }
    r.target=s.state_digest();
    r.draft=s.state_digest(true);
    std::copy_n(s.p3,7,r.p3); std::copy_n(s.rs,6,r.rs);
    r.p3n=s.p3n; r.rsn=s.rsn;
    return r;
}

// Serial stages and one MTP step at fixed IDs. "none" drops the expert route:
// what an arm still costs above it is the exposed part of the side chain.
void exposed(Session& s,const Tokens& ids,int base,int rounds) {
    using namespace d13;
    const Arm arms[]={{"stock",0},{"route",route},{"mx",mx},{"route+mx",route|mx},{"route+mx+dsa",route|mx|dsa},{"all",all},{"none",skip}};
    constexpr int count=sizeof(arms)/sizeof(*arms), parts=5;
    const int rows=std::min(48,int(ids.size()));
    Times t[count][parts];
    std::vector<float> want;
    for(int round=0;round<rounds;++round) for(int j=0;j<count;++j) {
        const int a=round&1 ? count-1-j : j;
        reset(s,base,arms[a].mode);
        std::vector<float> got(size_t(rows)*2*width);
        for(int k=0;k<rows;++k) {
            const int id=ids[k], pos=base+k;
            for(int d=0;d<4;++d) {
                s.stages[d]->select();
                const auto t0=Clock::now();
                s.stages[d]->step(&id,pos,1,d?s.slot_edge(d-1,pos):nullptr,d==3?s.previous+width:s.slot_edge(d,pos),true);
                t[a][d].v.push_back(1000*since(t0));
            }
            const auto t0=Clock::now();
            s.draft->step(s.previous,id,pos-1);
            HIP_OK(hipGetLastError());
            HIP_OK(hipStreamSynchronize(s.draft->lead()));
            t[a][4].v.push_back(1000*since(t0));
            std::copy_n(s.previous+width,width,got.data()+size_t(2*k)*width);
            HIP_OK(hipMemcpy(got.data()+size_t(2*k+1)*width,s.draft->mtp.x,width*sizeof(float),hipMemcpyDeviceToHost));
            std::copy_n(s.previous+width,width,s.previous);
            s.tokens.push_back(id); // makes the next reset restore the state
        }
        if(arms[a].mode==skip) continue;
        if(want.empty()) want=got;
        else if(std::memcmp(want.data(),got.data(),got.size()*sizeof(float)))
            throw std::runtime_error(std::string("target or MTP hidden differs: ")+arms[a].name);
    }
    std::printf("exposed at %d, median us      S0      S1      S2      S3     MTP\n",base);
    for(int a=0;a<count;++a) {
        std::printf("%-24s",arms[a].name);
        for(int d=0;d<parts;++d) std::printf("%8.1f",t[a][d].median());
        std::puts("");
    }
}

int probe(int argc,char** argv) {
    if(argc>5) throw std::runtime_error("usage: nemo-lane [H5.gguf [PROMPT [IDS [FILE]]]]");
    if(!mi50_plan()) throw std::runtime_error("set NEMO_DECODE_PLAN=mi50");
    synthetic();
    contraction();
    if(argc==1) return 0;
    if(!use_mtp) throw std::runtime_error("set NEMO_MTP=1");
    const int base=argc>2 ? std::stoi(argv[2]) : 8192, count=argc>3 ? std::stoi(argv[3]) : 512;
    if(base<336 || count<64 || base+count+16>500000) throw std::runtime_error("invalid PROMPT or IDS");
    Tokens prompt;
    if(argc==5) {
        std::ifstream in(argv[4]);
        for(int id;int(prompt.size())<base && in>>id;) {
            if(id<0 || id>=vocab) throw std::runtime_error("invalid prompt ID");
            prompt.push_back(id);
        }
        if(int(prompt.size())<base) throw std::runtime_error("FILE is shorter than PROMPT");
    } else for(int i=0;i<base;++i) prompt.push_back(1000+(i*7919ll)%100000);

    d13::mode()=d13::all; // allocate everything once, then switch arms
    Model model(argv[1]);
    Session s(model,base+count+16);
    if(!s.pipe3) throw std::runtime_error("requires the pipelined session");
    s.warmup();
    s.begin_prompt(prompt);
    while(!s.advance(prompt)) {}

    using namespace d13;
    const Run want=decode(s,base,count,0); // untimed; also warms every stream
    exposed(s,want.ids,base,4);
    const Arm arms[]={{"stock",0},{"mtp",mtp},{"route+mx+dsa",route|mx|dsa},{"all",all}};
    constexpr int kinds=sizeof(arms)/sizeof(*arms);
    Run total[kinds];
    for(int round=0;round<4;++round) for(int j=0;j<kinds;++j) {
        const int a=round&1 ? kinds-1-j : j;
        const size_t before=s.draft->mtp.forked_runs;
        Run r=decode(s,base,count,arms[a].mode);
        if(r.ids!=want.ids || r.target!=want.target || r.draft!=want.draft || r.proposals!=want.proposals) {
            std::fprintf(stderr,"mismatch %s round=%d ids=%d D=%d J=%d proposals=%d first=%td\n",
                         arms[a].name,round,r.ids!=want.ids,r.target!=want.target,r.draft!=want.draft,
                         r.proposals!=want.proposals,
                         (std::mismatch(r.proposals.begin(),r.proposals.end(),want.proposals.begin()).first-r.proposals.begin())/3);
            throw std::runtime_error("lane trajectory drift");
        }
        if((s.draft->mtp.forked_runs>before)!=bool(arms[a].mode&mtp)) throw std::runtime_error("arm did not run");
        auto& sum=total[a];
        sum.hit.v.insert(sum.hit.v.end(),r.hit.v.begin(),r.hit.v.end());
        sum.miss.v.insert(sum.miss.v.end(),r.miss.v.begin(),r.miss.v.end());
        for(int i=0;i<7;++i) sum.p3[i]+=r.p3[i];
        for(int i=0;i<6;++i) sum.rs[i]+=r.rs[i];
        sum.p3n+=r.p3n; sum.rsn+=r.rsn;
    }
    std::printf("decode %d+%d, 4 rounds, equal IDs, D, J and proposals\n",base,count);
    for(int a=0;a<kinds;++a) {
        const auto& r=total[a];
        std::printf("%-14s %.3f ms/ID | hit %.3f (median %.3f, n=%zu) | miss %.3f (median %.3f, n=%zu)\n",arms[a].name,
            (r.hit.sum()+r.miss.sum())/(4*count),r.hit.mean(),r.hit.median(),r.hit.v.size(),r.miss.mean(),r.miss.median(),r.miss.v.size());
        if(!s.time_chain) continue;
        const double p=std::max(1l,r.p3n), q=std::max(1l,r.rsn);
        std::printf("  steady A %.3f/%.3f B %.3f/%.3f C draft %.3f S0 %.3f total %.3f\n",
            r.p3[0]/p,r.p3[1]/p,r.p3[2]/p,r.p3[3]/p,r.p3[4]/p,r.p3[5]/p,r.p3[6]/p);
        std::printf("  restart S0 %.3f S1 %.3f S2 %.3f S3 %.3f head %.3f total %.3f\n",
            r.rs[0]/q,r.rs[1]/q,r.rs[2]/q,r.rs[3]/q,r.rs[4]/q,r.rs[5]/q);
    }
    return 0;
}
} // namespace

int main(int argc,char** argv) try {
    return probe(argc,argv);
} catch(const std::exception& e) {
    std::fprintf(stderr,"nemo-lane: %s\n",e.what());
    return 1;
}
