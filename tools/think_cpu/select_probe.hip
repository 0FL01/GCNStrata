// NEMO_DSA_SELECT: ranking against an oracle, then cost, then one real stage.
// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -Isrc -pthread tools/think_cpu/select_probe.hip -o select-probe
// ./select-probe                            no model: oracle and isolated cost, one free card
// ./select-probe MODEL.gguf [0|1|2]         the same, then the stage (that card must be free)
//
// Part 1 ranks synthetic keys, ties included, and compares the list with a CPU
// oracle and with stock. Part 2 scores random rows with both paths: keys and list
// must be equal; the times are score + selection alone on the card.
// Part 3 runs the engine's Stage::step on the same weights, inputs, state and
// cache prefix, as front_probe does. "edge" is the largest number of keys the real
// scores leave in the undecided bin; up to 1024 cost a single load.
#include "../../src/nemo/graph.hpp"
#include <cstdio>
#include <functional>

using nemo::dsa_detail::top;
constexpr int longest=500000;

// The counting half of score_count, for keys that come from the host.
__global__ void recount(const unsigned* keys,int n,unsigned* bins,unsigned* limit) {
    const int i=blockIdx.x*256+threadIdx.x;
    if (!i) limit[2]=0;
    if (i<n) atomicAdd(bins+nemo::dsa_detail::bin_slot(keys[i]>>nemo::dsa_detail::coarse_shift),1u);
}
// Roughly normal binary16 pairs from a hash.
__global__ void random_index(float* index,int slots) {
    const int i=blockIdx.x*256+threadIdx.x;
    if (i>=slots) return;
    float v[2];
    for (int j=0;j<2;++j) {
        unsigned h=unsigned(2*i+j)*2654435761u;
        h^=h>>15; h*=2246822519u; h^=h>>13; h*=3266489917u; h^=h>>16;
        v[j]=(float((h&255)+((h>>8)&255)+((h>>16)&255)+(h>>24))-510.f)/147.8f;
    }
    nemo::dsa_detail::pack(index+i,v[0],v[1]);
}

namespace {
using namespace nemo;
using Clock=std::chrono::steady_clock;
double us(Clock::time_point a) { return std::chrono::duration<double,std::micro>(Clock::now()-a).count(); }
double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    const size_t n=v.size();
    return (v[(n-1)/2]+v[n/2])/2;
}

struct Buffers {
    std::vector<void*> owned;
    ~Buffers() { for (void* p:owned) (void)hipFree(p); }
    template<class T> T* words(size_t n) {
        void* p=nullptr;
        HIP_OK(hipMalloc(&p,n*sizeof(T)));
        owned.push_back(p);
        HIP_OK(hipMemset(p,0,n*sizeof(T)));
        return static_cast<T*>(p);
    }
};
template<class T> void put(T* to,const std::vector<T>& v) { HIP_OK(hipMemcpy(to,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice)); }
template<class T> std::vector<T> get(const T* from,size_t n) {
    std::vector<T> v(n);
    HIP_OK(hipMemcpy(v.data(),from,n*sizeof(T),hipMemcpyDeviceToHost));
    return v;
}
unsigned rank_key(float s) {
    unsigned u;
    std::memcpy(&u,&s,4);
    if ((u<<1)==0) u=0;
    return u^((u>>31)?~0u:0x80000000u);
}
// Rows above the threshold in position order, then its earliest ties.
std::vector<int> oracle(const std::vector<unsigned>& key) {
    auto sorted=key;
    std::nth_element(sorted.begin(),sorted.begin()+top-1,sorted.end(),std::greater<unsigned>());
    const unsigned cut=sorted[top-1];
    std::vector<int> v;
    for (size_t i=0;i<key.size();++i) if (key[i]>cut) v.push_back(int(i));
    for (size_t i=0;i<key.size() && v.size()<size_t(top);++i) if (key[i]==cut) v.push_back(int(i));
    return v;
}
const char* const kinds[]={"any bits","normal","signed","all equal","mostly zero","two values","ascending","descending","one bin","extremes"};
std::vector<unsigned> synthetic(int kind,int n,std::mt19937& rng) {
    std::normal_distribution<float> normal;
    std::vector<unsigned> v(n);
    for (int i=0;i<n;++i) switch (kind) {
        case 0: v[i]=rng(); break;
        case 1: v[i]=rank_key(1.f+.3f*normal(rng)); break;
        case 2: v[i]=rank_key(normal(rng)); break;
        case 3: v[i]=rank_key(.75f); break;
        case 4: v[i]=rank_key(rng()%10 && i>top/2 ? 0.f : normal(rng)*(i%7==0)); break;
        case 5: v[i]=0xc0000000u+(rng()&1); break;
        case 6: v[i]=0x90000000u+unsigned(i)*977u; break;
        case 7: v[i]=0xf0000000u-unsigned(i)*977u; break;
        case 8: v[i]=0xc0080000u|(rng()&((1u<<dsa_detail::coarse_shift)-1)); break; // overflows the edge list
        default: v[i]=rng()%3 ? 0u : ~0u;
    }
    return v;
}

struct Ranking {
    Buffers mem;
    unsigned *keys, *hist, *state;
    int* ids;
    dsa_detail::Select fast;
    hipStream_t s=nullptr;
    Ranking(): keys(mem.words<unsigned>(longest)), hist(mem.words<unsigned>(65536)), state(mem.words<unsigned>(2)), ids(mem.words<int>(top)),
               fast(mem.words<unsigned>(dsa_detail::Select::words)) { HIP_OK(hipStreamCreate(&s)); }
    ~Ranking() { (void)hipStreamDestroy(s); }
    void finish() { HIP_OK(hipGetLastError()); HIP_OK(hipStreamSynchronize(s)); }
    bool cleared() {
        for (unsigned x:get(fast.bins,dsa_detail::coarse_bins)) if (x) return false;
        return true;
    }
    int synthetic_keys() {
        std::mt19937 rng(906);
        int bad=0, runs=0;
        for (int n:{2049,2050,2304,4096,4097,8192,8193,9215,16384,16385,32768,32769,65537,90112,131072,131073,262145,longest})
            for (int kind=0;kind<int(std::size(kinds));++kind) {
                const auto key=synthetic(kind,n,rng);
                const auto want=oracle(key);
                put(keys,key);
                using namespace dsa_detail;
                const std::vector<int> none(top,-1);
                put(ids,none);
                recount<<<(n+255)/256,256,0,s>>>(keys,n,fast.bins,fast.limit);
                fast.rank(keys,ids,n,s);
                finish();
                const bool same=get(ids,top)==want, clean=cleared();
                // Stock on the same keys keeps the oracle honest.
                put(ids,none);
                HIP_OK(hipMemset(hist,0,65536*sizeof(unsigned)));
                if (n<=4096) resident<4><<<1,1024,0,s>>>(keys,n,ids);
                else if (n<=8192) resident<8><<<1,1024,0,s>>>(keys,n,ids);
                else if (n<=16384) resident<16><<<1,1024,0,s>>>(keys,n,ids);
                else if (n<=131072) select_long<2>(keys,n,hist,state,ids,s);
                else if (n<=262144) select_long<4>(keys,n,hist,state,ids,s);
                else select_long<8>(keys,n,hist,state,ids,s);
                finish();
                const bool stock=get(ids,top)==want;
                if (!same || !clean || !stock) std::printf("FAIL %d rows, %s:%s%s%s\n",n,kinds[kind],same?"":" list",clean?"":" counters",stock?"":" stock");
                bad+=!same || !clean || !stock;
                ++runs;
            }
        std::printf("synthetic keys: %d of %d cases match the oracle\n",runs-bad,runs);
        return bad;
    }
    int random_rows() {
        using namespace dsa_detail;
        std::mt19937 rng(907);
        std::normal_distribution<float> normal;
        float *index=mem.words<float>(size_t(longest)*index_stride), *q=mem.words<float>(ih*idim), *w=mem.words<float>(ih);
        const int slots=longest*index_stride;
        random_index<<<(slots+255)/256,256,0,s>>>(index,slots);
        finish();
        int bad=0;
        std::printf("score + selection alone, median of 9, us\n%8s %5s %6s %8s %8s %8s\n","rows","bits","edge","stock","select","delta");
        for (int n:{2049,8193,9215,16384,16385,90112,138000,262145,longest}) {
            std::vector<float> query(ih*idim), weight(ih);
            for (float& x:query) x=normal(rng);
            for (float& x:weight) x=.3f+.3f*normal(rng);
            put(q,query);
            put(w,weight);
            constexpr int launches=32;
            std::vector<double> time[2];
            std::vector<unsigned> key[2];
            std::vector<int> list[2];
            for (int r=0;r<9;++r) for (int j=0;j<2;++j) {
                const int i=r%2 ? 1-j : j;
                const auto t0=Clock::now();
                for (int k=0;k<launches;++k) {
                    if (i) fast.run(index,q,w,keys,ids,n,s);
                    else TargetDSA::select_rows(index,q,w,keys,hist,state,ids,n,1,s);
                }
                finish();
                time[i].push_back(us(t0)/launches);
                if (r<2) { key[i]=get(keys,n); list[i]=get(ids,top); }
            }
            const bool same=key[0]==key[1] && list[0]==list[1] && list[0]==oracle(key[0]) && cleared();
            const double a=median(time[0]), b=median(time[1]);
            std::printf("%8d %5s %6u %8.1f %8.1f %+8.1f\n",n,same?"same":"FAIL",get(fast.limit,3)[2],a,b,b-a);
            bad+=!same;
        }
        return bad;
    }
};

constexpr int depths[]={8192,90112};
constexpr int steps=72, skip=8, rounds=8, pool=1024, repeat=64;
static_assert(steps<=tile_rows);
struct Arm { const char* name; bool front, select; int rows, out; };
constexpr Arm arms[]={{"stock",false,false,0,0},{"select",false,true,0,0},{"best",true,false,64,2},{"best+select",true,true,64,2}};
constexpr int count=sizeof(arms)/sizeof(arms[0]);

struct Probe {
    Stage& st;
    float *input=nullptr, *output=nullptr;
    std::vector<int> ids;
    std::vector<float> saved;
    explicit Probe(Stage& s): st(s), ids(tile_rows) {
        HIP_OK(hipHostMalloc(&input,size_t(pool)*wide*sizeof(float),hipHostMallocPortable));
        HIP_OK(hipHostMalloc(&output,size_t(tile_rows)*wide*sizeof(float),hipHostMallocPortable));
        std::mt19937 rng(906);
        std::normal_distribution<float> normal;
        for (size_t i=0;i<size_t(pool)*wide;++i) input[i]=normal(rng);
    }
    ~Probe() { (void)hipHostFree(input); (void)hipHostFree(output); }
    void arm(const Arm& a) {
        for (auto& b:st.blocks) {
            if (b->gdp) { b->gdp->step_rows=a.rows; b->gdp->out_prefetch=a.out; }
            if (b->front) b->front->on=a.front;
            if (b->dsa) b->dsa->fast->on=a.select;
        }
    }
    void fill(int from,int to) {
        for (int pos=from;pos<to;pos+=tile_rows) {
            for (int i=0;i<tile_rows;++i) ids[i]=1000+(pos+i)*7919%100000;
            const int row=pos/tile_rows*97%(pool-tile_rows);
            (void)st.step(ids.data(),pos,tile_rows,input+size_t(row)*wide,output,true);
        }
    }
    static void append(std::vector<float>& v,const float* p,size_t n) {
        const size_t at=v.size();
        v.resize(at+n);
        HIP_OK(hipMemcpy(v.data()+at,p,n*sizeof(float),hipMemcpyDeviceToHost));
    }
    void save() {
        saved.clear();
        st.select();
        for (auto& b:st.blocks) for (auto& x:b->l.states) append(saved,x.ptr,x.count);
    }
    void restore() {
        st.select();
        size_t at=0;
        for (auto& b:st.blocks) for (auto& x:b->l.states) {
            HIP_OK(hipMemcpy(x.ptr,saved.data()+at,x.count*sizeof(float),hipMemcpyHostToDevice));
            at+=x.count;
        }
    }
    // Mean time of one stage pass after the first tokens.
    double sequence(int base) {
        restore();
        std::fill_n(output,size_t(steps)*wide,0.f);
        Clock::time_point t0;
        for (int i=0;i<steps;++i) {
            if (i==skip) t0=Clock::now();
            const int id=1000+i;
            (void)st.step(&id,base+i,1,input+size_t(i)*wide,output+size_t(i)*wide,true);
        }
        return us(t0)/(steps-skip);
    }
    std::vector<float> result(int base) {
        st.select();
        std::vector<float> v(output,output+size_t(steps)*wide);
        for (auto& b:st.blocks) {
            for (auto& x:b->l.states) append(v,x.ptr,x.count);
            for (auto& x:b->l.caches) append(v,x.ptr+size_t(base)*x.count,size_t(steps)*x.count);
        }
        return v;
    }
    unsigned edge() {
        unsigned most=0;
        for (auto& b:st.blocks) if (b->dsa) most=std::max(most,get(b->dsa->fast->limit,3)[2]);
        return most;
    }
    // The first DSA+MoE block repeated on its own, beside its expert route.
    double block(int base) {
        st.select();
        Block* b=nullptr;
        for (auto& x:st.blocks) if (!b && x->front) b=x.get();
        HIP_OK(hipDeviceSynchronize());
        Pending p;
        const auto t0=Clock::now();
        for (int i=0;i<repeat;++i) b->step(st.r,base,st.stream,st.fork.get(),p);
        flush(st.r,p,st.stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(st.stream));
        return us(t0)/repeat;
    }
};

int real_stage(const char* path,int d) {
    for (const char* name:{"NEMO_GDP_STEP","NEMO_GDP_OUT","NEMO_GDP_CHAIN","NEMO_GDP_HEADS","NEMO_TAIL_NORM","NEMO_SHARED_CHAIN"})
        if (unsetenv(name)) throw std::runtime_error("unsetenv failed");
    if (remote_detail::enabled()) throw std::runtime_error("unset NEMO_REMOTE_ROUTE: the route must be local");
    Model model(path);
    Stage stage(model,d,depths[1]+2*tile_rows);
    int sparse=0;
    for (auto& b:stage.blocks) sparse+=bool(b->front);
    if (!sparse) throw std::runtime_error("stage has no DSA+MoE block");
    Probe p(stage);
    int bad=0, at=0;
    for (int base:depths) {
        p.arm(arms[0]);
        p.fill(at,base); // the previous depth's trial rows are overwritten here
        p.save();
        (void)p.sequence(base); // lazy runtime setup
        (void)p.sequence(base);
        const auto want=p.result(base);
        for (size_t i=0;i<size_t(steps)*wide;++i) if (!std::isfinite(want[i])) throw std::runtime_error("nonfinite reference");
        std::vector<double> whole[count], alone[count];
        int wrong[count]={};
        unsigned most=0;
        for (int r=0;r<rounds;++r) for (int j=0;j<count;++j) {
            const int i=r%2 ? count-1-j : j;
            p.arm(arms[i]);
            whole[i].push_back(p.sequence(base));
            const auto got=p.result(base);
            wrong[i]+=got.size()!=want.size() || std::memcmp(got.data(),want.data(),got.size()*sizeof(float))!=0;
            if (arms[i].select) most=std::max(most,p.edge());
            alone[i].push_back(p.block(base));
        }
        p.restore();
        at=base;
        std::printf("stage %d, %d rows, %d DSA+MoE blocks, edge %u, median of %d rounds, us\n%-12s %5s %8s %8s %8s %8s %8s\n",
                    d,base,sparse,most,rounds,"arm","bits","stage","vs stock","vs best","block","delta");
        const double s0=median(whole[0]), s1=median(whole[2]), b0=median(alone[0]);
        for (int i=0;i<count;++i) {
            const double s=median(whole[i]), b=median(alone[i]);
            std::printf("%-12s %5s %8.1f %+7.2f%% %+7.2f%% %8.1f %+8.1f\n",arms[i].name,wrong[i]?"FAIL":"same",s,100*(s/s0-1),100*(s/s1-1),b,b-b0);
            bad+=wrong[i];
        }
    }
    return bad;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc>3) throw std::runtime_error("usage: select-probe [MODEL.gguf [0|1|2]]");
    const int d=argc==3 ? std::atoi(argv[2]) : argc==2 ? 1 : 0;
    if (d<0 || d>2) throw std::runtime_error("expected stage 0, 1 or 2");
    if (setenv("NEMO_DSA_FRONT","1",1) || setenv("NEMO_DSA_SELECT","1",1)) throw std::runtime_error("setenv failed");
    HIP_OK(hipSetDevice(d));
    int bad=0;
    {
        Ranking ranking;
        bad+=ranking.synthetic_keys();
        bad+=ranking.random_rows();
    }
    if (!bad && argc>1) bad+=real_stage(argv[1],d);
    std::puts(bad ? "MISMATCH" : "every list, score and stage result is bit-identical");
    return bad!=0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"select-probe: %s\n",e.what());
    return 2;
}
