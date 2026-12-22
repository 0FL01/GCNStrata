#include "../../src/nemo/graph.hpp"
#include <cstdio>
#include <functional>

using nemo::dsa_detail::top;
constexpr int longest=500000;

// The counting half of score_count, for keys that come from the host.
template<int shards> __global__ void recount(const unsigned* keys,int n,unsigned* bins,unsigned* limit) {
    const int i=blockIdx.x*256+threadIdx.x;
    if (!i) limit[2]=0;
    if (i<n) atomicAdd(bins+nemo::dsa_detail::slot<shards>(keys[i],i),1u);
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
const char* const kinds[]={"any bits","normal","signed","all equal","mostly zero","two values","ascending","descending","one bin","extremes","high tail","low tail","subnormals","zero","same five","saturated center"};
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
        case 9: v[i]=rng()%3 ? 0u : ~0u; break;
        case 10: v[i]=0xf0000000u|(rng()&0xfffffffu); break;
        case 11: v[i]=rng()&0xfffffffu; break;
        case 12: v[i]=0x80000000u|(rng()&0x7fffffu); break;
        case 13: v[i]=0; break;
        case 14: v[i]=i<1024 ? 0x38400000u : 0x38000000u; break;
        // Both neighbouring bins non-empty. A saturated winning bin overflows
        // at long lengths, and the higher ordinal shares its top five bits.
        default: v[i]=i<1024 ? 0x38400000u : i>=n-512 ? 0x00001000u : 0x38000000u;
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
        for (unsigned x:get(fast.bins,4*dsa_detail::coarse_bins)) if (x) return false;
        return true;
    }
    template<int shards> int synthetic_keys() {
        std::mt19937 rng(906);
        int bad=0, runs=0;
        for (int n:{2049,2050,2304,4096,4097,8192,8193,9215,16384,16385,32768,32769,65537,90112,131072,131073,262144,262145,393216,393217,longest})
            for (int kind=0;kind<int(std::size(kinds));++kind) {
                const auto key=synthetic(kind,n,rng);
                const auto want=oracle(key);
                put(keys,key);
                using namespace dsa_detail;
                const std::vector<int> none(top,-1);
                put(ids,none);
                recount<shards><<<(n+255)/256,256,0,s>>>(keys,n,fast.bins,fast.limit);
                fast.rank<shards>(keys,ids,n,s);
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
                else if (n<=393216) select_long<6>(keys,n,hist,state,ids,s);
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
        for (int n:{2049,4097,8193,9215,16384,16385,40960,90112,131072,138000,262145,350000,longest}) {
            std::vector<float> query(ih*idim), weight(ih);
            for (float& x:query) x=normal(rng);
            for (float& x:weight) x=.3f+.3f*normal(rng);
            put(q,query);
            put(w,weight);
            constexpr int launches=32;
            double time[3]{};
            std::vector<unsigned> key[3];
            std::vector<int> list[3];
            for (int r=0;r<6;++r) {
                for (int j=0;j<3;++j) {
                    const int i=(r/2+(r%2?2-j:j))%3;
                    auto run = [&] {
                        if (i==1) fast.run<1>(index,q,w,keys,ids,n,s);
                        else if (i==2) fast.run<4>(index,q,w,keys,ids,n,s);
                        else TargetDSA::select_rows(index,q,w,keys,hist,state,ids,n,1,s);
                    };
                    HIP_OK(hipMemsetAsync(keys,0x71+i,n*sizeof(*keys),s));
                    HIP_OK(hipMemsetAsync(ids,0xff,top*sizeof(*ids),s));
                    run(); finish();
                    key[i]=get(keys,n); list[i]=get(ids,top);
                    if (!cleared() || list[i]!=oracle(key[i])) throw std::runtime_error("untimed radix mismatch");
                    const auto t0=Clock::now();
                    for (int k=0;k<launches;++k) run();
                    finish();
                    time[i]=us(t0)/launches;
                    if (!cleared() || key[i]!=get(keys,n) || list[i]!=get(ids,top))
                        throw std::runtime_error("repeated selection drift");
                }
                const bool same=key[0]==key[1] && key[0]==key[2] && list[0]==list[1] &&
                    list[0]==list[2] && list[0]==oracle(key[0]);
                std::printf("n=%d pass=%d bits=%s edge=%u stock=%.3f one=%.3f four=%.3f\n",n,r,
                            same?"same":"FAIL",get(fast.limit,3)[2],time[0],time[1],time[2]);
                bad+=!same;
            }
        }
        return bad;
    }
};
} // namespace

int main() try {
    Ranking r;
    if (r.synthetic_keys<1>() || r.synthetic_keys<4>() || r.random_rows()) return 1;
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"nemo-bins: %s\n",e.what());
    return 2;
}
