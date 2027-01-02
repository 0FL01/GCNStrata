// hipcc -O3 -std=c++17 --offload-arch=gfx906 src/agnes/sample.hip tools/agnes/sample_test.hip -o sample_test
#include "../../src/agnes/sample.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace agnes;
struct Case { float temp; int k; float p; };

// Independent host reference: stable full rank, long-double normalized
// probabilities, linear nucleus scan and subtraction instead of CDF search.
int oracle(const float* x, const std::vector<int>& order, Case c, long double u) {
    if (!c.temp) return order.front();
    int n=c.k ? std::min(c.k,TokensUsed) : TokensUsed;
    std::vector<long double> prob(n);
    for (int i=0;i<n;i++) {
        long double v=x[order[i]], peak=x[order.front()];
        prob[i]=v==peak ? 1 : std::exp((v-peak)/c.temp);
    }
    long double sum=std::accumulate(prob.begin(),prob.end(),0.L), mass=0;
    int keep=0;
    do { mass+=prob[keep++]/sum; } while (keep<n && mass<c.p);
    long double left=u*mass;
    for (int i=0;i<keep;i++)
        if ((left-=prob[i]/sum)<0) return order[i];
    return order[keep-1];
}

long double next(uint64_t& state) {
    state+=11400714819323198485ULL;
    uint64_t z=state;
    z^=z>>30; z*=13787848793156543929ULL;
    z^=z>>27; z*=10723151780598845931ULL;
    z^=z>>31;
    return std::ldexp((long double)(z>>11),-53);
}
// Independent clocks: choose the *minimum* arrival time, no log-space
// Gumbels. The nucleus is formed before drawing any clocks.
int race(const float* x,const std::vector<int>& order,Case c,uint64_t seed,uint64_t draw) {
    if(!c.temp) return order[0];
    const int n=c.k?std::min(c.k,TokensUsed):TokensUsed;
    std::vector<long double> rates(n);
    for(int i=0;i<n;++i) {
        long double v=x[order[i]],peak=x[order[0]];
        rates[i]=v==peak?1:std::exp((v-peak)/c.temp);
    }
    long double need=c.p*std::accumulate(rates.begin(),rates.end(),0.L);
    int result=order[0];
    long double first=INFINITY;
    for(int i=0;i<n && need>0;++i) {
        uint64_t state=seed+(draw*262144+order[i])*11400714819323198485ULL;
        long double arrival=-std::log(next(state))/rates[i];
        if(arrival<first) { first=arrival; result=order[i]; }
        need-=rates[i];
    }
    return result;
}
} // namespace

int main() {
    using namespace agnes;
    std::vector<float> x(8*V);
    std::mt19937 gen(781);
    for (float& v:x) v=(int(gen()%65536)-32768)/4096.f;
    std::fill_n(x.data()+V,V,-2.f); // tied k and nucleus cuts
    for (int i=0;i<48;i++) x[2*V+i*64]=12.f; // same lane, successive tiles
    for (int i=0;i<32;i++) x[4*V-1-i]=50.f-i/32.f; // last tile
    x[4*V+32768]=x[4*V+32767]=1e20f; // cross-group tie
    std::fill_n(x.data()+5*V,V,-INFINITY);
    for (int i=0;i<8;i++) x[5*V+4096*i]=0;
    std::copy_n(x.data(),V,x.data()+6*V); // identical logits, different draw
    for (int i=0;i<V;i++) x[7*V+i]=float(i%31)-40;
    for(int t=0;t<8;t++) std::fill(x.begin()+t*V+TokensUsed,x.begin()+(t+1)*V,1.e30f);
    std::vector<int> order[8];
    for (int t=0;t<8;t++) {
        auto& a=order[t];
        a.resize(TokensUsed);
        std::iota(a.begin(),a.end(),0);
        std::stable_sort(a.begin(),a.end(),[&](int i,int j){ return x[t*V+i]>x[t*V+j]; });
    }
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    void *dev, *tmp;
    constexpr size_t bytes=1<<20;
    check(hipMalloc(&tmp,bytes));
    check(hipMalloc(&dev,x.size()*sizeof(float)));
    check(hipMemcpyAsync(dev,x.data(),x.size()*sizeof(float),hipMemcpyHostToDevice,stream));
    const auto logits=static_cast<const float*>(dev);
    const Case cases[]={{0,0,1},{1,1,1},{1,20,.95f},{.6f,20,.8f},{2,32,1},
                        {1,8,.5f},{.01f,2,.01f},{1,33,.95f},{1,0,.9f},{2,V,1}};
    int comparisons=0;
    for (int clocks : {0,1}) for (Case c:cases) {
        if(clocks) setenv("AGNES_RACE","1",1); else unsetenv("AGNES_RACE");
        const uint64_t seed=0xe34ad8ef567890abULL, draw=(1ULL<<34)+17;
        uint64_t state=seed+draw*11400714819323198485ULL;
        int expected[8], single[8];
        Arena arena{static_cast<char*>(tmp),bytes};
        for (int t=0;t<8;t++) {
            expected[t]=clocks?race(x.data()+t*V,order[t],c,seed,draw+t):oracle(x.data()+t*V,order[t],c,next(state));
            sample({stream,arena,99+t,1,false},logits+t*V,c.temp,c.k,c.p,seed,draw+t,single+t);
        }
        for (int n=1;n<=8;n++) {
            int got[8];
            sample({stream,arena,99,n,true},logits,c.temp,c.k,c.p,seed,draw,got);
            for (int t=0;t<n;t++) {
                if (got[t]!=expected[t] || got[t]!=single[t]) {
                    std::fprintf(stderr,"T=%g k=%d p=%g n=%d row=%d oracle=%d AR=%d batch=%d\n",
                                 c.temp,c.k,c.p,n,t,expected[t],single[t],got[t]);
                    return 1;
                }
                comparisons++;
            }
        }
    }
    check(hipFree(dev));
    check(hipFree(tmp));
    check(hipStreamDestroy(stream));
    std::printf("sample: %d IDs match host oracle and AR, n=1..8\n",comparisons);
}
