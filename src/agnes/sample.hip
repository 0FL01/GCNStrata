#include "sample.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace agnes {
namespace {
constexpr int Limit=32, Span=512, Tiles=(V+Span-1)/Span, Groups=(Tiles+63)/64;
struct Pick { float score; int id; };
__host__ __device__ bool before(Pick a, Pick b) {
    return a.score>b.score || (a.score==b.score && a.id<b.id);
}
__device__ Pick winner(Pick a) {
    for (int d=32;d;d>>=1) {
        Pick b{__shfl_xor(a.score,d,64),__shfl_xor(a.id,d,64)};
        if (before(b,a)) a=b;
    }
    return a;
}

// One wave per tile. Keep all eight logits per lane in registers. A token
// outside its tile's top k cannot survive global top k, even at a tied cut.
template<bool Greedy>
__global__ void shortlist(const float* logits, int k, Pick* out) {
    int lane=threadIdx.x, tile=blockIdx.x, row=blockIdx.y;
    float x[Span/64];
    int base=tile*Span+lane;
    #pragma unroll
    for (int j=0;j<Span/64;j++) {
        int id=base+j*64;
        float v=id<TokensUsed ? logits[row*V+id] : -INFINITY;
        x[j]=isnan(v) ? -INFINITY : v;
    }
    for (int i=0;i<(Greedy ? 1 : k);i++) {
        Pick a{-INFINITY,V};
        #pragma unroll
        for (int j=0;j<Span/64;j++) {
            // NaN marks a consumed entry; -inf itself is a legal mask.
            Pick b{x[j],base+j*64};
            if (before(b,a)) a=b;
        }
        a=winner(a);
        if (!lane) out[(row*k+i)*Tiles+tile]=a;
        if (!Greedy) {
            #pragma unroll
            for (int j=0;j<Span/64;j++) if (base+j*64==a.id) x[j]=NAN;
        }
    }
}

// Merge 64 sorted lists per wave. Stage rank-major in LDS so each pop only
// needs one local head update, not a dependent HBM read. Finish the last
// eight lists on the host where the result is consumed.
__global__ void merge_tiles(const Pick* in, int k, Pick* out) {
    __shared__ Pick list[Limit][64];
    int lane=threadIdx.x, group=blockIdx.x, row=blockIdx.y, tile=group*64+lane;
    for (int i=0;i<k;i++)
        list[i][lane]=tile<Tiles ? in[(row*k+i)*Tiles+tile] : Pick{-INFINITY,V};
    int head=0;
    for (int i=0;i<k;i++) {
        Pick a=list[head][lane], best=winner(a);
        if (!lane) out[(row*Groups+group)*k+i]=best;
        head+=a.id==best.id;
    }
}

__global__ void finish16(const Pick* partial,Candidates* result) {
    const int row=blockIdx.x,lane=threadIdx.x;
    int offset=0;
    for(int k=0;k<16;k++) {
        Pick p=lane<Groups?partial[(row*Groups+lane)*16+offset]:Pick{-INFINITY,V};
        Pick choice=winner(p);
        if(!lane) { result[row].id[k]=choice.id; result[row].score[k]=choice.score; }
        offset+=p.id==choice.id;
    }
}

// SplitMix64 at counter draw. Exactly 53 random bits, uniform on [0,1).
double uniform(uint64_t seed, uint64_t draw) {
    uint64_t z=seed+0x9e3779b97f4a7c15ULL*(draw+1);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return ((z^(z>>31))>>11)*0x1p-53;
}

int choose(const Pick* a, int k, float temp, float p, uint64_t seed,uint64_t draw,double* cdf) {
    double sum=0;
    for (int i=0;i<k;i++) {
        // Equal maxima also handles +inf ties and entirely masked rows.
        sum+=a[i].score==a[0].score ? 1.0 : std::exp((double(a[i].score)-a[0].score)/temp);
        cdf[i]=sum;
    }
    auto last=std::lower_bound(cdf,cdf+k,p*sum);
    if(std::getenv("AGNES_RACE")) {
        // Independent exponential clocks indexed by token *identity*, not
        // rank. Using the same clocks in p and q increases agreement when
        // the two models swap ranks. The target still samples exactly p:
        // sampling from q alone can never commit a token. draw < 500000.
        int best=0;
        double score=-INFINITY;
        for(int i=0;i<=last-cdf;++i) {
            double u=uniform(seed,(draw<<18)+a[i].id);
            double z=a[i].score==a[0].score ? 0. : (double(a[i].score)-a[0].score)/temp;
            if(u>0.) z-=std::log(-std::log(u)); else z=-INFINITY;
            if(z>score) { score=z; best=i; }
        }
        return a[best].id;
    }
    return a[std::upper_bound(cdf,last,uniform(seed,draw)*(*last))-cdf].id;
}
} // namespace

int propose(const Candidates& candidates,const float* edge,float temp,int k,float p,
            uint64_t seed,uint64_t draw) {
    Pick picks[16];
    for(int i=0;i<16;++i) picks[i]={edge[i],candidates.id[i]};
    std::sort(picks,picks+16,before);
    double cdf[16];
    return !temp ? picks[0].id : choose(picks,k?std::min(k,16):16,temp,p,seed,draw,cdf);
}

void top16(Run r,const float* logits,Candidates* out) {
    Pick* tiles=r.tmp.take<Pick>(r.n*16*Tiles);
    Pick* partial=r.tmp.take<Pick>(r.n*16*Groups);
    shortlist<false><<<dim3(Tiles,r.n),64,0,r.stream>>>(logits,16,tiles);
    merge_tiles<<<dim3(Groups,r.n),64,0,r.stream>>>(tiles,16,partial);
    finish16<<<r.n,64,0,r.stream>>>(partial,out);
    check(hipGetLastError());
}

void sample(Run r, const float* logits, float temp, int top_k, float top_p,
            uint64_t seed, uint64_t draw, int* ids) {
    if (r.n<1 || r.n>8 || !ids || !logits || !std::isfinite(temp) || temp<0 ||
        top_k<0 || !(top_p>0 && top_p<=1)) throw std::invalid_argument("invalid sample arguments");
    int k=temp==0 ? 1 : (top_k ? std::min(top_k,TokensUsed) : TokensUsed);
    auto receive=[&](void* dst, const void* src, size_t bytes) {
        check(hipMemcpyAsync(dst,src,bytes,hipMemcpyDeviceToHost,r.stream));
        check(hipStreamSynchronize(r.stream));
    };
    if (k>Limit) {
        std::vector<float> host(r.n*V);
        std::vector<Pick> a(TokensUsed);
        std::vector<double> cdf(k);
        receive(host.data(),logits,host.size()*sizeof(float));
        for (int t=0;t<r.n;t++) {
            for (int i=0;i<TokensUsed;i++) {
                float v=host[t*V+i];
                a[i]={std::isnan(v) ? -INFINITY : v,i};
            }
            if (k<TokensUsed) std::nth_element(a.begin(),a.begin()+k,a.end(),before);
            std::sort(a.begin(),a.begin()+k,before);
            ids[t]=choose(a.data(),k,temp,top_p,seed,draw+t,cdf.data());
        }
        return;
    }
    Pick* tiles=r.tmp.take<Pick>(r.n*k*Tiles);
    dim3 grid(Tiles,r.n);
    if (k==1) {
        shortlist<true><<<grid,64,0,r.stream>>>(logits,1,tiles);
        check(hipGetLastError());
        Pick host[8*Tiles];
        receive(host,tiles,r.n*Tiles*sizeof(Pick));
        for (int t=0;t<r.n;t++)
            ids[t]=std::min_element(host+t*Tiles,host+(t+1)*Tiles,before)->id;
        return;
    }
    Pick* merged=r.tmp.take<Pick>(r.n*Groups*k);
    shortlist<false><<<grid,64,0,r.stream>>>(logits,k,tiles);
    check(hipGetLastError());
    merge_tiles<<<dim3(Groups,r.n),64,0,r.stream>>>(tiles,k,merged);
    check(hipGetLastError());
    Pick host[8*Groups*Limit];
    receive(host,merged,r.n*Groups*k*sizeof(Pick));
    for (int t=0;t<r.n;t++) {
        Pick* a=host+t*Groups*k;
        std::partial_sort(a,a+k,a+Groups*k,before);
        double cdf[Limit];
        ids[t]=choose(a,k,temp,top_p,seed,draw+t,cdf);
    }
}
} // namespace agnes
