// D18: compare one-wave and cooperative MQA4 E4M3 decode, including merge.
#include "../../src/nemo/graph.hpp"
#include <algorithm>
#include <cstring>
#include <random>

namespace {
using namespace nemo::dsa_detail;
using nemo::check;
constexpr int tiles=top/tile, np=heads*tiles*stride, nq=heads*dim, cases=32;

template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n) { HIP_OK(hipMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
    explicit Buffer(const std::vector<T>& v): Buffer(v.size()) {
        HIP_OK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));
    }
    ~Buffer() { (void)hipFree(p); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void read(T* dst,int n) { HIP_OK(hipMemcpy(dst,p,n*sizeof(T),hipMemcpyDeviceToHost)); }
};

void probe(int n) {
    std::mt19937 rng(906+n);
    std::vector<float> q(nq*cases), kv(n*row_slots<true>);
    std::vector<int> ids(top*cases);
    for(auto& x:q) x=float(int(rng()>>8)-8388608)*0x1p-22f;
    std::fill_n(q.begin(),nq,0.f); // uniform probabilities, includes every V
    for(int i=0;i<n;++i) {
        float* row=kv.data()+row_slots<true>*i;
        auto bytes=reinterpret_cast<unsigned char*>(row);
        for(int j=0;j<512;++j) bytes[j]=(rng()%127u) | (rng()&128u);
        for(int j=0;j<4;++j) row[128+j]=(i+j)%97 ? std::ldexp(1.f,int(rng()%11)-15) : 0.f;
    }
    for(int i=0;i<cases;++i) {
        // Stratified keys without replacement. Also test a non-monotone tie suffix.
        auto at=ids.begin()+top*i;
        for(int j=0;j<top;++j) {
            int lo=j*n/top, hi=(j+1)*n/top;
            at[j]=lo+int(rng()%(hi-lo));
        }
        if(i==0) { at[0]=0; at[top-1]=n-1; }
        if(i%4==1) std::rotate(at,at+173,at+top);
    }
    Buffer<float> query(q),cache(kv),parts(np),dst(nq);
    Buffer<int> keys(ids);
    auto run=[&](int g,int i) {
        auto x=query.p+i*nq;
        auto selected=keys.p+i*top;
        if(g) attend_cooperative<<<dim3(heads/4,tiles),256>>>(x,cache.p,selected,parts.p);
        else attend_mqa<true><<<dim3(heads/4,tiles),64>>>(x,cache.p,selected,parts.p);
        merge<<<heads,256>>>(parts.p,tiles,dst.p,top);
    };
    std::vector<float> want(np+nq),got(np+nq);
    for(int i=0;i<cases;++i) for(int g:{0,1}) {
        HIP_OK(hipMemset(parts.p,g ? 0xfe : 0xff,np*sizeof(float)));
        HIP_OK(hipMemset(dst.p,g ? 0xfe : 0xff,nq*sizeof(float)));
        run(g,i);
        HIP_OK(hipGetLastError());
        parts.read(got.data(),np);
        dst.read(got.data()+np,nq);
        if(!g) {
            for(float x:got) if(!std::isfinite(x)) throw std::runtime_error("invalid control");
            want=got;
        } else if(std::memcmp(want.data(),got.data(),got.size()*sizeof(float)))
            throw std::runtime_error("different MQA partials or output: n="+std::to_string(n)+", case="+std::to_string(i));
    }
    std::printf("n=%d exact=%d partials=%d outputs=%d\n",n,cases,np,nq);
    hipEvent_t start,stop;
    HIP_OK(hipEventCreate(&start)); HIP_OK(hipEventCreate(&stop));
    for(int pass=0;pass<6;++pass) {
        for(int j=0;j<2;++j) {
            const int g=(pass+j)&1;
            for(int i=0;i<cases;++i) run(g,i);
            HIP_OK(hipEventRecord(start,nullptr));
            for(int i=0;i<4*cases;++i) run(g,i%cases);
            HIP_OK(hipEventRecord(stop,nullptr));
            HIP_OK(hipGetLastError()); HIP_OK(hipEventSynchronize(stop));
            float ms=0;
            HIP_OK(hipEventElapsedTime(&ms,start,stop));
            std::printf("n=%d pass=%d cooperative=%d us=%.3f\n",n,pass,g,ms*1000/(4*cases));
        }
    }
    HIP_OK(hipEventDestroy(start)); HIP_OK(hipEventDestroy(stop));
}
}

int main() try {
    for(int n:{20480,81920,500000}) probe(n);
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"nemo-cooperative: %s\n",e.what());
    return 1;
}
