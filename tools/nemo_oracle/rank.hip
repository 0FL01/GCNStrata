// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/rank.hip -o nemo-rank
// Run with NEMO_TOPK=1. Compare device shortlists against full CPU sorting.
#define main nemo_main
#include "../../src/nemo/main.hip"
#undef main

int main() try {
    using namespace nemo;
    if (!topk_detail::enabled) throw std::runtime_error("set NEMO_TOPK=1");
    using top_detail::Best;
    constexpr int rows=vocab/4;
    std::array<cdf_detail::Shard,4> shards{};
    Best* host=nullptr;
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),topk_detail::host_bytes,hipHostMallocPortable));
    for (int d=0;d<4;++d) {
        HIP_OK(hipSetDevice(d));
        void *scores=nullptr,*picks=nullptr;
        HIP_OK(hipMalloc(&scores,rows*sizeof(float)));
        HIP_OK(hipMalloc(&picks,topk_detail::scratch_bytes(rows)));
        shards[d]={d,nullptr,static_cast<float*>(scores),static_cast<Best*>(picks)};
    }
    std::mt19937 rng(906);
    int fast=0, fallback=0;
    std::vector<float> logits(vocab), mirror(vocab);
    for (int test=0;test<24;++test) {
        for (auto& f:logits) f=float(int(rng()%65536)-32768)/4096;
        if (test==0) std::fill(logits.begin(),logits.end(),0.f);
        if (test==1) for (int i=0;i<5;++i) logits[i]=20.f;
        if (test==2) for (int i=0;i<4;++i) logits[i*rows+123]=20.f;
        if (test==3) for (int i=0;i<5;++i) logits[i]=20.f-i;
        if (test>3) logits[rng()%vocab]=8.f+test*.5f;
        if (test==21) logits[rows-1]=std::numeric_limits<float>::denorm_min();
        if (test==22) logits[rows]=__builtin_inff();
        if (test==23) logits[vocab-1]=__builtin_nanf("");
        for (auto s:shards) {
            HIP_OK(hipSetDevice(s.device));
            HIP_OK(hipMemcpy(const_cast<float*>(s.scores),logits.data()+s.device*rows,rows*sizeof(float),hipMemcpyHostToDevice));
        }
        topk_detail::collect(shards,host);
        for (int k:{0,2,4,5,32,64}) for (double m:{0.,.02,1.,std::exp(-3./.6)}) {
            const uint64_t seed=rng();
            std::fill(mirror.begin(),mirror.end(),__builtin_nanf(""));
            int id=topk_detail::sample(shards,host,mirror,.6,.95,k,seed,m,true);
            if (test>=21 && id>=0) throw std::runtime_error("special accepted");
            if (id<0) { ++fallback; continue; }
            if (id!=sample_cpu(logits,.6,.95,k,seed,m)) throw std::runtime_error("wrong draw");
            ++fast;
        }
    }
    if (!fast || !fallback) throw std::runtime_error("missing branch coverage");
    for (auto s:shards) {
        HIP_OK(hipSetDevice(s.device));
        HIP_OK(hipFree(const_cast<float*>(s.scores)));
        HIP_OK(hipFree(s.picks));
    }
    HIP_OK(hipHostFree(host));
    std::printf("n=%d ranked exact=%d fallback=%d\n",fast+fallback,fast,fallback);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
