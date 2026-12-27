// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/rank.hip -o nemo-rank
// Compare device shortlists against full CPU sorting.
#include "../../src/nemo/graph.hpp"
#include "../../src/nemo/sampling.hpp"
#include <random>

namespace nemo {
#include "../../src/nemo/top1.hpp"
#include "../../src/nemo/cdf.hpp"
#include "../../src/nemo/topk.hpp"
}

template<int N>
void check_rank() {
    using namespace nemo;
    using top_detail::Best;
    constexpr int rows=vocab/N;
    std::array<cdf_detail::Shard,N> shards{};
    Best* host=nullptr;
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),topk_detail::host_bytes,hipHostMallocPortable));
    Best* mapped=nullptr;
    constexpr size_t bytes=topk_detail::candidates*sizeof(Best);
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&mapped),bytes,hipHostMallocPortable|hipHostMallocCoherent));
    for (int d=0;d<N;++d) {
        HIP_OK(hipSetDevice(d));
        void *scores=nullptr,*picks=nullptr;
        HIP_OK(hipMalloc(&scores,rows*sizeof(float)));
        HIP_OK(hipMalloc(&picks,topk_detail::scratch_bytes(rows)));
        shards[d]={d,nullptr,static_cast<float*>(scores),static_cast<Best*>(picks)};
    }
    std::mt19937 rng(906);
    int fast=0, fallback=0;
    std::vector<float> logits(vocab), mirror(vocab);
    auto project=[&] {
        for (auto s:shards) {
            HIP_OK(hipSetDevice(s.device));
            HIP_OK(hipMemcpy(const_cast<float*>(s.scores),logits.data()+s.device*rows,rows*sizeof(float),hipMemcpyHostToDevice));
        }
        // The unsplit mass kernel reads the saved top-1 score.
        if constexpr (N==1) {
            if (std::all_of(logits.begin(),logits.end(),[](float x){return std::isfinite(x);}))
                top_detail::argmax(shards[0].scores,shards[0].picks,nullptr);
        }
        topk_detail::collect(shards,host);
        std::memset(mapped,0xa5,bytes);
        constexpr int k=topk_detail::keep;
        topk_detail::collect<k,false,true>(shards,mapped);
        for (int i=0;i<topk_detail::candidates;i+=k) {
            // A special tile only publishes the first ID.
            if (host[i].id<0 ? mapped[i].id!=host[i].id : std::memcmp(host+i,mapped+i,k*sizeof(Best))!=0)
                throw std::runtime_error("mapped top-four receipt mismatch");
        }
    };
    // Exactly two atoms after FP64 underflow. The sorted cutoff is
    // ambiguous at and around 1/2; do not make a best-effort choice.
    std::fill(logits.begin(),logits.end(),-1000.f);
    logits[128]=logits[vocab/2+64]=0;
    project();
    for (double offset:{-1e-6,-1e-12,0.,1e-12,1e-6}) {
        double p=.5+offset;
        int id=topk_detail::sample(shards,host,mirror,1.,p,0,906,0.,true);
        if (std::abs(offset)<1e-10) {
            if (id>=0) throw std::runtime_error("uncertain nucleus accepted");
        } else if (id!=sample_cpu(logits,1.,p,0,906,0.)) throw std::runtime_error("nucleus cutoff");
    }
    // Equal maxima in 256 stripes. The required prefix exceeds the first
    // pass; order by ID even after atomic compaction, or reject overflow.
    for (int count:{1024,2047,2048}) {
        std::fill(logits.begin(),logits.end(),-1000.f);
        for (int i=0;i<count;++i) logits[(i%256)*64+i/256]=0.f;
        // A 4-way shard has only 128 tiles (512 returned scores);
        // supply the other 512 in shard one to force a zero threshold.
        if constexpr (N==4) for (int i=0;i<512;++i) logits[rows+(i%128)*64+i/128]=0.f;
        project();
        for (uint64_t seed:{1,906,1234}) {
            int id=topk_detail::sample(shards,host,mirror,1.,.33,0,seed,0.,true);
            int expected=count==2048 ? -1 : sample_cpu(logits,1.,.33,0,seed,0.);
            if (id!=expected) throw std::runtime_error("refined nucleus");
        }
    }
    int packed_fast=0, packed_dense=0;
    auto packed=[&](bool dense=false) {
        project();
        for (uint64_t seed:{1,557,906}) {
            int id=topk_detail::sample(shards,host,mirror,1.,1.,0,seed,.005,true);
            if (id!=(dense ? -1 : sample_cpu(logits,1.,1.,0,seed,.005)))
                throw std::runtime_error("packed floor draw or fallback");
            if (dense) ++packed_dense; else ++packed_fast;
        }
    };
    // More than the old 256 cap, but no fourth survivor in any tile.
    // Within tile zero the later stripe has the lower lane, not lower ID.
    std::fill(logits.begin(),logits.end(),-1000.f);
    for (int i=1;i<=256;++i) logits[i*64]=0.f;
    logits[63]=-0.f;
    logits[rows/8]=0.f;
    packed();
    if (host[0].id!=63 || !std::signbit(host[0].score)) throw std::runtime_error("striped zero tie");
    // Four maxima force compaction. Rounding peak+log(.005) to float
    // admits ID 4 incorrectly; seed 557 draws the last survivor (ID 5).
    std::fill(logits.begin(),logits.end(),-1000.f);
    std::fill_n(logits.begin(),4,6.f);
    logits[4]=float(6.+std::log(.005));
    logits[5]=std::nextafter(logits[4],6.f);
    packed();
    // A shard needs a count slot, but the merged list does not.
    for (int count:{2047,2048}) {
        std::fill(logits.begin(),logits.end(),-1000.f);
        for (int i=0;i<count;++i) logits[i]=i%2 ? -0.f : 0.f;
        packed(count==2048);
    }
    if constexpr (N==4) {
        std::fill(logits.begin(),logits.end(),-1000.f);
        std::fill_n(logits.begin(),1024,0.f);
        logits[rows]=0.f;
        packed(); // one crowded shard plus a clean shard
        for (int count:{1024,1025}) {
            std::fill_n(logits.begin()+rows,count,0.f);
            packed(count==1025); // two crowded shards, 2048 then 2049
        }
    }
    for (int test=0;test<24;++test) {
        for (auto& f:logits) f=float(int(rng()%65536)-32768)/4096;
        if (test==0) std::fill(logits.begin(),logits.end(),0.f);
        if (test==1) for (int i=0;i<5;++i) logits[i]=20.f;
        if (test==2) for (int i=0;i<4;++i) logits[i*(vocab/4)+123]=20.f;
        if (test==3) for (int i=0;i<5;++i) logits[i]=20.f-i;
        if (test>3) logits[rng()%vocab]=8.f+test*.5f;
        if (test==21) logits[rows-1]=std::numeric_limits<float>::denorm_min();
        if (test==22) logits[vocab/4]=__builtin_inff();
        if (test==23) logits[vocab-1]=__builtin_nanf("");
        if (test>=21) packed(true); // subnormal, infinity, NaN
        else project();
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
    HIP_OK(hipHostFree(mapped));
    HIP_OK(hipHostFree(host));
    std::printf("n=%d shards=%d ranked exact=%d fallback=%d + cutoff/overflow checks; packed exact=%d fallback=%d\n",
                fast+fallback,N,fast,fallback,packed_fast,packed_dense);
}

int main() try {
    if (!nemo::topk_detail::supported(.6, .95, 0, 0.))
        throw std::runtime_error("ranked nucleus required");
    check_rank<1>();
    check_rank<4>();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
