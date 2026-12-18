#pragma once

// Included after cdf.hpp. Reuse its projection descriptors, not its draw.
namespace topk_detail {
using top_detail::Best;
const bool enabled=[] {
    const char* value=std::getenv("NEMO_TOPK");
    return value && value[0]=='1' && !value[1];
}();
constexpr int tile=512, keep=4;
constexpr size_t host_bytes=vocab/tile*keep*sizeof(Best);
size_t scratch_bytes(int rows) {
    return (rows/256+1+(enabled ? rows/tile*keep : 0))*sizeof(Best);
}

// One wave per tile. Also used instead of the target top-1 pass, so
// signal nonfinite values as well as subnormals (even on FTZ builds).
__global__ void shortlist(const float* scores, Best* out, int base) {
    int wave=blockIdx.x*4+threadIdx.x/64, lane=threadIdx.x%64;
    Best items[tile/64];
    bool special=false;
#pragma unroll
    for (int j=0;j<tile/64;++j) {
        int i=(j*gridDim.x*4+wave)*64+lane;
        items[j]={scores[i],base+i};
        unsigned bits=__float_as_uint(items[j].score)&0x7fffffffu;
        special|=bits>=0x7f800000u || (bits && bits<0x00800000u);
    }
    if (__any(special)) {
        if (!lane) out[wave*keep].id=-1;
        return;
    }
#pragma unroll
    for (int r=0;r<keep;++r) {
        Best best=items[0];
#pragma unroll
        for (int j=1;j<tile/64;++j) best=top_detail::better(best,items[j]);
        best=top_detail::fold(best);
        if (!lane) out[wave*keep+r]=best;
#pragma unroll
        for (int j=0;j<tile/64;++j)
            if (items[j].id==best.id) items[j].score=-__builtin_inff();
    }
}

template<size_t N>
void collect(const std::array<cdf_detail::Shard,N>& shards, Best* host) {
    constexpr int rows=vocab/N, count=rows/tile*keep;
    static_assert(rows%(4*tile)==0);
    for (int d=0;d<int(N);++d) {
        const auto& s=shards[d];
        HIP_OK(hipSetDevice(s.device));
        Best* out=s.picks+rows/256+1;
        shortlist<<<rows/(4*tile),256,0,s.stream>>>(s.scores,out,d*rows);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(host+d*count,out,count*sizeof(Best),hipMemcpyDeviceToHost,s.stream));
    }
    for (auto& s:shards) {
        HIP_OK(hipSetDevice(s.device));
        HIP_OK(hipStreamSynchronize(s.stream));
    }
}

// The scratch also serves unfiltered sampling. Consume a previously
// collected shortlist only for its own projection, otherwise refresh it.
template<size_t N>
int sample(const std::array<cdf_detail::Shard,N>& shards, Best* host,
           std::vector<float>& scores, double temp, double p, int k, uint64_t seed,
           double min_p, bool ready=false) {
    if (!ready) collect(shards,host);
    constexpr int size=vocab/tile*keep;
    static_assert(keep>=2); // sample_cpu(k==1) would require a dense mirror
    float peak=-__builtin_inff();
    for (int i=0;i<size;i+=keep) {
        if (host[i].id<0) return -1;
        peak=std::max(peak,host[i].score);
    }
    const double floor=min_p>0 ? std::log(min_p) : -__builtin_inf();
    auto excluded=[&](float x){return (double(x)-peak)/temp<floor;};
    std::vector<int> order;
    order.reserve(size);
    float bound=-__builtin_inff();
    for (int i=0;i<size;i+=keep) {
        // A whole sorted tile can fail min-p. Don't scatter its scores
        // into the host mirror or put its IDs through partial_sort.
        if (excluded(host[i].score)) continue;
        for (int j=0;j<keep;++j) {
            auto x=host[i+j];
            scores[x.id]=x.score;
            order.push_back(x.id);
        }
        bound=std::max(bound,host[i+keep-1].score);
    }
    // If every omitted row strictly fails the very same min-p test,
    // rank k itself need not be certified. Otherwise keep the original
    // strict rank check (or request dense replay for too few rows).
    if (excluded(bound)) {
        bound=-__builtin_inff();
        k=std::min(k,int(order.size()));
    } else if (int(order.size())<k) return -1;
    return sample_cpu(scores,temp,p,k,seed,min_p,std::move(order),bound);
}
} // namespace topk_detail
