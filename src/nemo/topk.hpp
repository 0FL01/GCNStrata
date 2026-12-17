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

// One wave per tile. The completed top-1 pass already checked every logit
// for finiteness. Defer subnormals to the host even on flush-to-zero builds.
__global__ void shortlist(const float* scores, Best* out, int base) {
    int wave=blockIdx.x*4+threadIdx.x/64, lane=threadIdx.x%64;
    Best items[tile/64];
    bool tiny=false;
#pragma unroll
    for (int j=0;j<tile/64;++j) {
        int i=wave*tile+j*64+lane;
        items[j]={scores[i],base+i};
        unsigned bits=__float_as_uint(items[j].score)&0x7fffffffu;
        tiny|=bits && bits<0x00800000u;
    }
    if (__any(tiny)) {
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
int sample(const std::array<cdf_detail::Shard,N>& shards, Best* host,
           std::vector<float>& scores, double temp, double p, int k, uint64_t seed, double min_p) {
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
    // Only these IDs are valid in the host mirror until materialize().
    std::vector<int> order;
    order.reserve(vocab/tile*keep);
    float bound=-__builtin_inff();
    for (int i=0;i<vocab/tile*keep;++i) {
        int id=host[i].id;
        if (id<0 || id>=vocab) return -1;
        scores[id]=host[i].score;
        order.push_back(id);
        if (i%keep==keep-1) bound=std::max(bound,scores[id]);
    }
    return sample_cpu(scores,temp,p,k,seed,min_p,std::move(order),bound);
}
} // namespace topk_detail
