#pragma once

// Included after cdf.hpp. Reuse its projection descriptors, not its draw.
namespace topk_detail {
using top_detail::Best;
constexpr int tile=512, keep=4;
constexpr int candidates=vocab/tile*keep;
// Pinned layout: four IDs + scores per tile, a bounded refinement
// buffer per shard, then the FP64 reduction (reused as the sorted CDF).
constexpr int capacity=2048; // per shard, including the count
constexpr size_t host_bytes=(candidates+4*capacity)*sizeof(Best)+cdf_detail::host_bytes;
bool supported(double temp, double p, int k, double min_p) {
    return temp>0 && ((k>=2 && k<=64) || (!k && (min_p>0 || p<1)));
}
size_t scratch_bytes(int rows) {
    return (rows/256+1+rows/tile*keep+capacity)*sizeof(Best);
}

// One wave per tile. Also used instead of the target top-1 pass, so
// signal nonfinite values as well as subnormals (even on FTZ builds).
template<int K, bool measure, bool fast=false>
__global__ void shortlist(const float* scores, Best* out, int base) {
    int wave=blockIdx.x*4+threadIdx.x/64, lane=threadIdx.x%64;
    Best items[tile/64];
    bool special=false;
#pragma unroll
    for (int j=0;j<tile/64;++j) {
        // Spread nearby token IDs over tiles while keeping each wave
        // load contiguous. A crowded tile alone can force a dense retry.
        int i=(j*gridDim.x*4+wave)*64+lane;
        items[j]={scores[i],base+i};
        unsigned bits=__float_as_uint(items[j].score)&0x7fffffffu;
        special|=bits>=0x7f800000u || (bits && bits<0x00800000u);
    }
    if (__any(special)) {
        if (!lane) out[wave*K].id=-1;
        return;
    }
#pragma unroll
    for (int r=0;r<K;++r) {
        Best best=items[0];
#pragma unroll
        for (int j=1;j<tile/64;++j) best=top_detail::better(best,items[j]);
        if constexpr (fast) {
            // Stripes interleave IDs across lanes. Only a unique maximum
            // can skip the ID reduction; read back the original zero sign.
            float high=moe_detail::gate_detail::wave_max(best.score);
            auto owners=__ballot(best.score==high);
            if (owners & (owners-1)) best=top_detail::fold(best);
            else {
                int lane_id=__ffsll(owners)-1;
                best.score=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(best.score),lane_id));
                best.id=__builtin_amdgcn_readlane(best.id,lane_id);
            }
        } else best=top_detail::fold(best);
        if (!lane) out[wave*K+r]=best;
        if constexpr (measure) {
            // fold broadcasts the tile winner. Sum before masking ANY ID;
            // the global peak is not known until all four receipts arrive.
            if (!r) {
                double sum=0;
#pragma unroll
                for (int j=0;j<tile/64;++j) sum+=exp(double(items[j].score)-best.score);
#pragma unroll
                for (int d=32;d;d>>=1) sum+=__shfl_down(sum,d,64);
                if (!lane) reinterpret_cast<double*>(out+gridDim.x*4*K)[wave]=sum;
            }
        }
#pragma unroll
        for (int j=0;j<tile/64;++j)
            if (items[j].id==best.id) items[j].score=-__builtin_inff();
    }
}

template<int K=keep, bool measure=false, size_t N>
void collect(const std::array<cdf_detail::Shard,N>& shards, Best* host) {
    constexpr int rows=vocab/N, count=rows/tile*(K+int(measure));
    // One contiguous receipt per shard. The optional mass tail borrows
    // refinement scratch, dead until the subsequent draw.
    static_assert(sizeof(Best)==sizeof(double) && K<=keep && rows/tile<=capacity);
    static_assert(rows%(4*tile)==0);
    for (int d=0;d<int(N);++d) {
        const auto& s=shards[d];
        HIP_OK(hipSetDevice(s.device));
        Best* out=s.picks+rows/256+1;
        static const bool wave=std::getenv("NEMO_D18_WAVE")!=nullptr;
        if (!measure && wave)
            shortlist<K,measure,true><<<rows/(4*tile),256,0,s.stream>>>(s.scores,out,d*rows);
        else shortlist<K,measure><<<rows/(4*tile),256,0,s.stream>>>(s.scores,out,d*rows);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(host+d*count,out,count*sizeof(Best),hipMemcpyDeviceToHost,s.stream));
    }
    for (auto& s:shards) {
        HIP_OK(hipSetDevice(s.device));
        HIP_OK(hipStreamSynchronize(s.stream));
    }
}

// A broad nucleus or one crowded tile can hide a required candidate.
// Compact *all* ties at the threshold; a full buffer cannot prove a prefix.
template<bool relative>
__global__ void compact(const float* scores, Best* out, float level, int base, double floor) {
    int i=blockIdx.x*256+threadIdx.x;
    float x=scores[i];
    if (relative ? double(x)-level>=floor : x>=level) {
        int slot=1+atomicAdd(&out->id,1);
        if (slot<capacity) out[slot]={x,base+i};
    }
}

// The full-vocabulary device mass only bounds the cutoff; it never enters
// the sampled CDF. A tie with a missing ID or ambiguous boundary goes dense.
template<size_t N>
int nucleus(const std::array<cdf_detail::Shard,N>& shards, Best* scratch,
            std::vector<float>& scores, std::vector<int>& order,
            double peak, double temp, double p, uint64_t seed, float bound) {
    constexpr int limit=128, refine=1024;
    static_assert(N==1 || N==4);
    static_assert(refine<=candidates && limit<refine);
    // Same rounding envelope as sample_full: 262144 positive FP64 adds
    // contribute ~2^-35 relative error. Reject very small temperatures
    // to avoid dependence on device denormal handling in division.
    if (temp<std::numeric_limits<double>::min()) return -1;
    double* cdf=reinterpret_cast<double*>(scratch+N*capacity);
    const double mass=cdf_detail::collect(shards,peak,cdf,temp);
    if (!(mass>=1 && mass<=vocab)) return -1;
    const double target=p*mass, guard=mass*0x1p-32;
    auto better=[&](int a,int b) {return scores[a]!=scores[b] ? scores[a]>scores[b] : a<b;};
    auto draw=[&](int n,float missing) {
        double prefix=0;
        for (int i=0;i<n;++i) {
            if (scores[order[i]]<=missing) return -1;
            cdf[i]=prefix+=std::exp((double(scores[order[i]])-peak)/temp);
            if (prefix<target-guard) continue;
            if (prefix<=target+guard) return -1;
            double x=sampling_detail::uniform(seed)*prefix;
            return order[std::min(i,int(std::upper_bound(cdf,cdf+i+1,x)-cdf))];
        }
        return -1;
    };
    std::partial_sort(order.begin(),order.begin()+limit,order.end(),better);
    int id=draw(limit,bound);
    if (id>=0) return id;
    // A subset's 1024th score is a lower bound for rank 1024. Fetch
    // everything at or above it, then restore exact order including ties.
    std::nth_element(order.begin()+limit,order.begin()+refine-1,order.end(),better);
    float threshold=scores[order[refine-1]];
    constexpr int rows=vocab/N;
    static_assert(refine*sizeof(double)<=cdf_detail::host_bytes);
    for (int d=0;d<int(N);++d) {
        const auto& s=shards[d];
        HIP_OK(hipSetDevice(s.device));
        Best* out=s.picks+rows/256+1+rows/tile*keep;
        HIP_OK(hipMemsetAsync(out,0,sizeof(Best),s.stream));
        compact<false><<<rows/256,256,0,s.stream>>>(s.scores,out,threshold,d*rows,0);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(scratch+d*capacity,out,capacity*sizeof(Best),hipMemcpyDeviceToHost,s.stream));
    }
    for (auto& s:shards) {
        HIP_OK(hipSetDevice(s.device));
        HIP_OK(hipStreamSynchronize(s.stream));
    }
    order.clear();
    for (int d=0;d<int(N);++d) {
        const Best* items=scratch+d*capacity;
        if (items->id>=capacity) return -1;
        for (int j=1;j<=items->id;++j) {
            int token=items[j].id;
            if (token<d*rows || token>=(d+1)*rows) return -1;
            scores[token]=items[j].score;
            order.push_back(token);
        }
    }
    if (order.size()<refine) return -1;
    std::partial_sort(order.begin(),order.begin()+refine,order.end(),better);
    return draw(refine,-__builtin_inff());
}

// T=p=1, k=0, min_p=.005. Keep a packed list instead of scattering
// into a sparse vocab mirror. A passing fourth item invalidates only its
// own shard: replace that shard with an inclusive, exact floor selection.
template<size_t N>
int ranked_draw(const std::array<cdf_detail::Shard,N>& shards, Best* host,
                float peak, double floor, uint64_t seed) {
    constexpr int rows=vocab/N, stride=candidates/N;
    Best items[capacity];
    int n=0;
    bool retry[N]={};
    Best* scratch=host+candidates;
    static_assert((N==1 || N==4) && candidates<=capacity);
    for (int d=0;d<int(N);++d) {
        int start=n;
        for (int i=d*stride;i<(d+1)*stride;i+=keep) {
            if (double(host[i].score)-peak<floor) continue;
            if (double(host[i+keep-1].score)-peak>=floor) {
                n=start;
                retry[d]=true;
                break;
            }
            for (int j=0;j<keep-1;++j) {
                auto x=host[i+j];
                if (double(x.score)-peak<floor) break;
                if (x.id<d*rows || x.id>=(d+1)*rows) return -1;
                items[n++]=x;
            }
        }
    }
    // All tiles passed the special-value check. FP32 inputs widen exactly;
    // even the smallest nonzero difference is normal in FP64. Compare the
    // same subtraction to the host log, never a rounded peak+floor.
    for (int d=0;d<int(N);++d) if (retry[d]) {
        const auto& s=shards[d];
        HIP_OK(hipSetDevice(s.device));
        Best* out=s.picks+rows/256+1+stride;
        HIP_OK(hipMemsetAsync(out,0,sizeof(Best),s.stream));
        compact<true><<<rows/256,256,0,s.stream>>>(s.scores,out,peak,d*rows,floor);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(scratch+d*capacity,out,capacity*sizeof(Best),hipMemcpyDeviceToHost,s.stream));
    }
    // Drain every submitted transfer before any overflow can return dense.
    for (int d=0;d<int(N);++d) if (retry[d]) {
        HIP_OK(hipSetDevice(shards[d].device));
        HIP_OK(hipStreamSynchronize(shards[d].stream));
    }
    for (int d=0;d<int(N);++d) if (retry[d]) {
        const Best* buf=scratch+d*capacity;
        int count=buf->id;
        if (count<keep || count>=capacity || count>capacity-n) return -1;
        for (int i=1;i<=count;++i) {
            if (buf[i].id<d*rows || buf[i].id>=(d+1)*rows) return -1;
            items[n++]=buf[i];
        }
    }
    if (!n) return -1;
    if (n==1) return items[0].id;
    std::sort(items,items+n,[](Best a,Best b){
        return a.score!=b.score ? a.score>b.score : a.id<b.id;
    });
    // Same serial double CDF as sample_cpu. Each weight is at least
    // ~.005, so the prefix strictly increases and p=1 includes all n.
    double cdf[capacity], mass=0;
    for (int i=0;i<n;++i) cdf[i]=mass+=std::exp(double(items[i].score)-items[0].score);
    double target=sampling_detail::uniform(seed)*mass;
    return items[std::min(n-1,int(std::upper_bound(cdf,cdf+n,target)-cdf))].id;
}

// The scratch also serves unfiltered sampling. Consume a previously
// collected shortlist only for its own projection, otherwise refresh it.
template<size_t N>
int sample(const std::array<cdf_detail::Shard,N>& shards, Best* host,
           std::vector<float>& scores, double temp, double p, int k, uint64_t seed,
           double min_p, bool ready=false) {
    if (!ready) collect(shards,host);
    float peak=-__builtin_inff();
    for (int i=0;i<candidates;i+=keep) {
        if (host[i].id<0) return -1;
        peak=std::max(peak,host[i].score);
    }
    const double floor=min_p>0 ? std::log(min_p) : -__builtin_inf();
    static const bool packed=std::getenv("NEMO_D18_RANKED")!=nullptr;
    if (packed && temp==1 && p==1 && !k && min_p==.005)
        return ranked_draw(shards,host,peak,floor,seed);
    auto excluded=[&](float x){return (double(x)-peak)/temp<floor;};
    std::vector<int> order;
    order.reserve(candidates);
    float bound=-__builtin_inff();
    for (int i=0;i<candidates;i+=keep) {
        // A whole sorted tile can fail min-p. Don't scatter its scores
        // into the host mirror or put its IDs through partial_sort.
        if (excluded(host[i].score)) continue;
        for (int j=0;j<keep;++j) {
            auto x=host[i+j];
            if (x.id<0 || x.id>=vocab) return -1;
            if (excluded(x.score)) break;
            scores[x.id]=x.score;
            order.push_back(x.id);
        }
        bound=std::max(bound,host[i+keep-1].score);
    }
    if (!k && !min_p) {
        // No floor: every tile contributed exactly keep candidates.
        return nucleus(shards,host+candidates,scores,order,peak,temp,p,seed,bound);
    }
    // Either every omitted logit fails the same strict min-p test,
    // or the kth known score must strictly beat the omitted bound.
    if (excluded(bound)) {
        if (order.empty()) return -1;
        if (order.size()==1) return order.front(); // never pass sparse k=1 to sample_cpu
        bound=-__builtin_inff();
        if (!k || k>int(order.size())) k=int(order.size());
        if (k>256) return -1; // larger CPU selections require the full mirror
    } else if (!k || int(order.size())<k) return -1;
    return sample_cpu(scores,temp,p,k,seed,min_p,std::move(order),bound);
}
} // namespace topk_detail
