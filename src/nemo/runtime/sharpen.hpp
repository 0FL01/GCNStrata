#pragma once
// Included inside nemo. D12 sampling policy lives only in the command loop,
// never in a checkpoint, target score buffer, or speculative proposal.
namespace d12 {
struct MarginTile { double mass,other; };
constexpr int margin_rows=512;

// The completed split projection already found and validated the global
// maximum. Exclude exactly its ID (not its value) for the runner-up.
__global__ void margin_tiles(const float* scores, int winner, double peak, MarginTile* out) {
    const int wave=blockIdx.x*4+threadIdx.x/64, lane=threadIdx.x%64;
    double mass=0, other=-__builtin_inf();
#pragma unroll
    for(int j=0;j<margin_rows;j+=64) {
        int i=wave*margin_rows+j+lane;
        double x=scores[i];
        mass+=exp(x-peak);
        if(i!=winner && x>other) other=x;
    }
#pragma unroll
    for(int d=32;d;d>>=1) {
        mass+=__shfl_down(mass,d,64);
        double y=__shfl_down(other,d,64);
        if(y>other) other=y;
    }
    if(!lane) out[wave]={mass,other};
}

inline double device_margin(Session& s) {
    constexpr int rows=SplitHead::rows, count=rows/margin_rows;
    static_assert(rows%(4*margin_rows)==0);
    // Reuse dead top-1 partials and host refinement space. The pinned
    // shortlist may be live for min-p; leave every candidate intact.
    static_assert(count*sizeof(MarginTile)<=rows/256*sizeof(top_detail::Best));
    constexpr size_t offset=topk_detail::candidates*sizeof(top_detail::Best);
    static_assert(offset+4*count*sizeof(MarginTile)<=topk_detail::host_bytes);
    auto* host=reinterpret_cast<MarginTile*>(reinterpret_cast<unsigned char*>(s.cdf_host)+offset);
    const double peak=s.split->best[s.device_winner/rows].score;
    auto shards=s.split->shards();
    for(int d=0;d<4;++d) {
        auto& part=shards[d];
        HIP_OK(hipSetDevice(part.device));
        auto* out=reinterpret_cast<MarginTile*>(part.picks);
        margin_tiles<<<count/4,256,0,part.stream>>>(part.scores,s.device_winner-d*rows,peak,out);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(host+d*count,out,count*sizeof(*out),hipMemcpyDeviceToHost,part.stream));
    }
    for(auto& part:shards) {
        HIP_OK(hipSetDevice(part.device));
        HIP_OK(hipStreamSynchronize(part.stream));
    }
    double mass=0, other=-__builtin_inf();
    for(int i=0;i<4*count;++i) {
        mass+=host[i].mass;
        other=std::max(other,host[i].other);
    }
    if(!(mass>=1 && mass<=vocab && std::isfinite(other) && other<=peak))
        throw std::runtime_error("invalid D12 target reduction");
    return -std::expm1(other-peak)/mass;
}

// Host-only tips (prefill, checkpoints, Z). No dependence on device_winner.
inline double host_margin(const std::vector<float>& scores) {
    double first=-__builtin_inf(), second=first;
    for(double x:scores) {
        if(!std::isfinite(x)) throw std::runtime_error("nonfinite D12 scores");
        if(x>first) { second=first; first=x; }
        else if(x>second) second=x;
    }
    double mass=0;
    for(double x:scores) mass+=std::exp(x-first);
    return -std::expm1(second-first)/mass;
}

struct Sharpen {
    double omega=-1, margin=-1, effective=0;
    bool verify=false;
    uint64_t gpu_checks=0, host_checks=0;
    double max_error=0;
    void set(double value) { omega=value; margin=-1; }

    int sample(Session& s,double temp,double p,int k,uint64_t seed,double min_p) {
        if(omega<0) return s.sample(temp,p,k,seed,min_p);
        const bool gpu=s.device_winner>=0;
        margin=gpu ? device_margin(s) : host_margin(s.scores);
        if(!(margin>=0 && margin<=1)) throw std::runtime_error("invalid D12 margin");
        effective=temp/(1+omega*(1-margin));
        if(temp && !effective) throw std::runtime_error("D12 temperature underflow");
        if(gpu && effective>0 && effective<std::numeric_limits<double>::min()) s.materialize();
        const int id=s.sample(effective,p,k,seed,min_p);
        if(verify) {
            // Gather after the real draw without invalidating the projection.
            // Session::sample may have populated only part of its host mirror.
            std::vector<float> dense(vocab);
            if(gpu) s.split->gather(dense.data());
            else dense=s.scores;
            for(float x:dense) if(!std::isfinite(x)) throw std::runtime_error("nonfinite D12 reference");
            auto top=std::max_element(dense.begin(),dense.end());
            double second=-__builtin_inf();
            long double sum=0;
            for(auto it=dense.begin();it!=dense.end();++it) {
                sum+=std::exp(double(*it)-*top);
                if(it!=top) second=std::max(second,double(*it));
            }
            const double ref=double((1-std::exp(second-*top))/sum);
            max_error=std::max(max_error,std::abs(margin-ref));
            const double ref_temp=temp/(1+omega*(1-ref));
            if(max_error>1e-10 || id!=sample_cpu(dense,effective,p,k,seed,min_p) ||
               (ref_temp!=effective && id!=sample_cpu(dense,ref_temp,p,k,seed,min_p)))
                throw std::runtime_error("D12 margin or full-score draw mismatch");
            if(gpu) ++gpu_checks; else ++host_checks;
        }
        return id;
    }
    ~Sharpen() {
        if(verify) std::cerr<<"D12_VERIFY gpu="<<gpu_checks<<" host="<<host_checks
                            <<" max_abs_margin_error="<<max_error<<'\n';
    }
};
} // namespace d12
