#pragma once
// Included inside nemo. D12 sampling policy lives only in the command loop,
// never in a checkpoint, target score buffer, or speculative proposal.
namespace d12 {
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
    void set(Session& s,double value) {
        omega=value;
        margin=-1;
        s.split->margin_host=value<0 ? nullptr :
            reinterpret_cast<top_detail::Best*>(s.cdf_host)+topk_detail::candidates;
    }

    int sample(Session& s,double temp,double p,int k,uint64_t seed,double min_p) {
        if(omega<0) return s.sample(temp,p,k,seed,min_p);
        // Y may have just been enabled on a projection made while off.
        // Do not overwrite its ranked host shortlist on a late measurement.
        if(s.device_winner>=0 && s.split->margin<0) {
            int winner=s.split->measure<2>(nullptr);
            if(winner<0) s.materialize(); // subnormals: dense CPU path
            else if(winner!=s.device_winner) throw std::runtime_error("D12 winner mismatch");
        }
        const bool gpu=s.device_winner>=0;
        margin=gpu ? s.split->margin : host_margin(s.scores);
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
