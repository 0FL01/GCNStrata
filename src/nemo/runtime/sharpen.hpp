#pragma once
// Included inside nemo. D12 sampling policy lives only in the command loop,
// never in a checkpoint, target score buffer, or speculative proposal.
namespace d12 {
// Host-only tips (prefill, checkpoints). No dependence on device_winner.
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
    double omega=-1;
    void set(Session& s,double value) {
        omega=value;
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
        const double margin=gpu ? s.split->margin : host_margin(s.scores);
        if(!(margin>=0 && margin<=1)) throw std::runtime_error("invalid D12 margin");
        const double effective=temp/(1+omega*(1-margin));
        if(temp && !effective) throw std::runtime_error("D12 temperature underflow");
        if(gpu && effective>0 && effective<std::numeric_limits<double>::min()) s.materialize();
        return s.sample(effective,p,k,seed,min_p);
    }
};
} // namespace d12
