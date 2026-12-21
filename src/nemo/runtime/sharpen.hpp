#pragma once
// Included inside nemo. D12 sampling policy lives only in the command loop,
// never in a checkpoint, target score buffer, or speculative proposal.
namespace d12 {
// Only for special tiles (including subnormals), regardless of ownership.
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
        // A restored checkpoint owns host logits. Recreate the projection
        // *scores*, not hidden state, and use the exact same tiled reduction
        // as a live draw. Serial CPU mass can round across a top-p boundary.
        // Never consult a stale shortlist or change draft buffers.
        if(s.device_winner<0) {
            auto& head=*s.split;
            head.ranked=false;
            head.margin=-1;
            head.draw.base=0; // re-uploaded scores have no summary
            for(int d=0;d<4;++d) {
                HIP_OK(hipSetDevice(d));
                auto& part=head.part[d];
                HIP_OK(hipMemcpyAsync(part.scores,s.scores.data()+d*head.rows,head.rows*sizeof(float),
                                      hipMemcpyHostToDevice,part.stream));
            }
            // measure synchronizes all four streams before scores may change.
            s.device_winner=head.measure<2>(nullptr);
        } else if(s.split->margin<0) {
            // Y was just enabled. Preserve the existing ranked shortlist.
            int winner=s.split->measure<2>(nullptr);
            if(winner<0) s.materialize();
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
