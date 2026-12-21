#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nemo {
// Only input IDs drive depth. EOS is pinned by metadata validation below.
struct ThinkTokens {
    int open=-1, close=-1, tools=-1;
    bool active(bool parent,int id) const {
        return id==open || (parent && id!=close && id!=tools && id!=2);
    }
};

// -1 outside THINK, 0 immediately after [THINK]. Count consumed content
// IDs only. A second opener restarts both this clock and the T2 segment.
inline int think_age(const ThinkTokens& ids,int age,int id) {
    if(id==ids.open) return 0;
    return ids.active(age>=0,id) ? age+1 : -1;
}

// Tekken reserves [0,1000) for specials (validated by Model). Do not
// authorize a learned close across a role, tool or other control boundary.
inline int ready_age(const ThinkTokens& ids,int age,int id) {
    if(id==ids.open) return 0;
    return age>=0 && id>=1000 ? age+1 : -1;
}
inline bool ready_point(int age) { return age>=48 && age%16==0; }

// Always pay for the selected features, even at zero margin or when the
// first vote fails. Mode 3 reads both calibrations, not a third visit.
template<class Read>
float ready_bonus(int mode,float threshold,float margin,Read read) {
    double score=read(mode==2 ? 2 : 1);
    if(mode==3) score=std::min(score,read(2));
    return score>=threshold ? margin : 0.f;
}
inline float ready_score(float raw,float peak,float bonus) {
    if(!bonus) return raw;
    const float score=peak+bonus;
    if(!std::isfinite(raw) || !std::isfinite(score) || raw>peak)
        throw std::runtime_error("invalid stop logits");
    return score;
}

// Bias the raw target, before temperature and truncation. Give the first
// 32 IDs a free pass and taper away when closing is implausible. No deadline,
// no floor on close probability and no change to other IDs or MTP proposals.
inline float brake_bonus(int age,float strength) {
    return strength*std::clamp((age-32)/160.f,0.f,1.f);
}
inline float brake_score(float raw,float peak,float bonus) {
    return raw+bonus*std::clamp((8.f-(peak-raw))/4.f,0.f,1.f);
}
} // namespace nemo
