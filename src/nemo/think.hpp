#pragma once
#include <algorithm>
#include <cmath>
#include <sstream>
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

// Bias the raw target, before temperature and truncation. Give the first
// 32 IDs a free pass and taper away when closing is implausible. No deadline,
// no floor on close probability and no change to other IDs or MTP proposals.
inline float brake_bonus(int age,float strength) {
    return strength*std::clamp((age-32)/160.f,0.f,1.f);
}
inline float brake_score(float raw,float peak,float bonus) {
    return raw+bonus*std::clamp((8.f-(peak-raw))/4.f,0.f,1.f);
}

// Standalone final-head recipe, never stacked on recurrent mixer visits.
// A natural greedy close is already decided. Do not touch it or pay for
// another pass. Both arms use the same raw, pre-temperature gate.
struct ExitPolicy {
    bool enabled=false;
    float bias=0, mix=0;
    explicit ExitPolicy(const std::string& name) {
        if(name.compare(0,5,"exit:")!=0) return;
        std::istringstream in(name.substr(5));
        char sep;
        if(!(in>>bias>>sep>>mix) || sep!=':' || !(in>>std::ws).eof() ||
           !std::isfinite(bias) || !std::isfinite(mix) || std::abs(bias)>4 || (std::abs(mix)>1 && mix!=2))
            throw std::runtime_error("expected exit:bias[-4,4]:mix[-1,1] or 2 (cost control)");
        enabled=true;
    }
    // Tekken reserves [0,1000) for controls. Leave any control winner alone.
    bool probe(int age,int winner) const { return enabled && age>=48 && winner>=1000; }
    bool near(float raw,float peak) const { return peak-raw<=12.f; }
    float correct(float raw,float peak,float margin) const {
        if(mix==2) return raw+bias; // pay for T2, ignore its vote
        const float vote=margin-(raw-peak);
        return raw+std::clamp(bias+mix*vote,-4.f,4.f);
    }
};
} // namespace nemo
