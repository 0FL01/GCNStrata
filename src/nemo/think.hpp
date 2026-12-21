#pragma once
#include <algorithm>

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
} // namespace nemo
