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

// Only the next prediction after [TOOL_CALLS], or after [ARGS] and up
// to eight ordinary IDs. Reconstruct from the committed tail after rewind.
struct ActionPolicy {
    bool enabled=false;
    float gain=0;
    explicit ActionPolicy(const std::string& name) {
        if(name.compare(0,7,"action:")!=0) return;
        std::istringstream in(name.substr(7));
        if(!(in>>gain) || !(in>>std::ws).eof() || !std::isfinite(gain) || std::abs(gain)>1)
            throw std::runtime_error("expected action:gain[-1,1]");
        enabled=true;
    }
    bool active(const int* tokens,int n,int tools,int args) const {
        if(!enabled || !n) return false;
        if(tokens[n-1]==tools) return true;
        for(int i=n-1;i>=0 && i>=n-9;--i) {
            // GGUF metadata pins the first 1000 IDs to Tekken controls.
            if(tokens[i]<1000) return tokens[i]==args;
        }
        return false;
    }
};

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
           !std::isfinite(bias) || !std::isfinite(mix) || std::abs(bias)>4 || std::abs(mix)>1)
            throw std::runtime_error("expected exit:bias[-4,4]:mix[-1,1]");
        enabled=true;
    }
    bool probe(int age,int winner,int close) const { return enabled && age>=32 && winner!=close; }
    bool near(float raw,float peak) const { return peak-raw<=6.f; }
    float correct(float raw,float second) const {
        return raw+std::clamp(bias+mix*(second-raw),-4.f,4.f);
    }
};
} // namespace nemo
