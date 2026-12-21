#pragma once
#include <sstream>
#include <string>
#include <cmath>
#include <stdexcept>

namespace nemo {
// Special IDs come from the loaded tokenizer, never prompt text.
struct ThinkTokens {
    int open=-1, close=-1, tools=-1;
};

// Tekken reserves [0,1000) for specials (validated by Model). Do not
// authorize a forecast close across a role, tool or other control boundary.
inline int ready_age(const ThinkTokens& ids,int age,int id) {
    if(id==ids.open) return 0;
    return age>=0 && id>=1000 ? age+1 : -1;
}
inline bool ready_point(int age) { return age>=48 && age%16==0; }

struct Forecast { int id; float gap; };
struct ForecastPolicy {
    int visits=0;
    float threshold=0, margin=0;
    explicit ForecastPolicy(const std::string& name="off") {
        if(name=="off") return;
        std::istringstream in(name);
        char a,b,c;
        int block,end;
        std::string suffix;
        if(!(in>>block>>a>>end>>b>>visits>>c>>threshold) || block!=43 || end!=43 ||
           a!=':' || b!=':' || c!=':' || in.get()!=':' || !(in>>margin>>suffix) ||
           suffix!=":forecast" || !(in>>std::ws).eof() || (visits!=1 && visits!=2) ||
           !(threshold==-1 || (threshold>=0 && std::isfinite(threshold))) || !(margin>=0 && margin<=4))
            throw std::runtime_error("expected 43:43:visits(1..2):gap:margin:forecast");
    }
    template<class Read> bool confident(Read read) const {
        auto valid=[&](Forecast f) {
            if(!std::isfinite(f.gap) || f.gap<0) throw std::runtime_error("invalid forecast gap");
            return f.gap>=threshold;
        };
        const auto first=read(1);
        bool pass=valid(first);
        if(visits==2) {
            const auto second=read(2); // even on T1 failure or cost-only
            pass=valid(second) && pass && first.id==second.id;
        }
        return pass;
    }
};
inline float ready_score(float raw,float peak,float bonus) {
    if(!bonus) return raw;
    const float score=peak+bonus;
    if(!std::isfinite(raw) || !std::isfinite(score) || raw>peak)
        throw std::runtime_error("invalid stop logits");
    return score;
}

} // namespace nemo
