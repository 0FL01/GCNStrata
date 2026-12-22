#pragma once
// Host only, no HIP: also compiled by tests/nemo_exposure.cpp.
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace nemo {

// Only input IDs drive depth. EOS is pinned by Model's metadata validation.
struct ThinkTokens {
    // The ramp starts after `hold` IDs and reaches full strength at `full`.
    static constexpr int hold=64, full=192;
    int open=-1, close=-1, tools=-1;
    // One-based age includes the opening ID. Reopening restarts the ramp.
    int age(int parent,int id) const {
        return id==open ? 1 : active(parent!=0,id) ? parent+1 : 0;
    }
    bool active(bool parent,int id) const {
        return id==open || (parent && id!=close && id!=tools && id!=2);
    }
};

// Optional accounting of rows executed for one request. `applied` holds the
// ramp age of the last block-12 dispatch at each position (zero: no steering),
// so a rejected draft is overwritten by its replacement. The committed IDs
// give an independent expectation; reused rows are not executed or counted.
struct Exposure {
    struct Rows { int think=0, steered=0, full=0; } input, output;
    int mismatched=0;
};
inline Exposure measure_exposure(const ThinkTokens& ids,const std::vector<int>& tokens,
                                 const std::vector<int>& applied,int reused,int prompt) {
    if(reused<0 || reused>prompt || size_t(prompt)>tokens.size() || tokens.size()>applied.size())
        throw std::runtime_error("invalid exposure range");
    Exposure out;
    int age=0;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        if(i<reused) continue;
        auto& rows=i<prompt ? out.input : out.output;
        rows.think+=age>0;
        rows.steered+=applied[i]>0;
        rows.full+=applied[i]>=ThinkTokens::full;
        out.mismatched+=applied[i]!=(age>ThinkTokens::hold ? age : 0);
    }
    return out;
}

} // namespace nemo
