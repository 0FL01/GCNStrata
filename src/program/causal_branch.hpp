#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::program {
// k includes the current pending token. The predicted next pending token is
// NOT encoded as context: it is the anchor of the private ask at p+k.
struct CausalBranch {
    int k=0, anchor=-1;
    double joint=0;
    bool matches(int raw, int kept, int pending, int B, bool contiguous) const {
        return k>0 && raw==k && kept==k && anchor==pending && B==8 && contiguous;
    }
};

// Only search earlier committed text. T8 has no eighth unary; use the most
// recent longest suffix with an observed follower, or omit this branch.
inline int causal_suffix(const std::vector<int32_t>& history, const int32_t* window) {
    int longest=2, token=-1;
    for (size_t end=history.size(); end>3 && longest<8;) {
        --end;
        int n=0;
        while (n<8 && size_t(n)<end && history[end-1-n]==window[7-n]) ++n;
        if (n>longest) { longest=n; token=history[end]; }
    }
    return token;
}

// Prior B8 ask, never target logits. A refusal at step k means the pending
// token cannot equal window[k]. Full acceptance does not have this exclusion.
template<class Result>
CausalBranch causal_branch(const Result& r, const std::vector<int32_t>& history,
                           const int32_t* window, int T) {
    if (r.steps!=7 || T<1 || T>8) return {};
    CausalBranch best;
    double prefix=1;
    for (int k=1; k<=std::min(T,7); ++k) {
        if (k<T && r.tokens[k-1]!=window[k]) return {};
        const auto* u=r.unary.data()+16*(k-1);
        const auto* ids=r.top_ids.data()+16*(k-1);
        const float peak=*std::max_element(u,u+16);
        double z=0, selected=0, bonus=0;
        int candidate=-1;
        for (int i=0; i<16; ++i) {
            if (!std::isfinite(u[i]) || ids[i]<0 || ids[i]>=248320) return {};
            const double w=std::exp(double(u[i])-peak);
            z+=w;
            if (k<T && ids[i]==window[k]) selected=w;
            else if (w>bonus) { bonus=w; candidate=ids[i]; }
        }
        const double joint=prefix*bonus/z;
        if (joint>best.joint) best={k,candidate,joint};
        if (k<T) prefix*=selected/z;
    }
    if (T==8 && prefix>best.joint) {
        const int token=causal_suffix(history,window);
        if (token>=0 && token<248320) best={8,token,prefix};
    }
    return best;
}
} // namespace strata::program
