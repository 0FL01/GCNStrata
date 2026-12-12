// c++ -std=c++17 -Isrc/program bench/qwen4_decode/test_causal_branch.cpp
#include "causal_branch.hpp"
#include <array>
#include <cassert>
#include <limits>

struct Prior {
    int steps=7;
    std::array<int,7> tokens{};
    std::array<float,112> unary{};
    std::array<int,112> top_ids{};
};
int main() {
    using strata::program::causal_branch;
    const int32_t w[]={501,1,2,3,4,5,6,7};
    const std::vector<int32_t> history{11,5,6,7,111,12,5,6,7,222};
    Prior r;
    for (int i=0; i<7; ++i) {
        r.tokens[i]=w[i+1];
        for (int j=0; j<16; ++j) r.top_ids[16*i+j]=i+1+j*10;
        r.unary[16*i]=15;
    }
    for (int t=1; t<=7; ++t) {
        auto b=causal_branch(r,history,w,t);
        assert(b.k==t && b.anchor==w[t] && b.joint>.99);
        assert(b.matches(t,t,w[t],8,true));
        assert(!b.matches(t,t-1,w[t],8,true)); // bounded STOP
        assert(!b.matches(t+1,t,w[t],8,true));
        assert(!b.matches(t,t,0,8,true));
        assert(!b.matches(t,t,w[t],7,true));
        assert(!b.matches(t,t,w[t],8,false)); // context discontinuity
    }
    auto suffix=causal_branch(r,history,w,8);
    assert(suffix.k==8 && suffix.anchor==222);
    assert(causal_branch(r,{},w,8).k!=8);
    r.unary[33]=17;
    auto rejection=causal_branch(r,history,w,6);
    assert(rejection.k==3 && rejection.anchor==13 && rejection.joint>.8);
    r.unary[33]=14.9f; // rejected token excluded even when it is top-1
    r.unary[48]=0;
    assert(causal_branch(r,history,w,6).anchor==13);
    r.unary[33]=std::numeric_limits<float>::quiet_NaN();
    assert(!causal_branch(r,history,w,6).k);
    r.steps=6;
    assert(!causal_branch(r,history,w,2).k);
}
