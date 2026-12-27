#include <cassert>
#include <vector>
#include "../src/nemo/runtime/chain.hpp"

// Check every gate mask from every restart point. Followers rely on three
// facts: stages are queued once and in order, a stage is published only after
// its own fence, and an ungated successor is not queued until its producer
// has landed.
int main() {
    constexpr int count=4;
    for (int first=0;first<count;++first) for (int mask=0;mask<16;++mask) {
        auto gate=[&](int d) { return bool((mask>>d)&1); };
        std::vector<bool> queued(count), landed(count);
        for (int d=0;d<=first;++d) queued[d]=true;
        for (int d=0;d<first;++d) landed[d]=true;
        int published=first;
        relay_stages(first,count,gate,[&](int d) {
            assert(d>first && d<count && queued[d-1] && !queued[d]);
            assert(d<2 || landed[d-2]); // at most one stage ahead
            assert(landed[d-1]!=gate(d));
            queued[d]=true;
        },[&](int d) {
            assert(d==published && queued[d] && !landed[d]);
            assert(queued[d+1]==gate(d+1));
            landed[d]=true;
            ++published;
        });
        // The caller joins the last stage with the head.
        assert(published==count-1 && queued[count-1] && !landed[count-1]);
    }
    // A failed launch stops the chain before its producer is published.
    int settled=0, failed=-1;
    try {
        relay_stages(0,count,[](int) { return true; },[](int d) { if (d==2) throw d; },
                     [&](int) { ++settled; });
    } catch (int d) { failed=d; }
    assert(failed==2 && settled==1);
}
