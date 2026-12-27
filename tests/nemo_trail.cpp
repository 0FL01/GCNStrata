#include <cassert>
#include "../src/nemo/runtime/trail.hpp"

// Drive one pass of count blocks. The GPU finishes one queued block per idle
// poll. The order becomes final after a number of observations by the issuing
// thread. Marks are a ring of trail::lead events, as on the device.
struct Pass {
    static constexpr int count=12;
    int issued=0, finished=0, polls=0, deepest=0;
    bool complete=false;
    Pass(int change,int final_order) {
        int ring[trail::lead];
        for (int& r:ring) r=-1;
        auto order=[&] { return polls++<change ? int(trail::Run) : final_order; };
        auto mark=[&](int j) {
            assert(j==issued-1); // the block just queued, once
            assert(ring[j%trail::lead]<j);
            ring[j%trail::lead]=j;
        };
        auto reached=[&](int j) {
            assert(ring[j%trail::lead]==j); // not overwritten before its reader
            return j<finished;
        };
        auto idle=[&] {
            assert(finished<issued); // a wait must always be able to end
            ++finished;
        };
        for (int k=0;k<count;++k) {
            if (!trail::pace(k,order,mark,reached,idle)) return;
            ++issued;
            if (deepest<issued-finished) deepest=issued-finished;
        }
        complete=true;
    }
};

int main() {
    // Undisturbed: every block is issued, never more than lead unfinished.
    Pass whole(1<<30,trail::Run);
    assert(whole.complete && whole.issued==Pass::count && whole.deepest==trail::lead);
    // Hurry, whenever it is seen, still issues everything and waits no longer.
    // Drop stops between blocks with at most lead of them left to drain, or
    // came too late and the pass is whole: never a silent partial pass.
    bool none=false, all=false;
    for (int at=0;at<whole.polls+1;++at) {
        Pass hurry(at,trail::Hurry);
        assert(hurry.complete && hurry.issued==Pass::count);
        assert(!(whole.finished<hurry.finished));
        Pass drop(at,trail::Drop);
        assert(drop.complete==(drop.issued==Pass::count));
        assert(!(trail::lead<drop.issued-drop.finished));
        if (drop.issued==0) none=true;
        if (drop.complete) all=true;
    }
    assert(none && all);
}
