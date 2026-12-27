#pragma once
#include <atomic>
// NEMO_D19_FAST. The next draw needs only the verified chain, yet a cycle used
// to end with host fences on both speculative lanes. Let C's stage 0 trail
// into the next cycle instead: its stream already orders it before anything
// that could reuse its banks. On a hit its consumer waits for the landing; on
// a miss the blocks that are not queued yet are never issued.
namespace trail {
enum Order { Run, Hurry, Drop };
// Blocks queued before the oldest of them has to finish. A block takes about
// 160 us and its launches under 60: the lane stays fed, little is sunk.
constexpr int lead=2;
// Called before issuing block k. Returns false to abandon the pass at this
// boundary. An order never goes back to Run within a pass, so the marks may
// stop with the first other order.
template<class Read,class Mark,class Reached,class Idle>
bool pace(int k,Read order,Mark mark,Reached reached,Idle idle) {
    if (k && order()==Run) mark(k-1);
    for (;;) {
        const int now=order();
        if (now==Drop) return false;
        if (now==Hurry || k<lead || reached(k-lead)) return true;
        idle();
    }
}
} // namespace trail
