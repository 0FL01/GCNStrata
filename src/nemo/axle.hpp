#pragma once
#include <climits>
#include <cstdlib>
#include <stdexcept>

inline constexpr char nemo_axle_key[]="NEMO_D19_AXLE", nemo_axle_bad[]="invalid NEMO_D19_AXLE";
inline constexpr char nemo_axle_path[]="NEMO_D19_AXLE requires NEMO_D19_BURST", nemo_axle_bids[]="Axle bids";
inline constexpr char nemo_axle_head[]="helix axle=", nemo_axle_parked[]=" parked_updates=", nemo_axle_gpu[]="axle gpu=";
inline constexpr char nemo_axle_blocks[]=" blocks=", nemo_axle_held[]=" holds:ms=", nemo_axle_gated[]=" gated=";
inline constexpr char nemo_axle_promoted[]=" taken:resumed=", nemo_axle_behind[]=" queued_at_entry=";

// NEMO_D19_AXLE, default 0, requires NEMO_D19_BURST. One thread issues every
// block of both visits of a GPU. Host-only policy: no HIP, no clock, no
// learned state, so a decision is a function of queue contents alone.
//   1: block scheduling, resumable alternates, reservations.
//   2: the same without reservations, to attribute them.
//   3: reserve short queues for the current draw and high-confidence B.
//      A strong B may occupy the head window, but never blocks an earlier
//      ready token. This changes neither the ballots nor their lifetime.
namespace nemo::axle {
inline int mode() {
    static const int value=[] {
        const char* p=std::getenv(nemo_axle_key);
        if (!p || !*p) return 0;
        const int v=int(*p)-48; // ASCII digit
        if (p[1] || v<0 || v>3) throw std::runtime_error(nemo_axle_bad);
        return v;
    }();
    return value;
}
inline constexpr int far=INT_MAX;
// Blocks on the queue: one running, one to hide the host. The drawn token
// cannot be cut short by a draft verdict and may hide a slower host.
inline constexpr int depth=2, drawn_depth=3;
// Order of an alternate among the proposals 2*pos of a lineage.
//   revised:   the MTP preferred it once it saw the real row. Before its rival.
//   contested: draft gap below one. Behind its rival, before the child of that.
//   reserve:   otherwise. Behind that child, before the third lane.
enum Bias { revised=-1, contested=1, reserve=3 };
inline Bias appraise(bool revision,float gap) {
    return revision ? revised : gap<1.f ? contested : reserve;
}
struct Bid {
    long rank;   // lower first
    int gap;     // blocks still to retire elsewhere before it can run; 0 = here
    bool drawn;  // the drawn token
    bool gate;   // the event of its producer may be queued on this GPU
};
// The bid to serve with `queued` blocks outstanding on this GPU, or -1.
// room: outstanding blocks, including a new one, which the head tolerates.
//
// Callers list an absent bid only when all its remaining producer work is
// already on a GPU, so its arrival cannot stall and neither can this wait.
// A block is not preemptible. In front of the drawn token never start one
// which could end after it lands; between two proposals break even.
// Once nothing else may start, the gate of the drawn token parks no one.
inline int pick(const Bid* bids,int n,int queued,int room,bool reserving) {
    bool seen[8]={};
    if (n>8) throw std::logic_error(nemo_axle_bids);
    int slack=far, park=-1;
    for (int turn=0;turn<n;++turn) {
        int i=-1;
        for (int j=0;j<n;++j) if (!seen[j] && (i<0 || bids[j].rank<bids[i].rank)) i=j;
        seen[i]=true;
        const Bid& b=bids[i];
        if (b.gap) {
            if (b.drawn && b.gate && b.gap<=queued+1 && queued<drawn_depth) park=i;
            if (reserving && b.gap-int(b.drawn)<slack) slack=b.gap-int(b.drawn);
            continue;
        }
        if (reserving && !b.drawn && room<slack) slack=room;
        if (queued<(b.drawn ? drawn_depth : depth) && queued<slack) return i;
        break; // a later bid never overtakes a held one
    }
    return park;
}
} // namespace nemo::axle
