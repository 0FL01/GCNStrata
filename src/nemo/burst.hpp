#pragma once
#include <cstdlib>
#include <climits>
#include <stdexcept>
#include <vector>
#include "architecture.hpp"
#include "axle.hpp"
#include "axis.hpp"

inline constexpr char nemo_burst_key[]="NEMO_D19_BURST", nemo_burst_bad[]="invalid NEMO_D19_BURST";
inline constexpr char nemo_burst_path[]="NEMO_D19_BURST requires masked Helix (mi50 plan, Engram, MTP, split head, profile off)";
inline constexpr char nemo_burst_order[]="NEMO_D19_BURST: provisional draw outside Helix";

namespace nemo {
// NEMO_D19_BURST, default 0: contiguous stages, nothing here is used.
//   1: two visits per GPU, and alternates which cross all of them.
//   2: the same placement, alternates on the first visit only. Use it to
//      attribute the shorter lane offset and the complete alternates apart.
// Helix is bound by the distance between two lanes, not by GPU throughput: a
// contiguous B cannot enter GPU 0 before X has left a quarter of the model.
// With two visits it follows after an eighth, behind the same four GPUs.
inline int burst_mode() {
    static const int mode=[] {
        const char* p=std::getenv(nemo_burst_key);
        if (!p || !*p) return 0;
        const int v=int(*p)-48; // ASCII digit
        if (p[1] || v<0 || v>2) throw std::runtime_error(nemo_burst_bad);
        return v;
    }();
    return mode;
}
struct Visit { int device, first, last; }; // blocks [first,last)
inline std::vector<Visit> visits() {
    std::vector<Visit> v;
    if (burst_mode())
        for (int i=0;i<architecture::lap_visits;++i)
            v.push_back(Visit{i%4,architecture::laps[i],architecture::laps[i+1]});
    else
        for (int d=0;d<4;++d)
            v.push_back(Visit{d,architecture::cuts[d],architecture::cuts[d+1]});
    return v;
}
} // namespace nemo
