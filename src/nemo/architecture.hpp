#pragma once
#include <array>
#include <string_view>

namespace nemo::architecture {
// E attaches an intact expert bank to the preceding mixer. Standalone
// dense FFNs account for the longer outer stages. Model independently
// checks the literal metadata and all tensors against the same pattern.
inline constexpr std::string_view pattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
inline constexpr std::array<int,5> cuts{0,12,22,32,44};
inline constexpr int pipe_tail=5, split2=cuts[3]-cuts[2]-pipe_tail;
static_assert(split2>0 && pipe_tail>0);
enum class Mixer { Dense, GDP, DSA };
struct BlockSpec { Mixer mixer; bool moe; int device; };
struct Topology {
    std::array<BlockSpec,cuts.back()> blocks{};
    int histories=0, kv_pairs=0;
    constexpr Topology() {
        int n=0, d=0;
        for (size_t i=0; i<pattern.size(); ++i) {
            if (n==cuts[d+1]) ++d;
            const auto c=pattern[i];
            if (c!='-' && c!='*' && c!='M') throw "invalid mixer";
            bool moe=i+1<pattern.size() && pattern[i+1]=='E';
            if (moe) ++i;
            if ((c=='-' && moe) || (c=='*' && !moe)) throw "invalid expert placement";
            blocks[n++]={c=='-'?Mixer::Dense:c=='*'?Mixer::DSA:Mixer::GDP,moe,d};
            histories+=c=='M'; kv_pairs+=c=='*';
        }
        if (n!=cuts.back()) throw "block count";
    }
};
inline constexpr Topology graph{};
static_assert(graph.histories==32 && graph.kv_pairs==8);

// NEMO_D19_BURST: every GPU is visited twice, visit v on GPU v%4. Each visit
// holds one DSA layer. All four GPUs keep exactly the block census of cuts,
// so weights, KV and GDP banks need no more HBM than the contiguous stages.
inline constexpr int lap_visits=8;
inline constexpr std::array<int,lap_visits+1> laps{0,7,12,17,22,27,32,37,44};
constexpr bool same_census() {
    for (int d=0; d<4; ++d) {
        int dense=0, dsa=0, gdp=0, experts=0;
        for (int i=0; i<cuts.back(); ++i) {
            const auto& b=graph.blocks[i];
            int v=0;
            while (i>=laps[v+1]) ++v;
            const int delta=int(v%4==d)-int(b.device==d);
            if (b.mixer==Mixer::Dense) dense+=delta;
            else if (b.mixer==Mixer::DSA) dsa+=delta;
            else gdp+=delta;
            if (b.moe) experts+=delta;
        }
        if (dense || dsa || gdp || experts) return false;
    }
    return true;
}
static_assert(laps.back()==cuts.back() && same_census());
static_assert(laps[lap_visits-1]<=38); // Hyperloop Lite runs 38..43 as one unit
} // namespace nemo::architecture
