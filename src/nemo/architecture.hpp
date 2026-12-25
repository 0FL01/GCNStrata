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
// The second pass makes stage three the limiting lane. Move three
// blocks to the speculative prefix on GPU2, not across the PCIe link.
#ifdef NEMO_HYPERLOOP
inline constexpr int pipe_tail=2;
#else
inline constexpr int pipe_tail=5;
#endif
inline constexpr int split2=cuts[3]-cuts[2]-pipe_tail;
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
} // namespace nemo::architecture
