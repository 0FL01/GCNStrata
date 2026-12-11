#include "collective_window_plan.hpp"
#include <cstdio>
#include <stdexcept>
#include <vector>
namespace W = collective_window;
void need(bool x, const char* text) { if (!x) throw std::runtime_error(text); }
int main() { try {
    uint64_t compared_words = 0;
    for (int ranks : {4, 2}) for (int T = 1; T <= 8; ++T) {
        const auto plan = W::make_plan(ranks, T);
        const auto c = W::census(plan);
        need(plan.phases.size() == size_t(ranks == 4 ? 352 : 353), "phase count");
        need(c.gathers == 340 && c.broadcasts == (ranks == 4 ? 12 : 13), "phase kinds");
        int bridge = 0, qsa = 0, ple = 0, previous_layer = -1;
        for (const auto& p : plan.phases) {
            need(p.layer >= previous_layer, "layer order"); previous_layer = p.layer;
            std::vector<unsigned char> writes(p.full_words(), 0);
            for (int rank = 0; rank < 4; ++rank) if (p.producer(rank)) {
                for (int i = 0; i < p.local_words(); ++i) {
                    const int at = W::destination_offset(p, rank, i), src = W::source_offset(p, rank, i);
                    need(at >= 0 && at < p.full_words() && src >= 0 && src < p.full_words(), "word bounds");
                    need(++writes[at] == 1, "single writer per destination word"); ++compared_words;
                }
            }
            for (auto n : writes) need(n == 1, "complete destination coverage");
            if (p.kind == W::Kind::Broadcast && p.columns == 10244) {
                ++bridge; need(ranks == 2 && p.layer == 20 && p.owner == 1 && p.first == 2, "cross pair carry");
                need(!p.consumer(1) && p.consumer(2) && p.consumer(3), "handoff masks");
            }
            if (p.kind == W::Kind::Broadcast && p.columns == 2048) {
                ++qsa; need(p.layer % 4 == 3 && p.owner == p.layer / 10 && p.consumer(p.owner), "QSA owner");
            }
            if (p.kind == W::Kind::Broadcast && p.layer == 1 && p.columns == 8192) ++ple;
        }
        need(qsa == 10 && ple == 1 && bridge == (ranks == 2), "island count");
        need(c.remote_write_bytes == uint64_t(T) * (ranks == 4 ? 5411328 : 1885728), "source-bound wire census");
        int nodes = 0; for (int x : c.nodes) nodes += x;
        need(nodes == (ranks == 4 ? 5560 : 2798), "node census");
        std::printf("{\"ranks_per_pair\":%d,\"T\":%d,\"phases\":%zu,\"remote_write_bytes\":%llu,\"cached_receive_bytes\":%llu,\"nodes\":[%d,%d,%d,%d]}\n",
                    ranks, T, plan.phases.size(), (unsigned long long)c.remote_write_bytes,
                    (unsigned long long)c.cached_receive_bytes, c.nodes[0], c.nodes[1], c.nodes[2], c.nodes[3]);
    }
    for (auto invalid : {std::array<int,2>{1,2}, {3,4}, {4,0}, {2,9}}) {
        bool rejected = false; try { (void)W::make_plan(invalid[0],invalid[1]); } catch (const std::invalid_argument&) { rejected = true; }
        need(rejected, "invalid plan admitted");
    }
    std::printf("{\"status\":\"CPU_PLAN_PASS\",\"plans\":16,\"single_writer_words\":%llu,\"GPU_execution\":false}\n", (unsigned long long)compared_words);
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"plan oracle failed: %s\n",e.what());return 1; } }
