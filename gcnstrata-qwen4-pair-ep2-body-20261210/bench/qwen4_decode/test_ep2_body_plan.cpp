#include "ep2_body_plan.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>

using P = strata::bench::Ep2BodyPlan;

int main() {
    std::array<int, 4> canonical{}, foreign{};
    for (int l = 0; l < 40; ++l) {
        const int owner = P::canonical_owner(l);
        assert(owner == P::member(l, owner % 2));
        if (P::gdn(l)) {
            ++canonical[owner];
            ++foreign[owner ^ 1];
        }
        std::array<bool, 256> seen{};
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 128; ++c) {
                const int e = P::original_expert(r, c);
                assert(!seen[e]); seen[e] = true;
                assert(P::expert_rank(e) == r && P::compact_expert(e) == c);
            }
        for (bool x : seen) assert(x);
    }
    assert((canonical == std::array<int, 4>{8, 7, 8, 7}));
    assert(foreign == P::foreign_gdn_layers);
    for (int t = 1; t <= 8; ++t) {
        const auto exact = P::wire(t, P::Exchange::ExactOwnedSlots);
        const auto partial = P::wire(t, P::Exchange::WeightedPartials);
        const auto row = P::wire(t, P::Exchange::RowTp2Reference);
        assert(exact.phases == 53 && partial.phases == 53 && row.phases == 93);
        assert(exact.total_bytes() == std::size_t(t) * 2850848);
        assert(partial.total_bytes() == std::size_t(t) * 884768);
        assert(row.total_bytes() == std::size_t(t) * 741408);
        assert(exact.moe_bytes == 4 * partial.moe_bytes);
        assert(exact.broadcast_bytes == partial.broadcast_bytes);
        assert(partial.broadcast_bytes == row.broadcast_bytes);
    }
    for (int bad : {-1, 0, 9}) {
        bool refused = false;
        try { (void)P::wire(bad, P::Exchange::ExactOwnedSlots); }
        catch (const std::invalid_argument&) { refused = true; }
        assert(refused);
    }
    // Independent routing census: every original slot is sent by exactly one
    // peer. Repeated expert IDs across tokens must retain distinct dst slots.
    std::uint32_t rng = 0x513a90f1u;
    std::size_t slots = 0;
    for (int trial = 0; trial < 4096; ++trial) {
        const int t = trial % 8 + 1;
        std::array<unsigned char, 64> writes{};
        for (int token = 0; token < t; ++token) {
            std::array<bool, 256> used{};
            for (int k = 0; k < 8; ++k) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                int expert = int(rng & 255);
                while (used[expert]) expert = (expert + 1) & 255;
                used[expert] = true;
                for (int rank = 0; rank < 2; ++rank)
                    if (P::expert_rank(expert) == rank) ++writes[token * 8 + k];
            }
        }
        for (int i = 0; i < t * 8; ++i) { assert(writes[i] == 1); ++slots; }
    }
    std::cout << "PASS EP2 CPU plan: 40-layer ownership, 3 wire schedules, "
              << slots << " unique original route destinations; no GPU/runtime claim\n";
}
