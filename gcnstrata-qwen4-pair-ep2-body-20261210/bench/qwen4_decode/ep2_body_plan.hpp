#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::bench {

// CPU planning contract, not an admitted runtime or capacity allocation.
// Full native expert rows belong permanently to one member of a 20-layer pair.
struct Ep2BodyPlan {
    static constexpr int layers = 40;
    static constexpr int experts = 256;
    static constexpr int routes = 8;
    static constexpr int n = 2048;
    static constexpr int residual = 8192;
    static constexpr int inject = 4;
    static constexpr int ffn = 512;
    static constexpr int qsa_layers = 10;

    static constexpr int canonical_owner(int layer) { return layer / 10; }
    static constexpr int pair(int layer) { return layer / 20; }
    static constexpr int member(int layer, int local_rank) { return 2 * pair(layer) + local_rank; }
    static constexpr int expert_rank(int expert) { return expert & 1; }
    static constexpr int compact_expert(int expert) { return expert / 2; }
    static constexpr int original_expert(int rank, int compact) { return compact * 2 + rank; }
    static constexpr bool gdn(int layer) { return layer % 4 != 3; }

    static constexpr std::size_t pending_floats = residual + n + inject;
    static constexpr std::size_t full_gdn_state_bytes = 32 * 128 * 128 * 4 + 8192 * 3 * 4;

    enum class Exchange { ExactOwnedSlots, WeightedPartials, RowTp2Reference };

    struct Wire {
        int phases;
        std::size_t moe_bytes;
        std::size_t broadcast_bytes;
        constexpr std::size_t total_bytes() const { return moe_bytes + broadcast_bytes; }
    };

    // Aggregate remote payload bytes, each sender->receiver once. Neither local
    // stores nor protocol flags are included. No link-bandwidth assumption.
    static Wire wire(int t, Exchange exchange) {
        if (t < 1 || t > 8) throw std::invalid_argument("EP2 body plan requires 1 <= T <= 8");
        const auto tokens = static_cast<std::size_t>(t);
        // Seed and layer-1 PLE each have one peer consumer. Ten canonical QSA
        // owners return one full mixed output to their pair peer. Layer 19
        // sends the still-pending residual, BO and inject to BOTH next ranks.
        const auto broadcasts = tokens * (2 * residual * 4 + qsa_layers * n * 4 + 2 * pending_floats * 4);
        const auto phases = layers + qsa_layers + 3;
        if (exchange == Exchange::ExactOwnedSlots)
            return {phases, tokens * layers * routes * n * 4, broadcasts};
        if (exchange == Exchange::WeightedPartials)
            return {phases, tokens * layers * 2 * n * 4, broadcasts};
        // Replicated body with output-row TP still exchanges routed whole Q8_1
        // blocks after GU, then the two output halves after canonical combine.
        return {phases + layers, tokens * layers * (routes * (ffn / 32) * 36 + n * 4), broadcasts};
    }

    static constexpr std::array<int, 4> foreign_gdn_layers = {7, 8, 7, 8};
    static constexpr std::size_t foreign_state_import_bytes = 30 * full_gdn_state_bytes;
};

static_assert(Ep2BodyPlan::pending_floats * 4 == 40976);
static_assert(Ep2BodyPlan::full_gdn_state_bytes == 2195456);
static_assert(Ep2BodyPlan::foreign_state_import_bytes == 65863680);

} // namespace strata::bench
