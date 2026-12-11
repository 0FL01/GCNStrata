#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace collective_window {
enum class Kind { Columns, GdnQ81, LinearQ81, Broadcast };
struct Phase {
    Kind kind;
    int layer, columns, rows, first, ranks, owner;
    int full_words() const {
        return rows * (kind == Kind::GdnQ81 || kind == Kind::LinearQ81 ? columns / 32 * 9 : columns);
    }
    bool consumer(int rank) const { return rank >= first && rank < first + ranks; }
    bool producer(int rank) const { return kind == Kind::Broadcast ? rank == owner : consumer(rank); }
    int local_words() const { return kind == Kind::Broadcast ? full_words() : full_words() / ranks; }
};
struct Plan {
    int ranks, width;
    std::vector<Phase> phases;
};
inline Plan make_plan(int ranks, int width) {
    if ((ranks != 2 && ranks != 4) || width < 1 || width > 8)
        throw std::invalid_argument("only TP4 or two sequential TP2 pairs, T1..8");
    Plan p{ranks, width, {}};
    auto add = [&](Kind kind, int layer, int columns, int rows, int first, int owner = -1) {
        p.phases.push_back({kind, layer, columns, rows, first, ranks, owner});
    };
    add(Kind::Broadcast, -1, 8192, width, 0, 0); // Full40 initial residual seed.
    for (int layer = 0; layer < 40; ++layer) {
        const int first = ranks == 4 ? 0 : (layer / 20) * 2;
        // Proposed PP2 boundary: residual + pending BO + four injection values.
        // This is a declared transport contract, not an implemented model path.
        if (ranks == 2 && layer == 20)
            add(Kind::Broadcast, layer, 8192 + 2048 + 4, width, 2, 1);
        if (layer == 1) add(Kind::Broadcast, layer, 8192, width, first, 0); // PLE island.
        add(Kind::Columns, layer, 256, width, first);
        add(Kind::Columns, layer, 2048, width, first);
        if (layer % 4 == 3) {
            add(Kind::Broadcast, layer, 2048, width, first, layer / 10); // QSA owner island.
        } else {
            add(Kind::GdnQ81, layer, 4096, width, first);
            add(Kind::Columns, layer, 2048, width, first);
        }
        add(Kind::Columns, layer, 256, width, first);
        add(Kind::Columns, layer, 2048, width, first);
        add(Kind::LinearQ81, layer, 512, width * 8, first); // Eight routed slots.
        add(Kind::LinearQ81, layer, 512, width, first);     // Shared expert.
        add(Kind::Columns, layer, 2048, width, first);
    }
    return p;
}
// CPU oracle only. The device implementation spells these layouts separately.
inline int destination_offset(const Phase& p, int rank, int i) {
    const int local_rank = rank - p.first;
    if (p.kind == Kind::Broadcast) return i;
    if (p.kind == Kind::Columns) {
        const int count = p.columns / p.ranks;
        return (i / count) * p.columns + local_rank * count + i % count;
    }
    if (p.kind == Kind::LinearQ81) {
        const int local = 144 / p.ranks;
        return (i / local) * 144 + local_rank * local + i % local;
    }
    const int local = 1152 / p.ranks, block = (i % local) / 9;
    const int local_head = block / 4, key_heads = 16 / p.ranks;
    const int global_head = local_rank * key_heads + local_head % key_heads + (local_head / key_heads) * 16;
    return (i / local) * 1152 + (global_head * 4 + block % 4) * 9 + i % 9;
}
inline int source_offset(const Phase& p, int rank, int i) {
    return p.kind == Kind::Columns ? destination_offset(p, rank, i) : i;
}
struct Census {
    int gathers = 0, broadcasts = 0;
    uint64_t remote_write_bytes = 0, all_write_bytes = 0, cached_receive_bytes = 0;
    std::array<int, 4> nodes{};
};
inline Census census(const Plan& plan) {
    Census c;
    for (const Phase& p : plan.phases) {
        p.kind == Kind::Broadcast ? ++c.broadcasts : ++c.gathers;
        for (int rank = 0; rank < 4; ++rank) {
            if (p.producer(rank)) {
                c.nodes[rank] += 2; // The retained parallel copy plus signal.
                c.all_write_bytes += uint64_t(p.local_words()) * p.ranks * 4;
                c.remote_write_bytes += uint64_t(p.local_words()) * (p.ranks - int(p.consumer(rank))) * 4;
            }
            if (p.consumer(rank)) {
                c.nodes[rank] += 2; // Wait plus cached consumer copy.
                c.cached_receive_bytes += uint64_t(p.full_words()) * 4;
            }
        }
    }
    return c;
}
} // namespace collective_window
