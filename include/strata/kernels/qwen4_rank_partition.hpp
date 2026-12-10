#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_RANK_HD __host__ __device__
#else
#define STRATA_RANK_HD
#endif

// Whole Q8 blocks and whole 128-column GDN heads remain on one rank.  This
// keeps both the recurrence and the Q8_1 max/sum reduction local and exact.
// Native GDN uses qh = value_head % 16, so an eight-value-head shard is NOT
// one contiguous interval of global value heads.
struct Qwen4GdnPartition {
    static constexpr int ranks = 4, hk = 4, hv = 8, head = 128;
    static constexpr int input = 2048, channels = 2048, values = 1024;
    static constexpr int full_channels = 8192, full_values = 4096;
    static constexpr std::size_t recurrent = std::size_t(head) * hv * head;
    static constexpr std::size_t state = recurrent + std::size_t(channels) * 3;
    static constexpr std::size_t full_recurrent = std::size_t(head) * 32 * head;
    static constexpr std::size_t full_state = full_recurrent + std::size_t(full_channels) * 3;

    // GGUF stores epsilon as F32, while ModelGeometry retains it in double.
    // Compare the exact value consumed by native float kernels, not the
    // decimal double literal (which differs after F32 metadata expansion).
    static constexpr bool epsilon_matches(double epsilon) noexcept {
        return static_cast<float>(epsilon) == 1e-6f;
    }

    STRATA_RANK_HD static constexpr int value_head(int rank, int local_head) noexcept {
        return rank * hk + local_head % hk + (local_head / hk) * 16;
    }
    STRATA_RANK_HD static constexpr int value_row(int rank, int row) noexcept {
        return value_head(rank, row / head) * head + row % head;
    }
    STRATA_RANK_HD static constexpr int qkv_row(int rank, int row) noexcept {
        return row < 512 ? rank * 512 + row :
               row < 1024 ? 2048 + rank * 512 + row - 512 :
               4096 + value_row(rank, row - 1024);
    }
    STRATA_RANK_HD static constexpr std::size_t state_word(int rank, std::size_t word) noexcept {
        return word < recurrent ?
            ((word / (hv * head)) * 32 + value_head(rank, int(word / head % hv))) * head + word % head :
            full_recurrent + std::size_t(qkv_row(rank, int((word - recurrent) / 3))) * 3 + (word - recurrent) % 3;
    }
    STRATA_RANK_HD static constexpr int q8_block(int rank, int block) noexcept {
        return value_row(rank, block * 32) / 32;
    }
};

// Ownership of original per-lane K accumulators differs by native format.
// These describe inputs consumed by lane % 4, not a numerically equivalent
// contiguous quarter of K.  The runtime below uses whole-head row ownership;
// the lane maps are retained for the exact K-sharding feasibility oracle.
enum class Qwen4LaneLayout { Q8Chunk8, KQuantPairs4, Iq4XsBlock32 };
STRATA_RANK_HD constexpr int qwen4_lane_owner(Qwen4LaneLayout layout, int column) noexcept {
    return layout == Qwen4LaneLayout::Q8Chunk8 ? (column / 8) % 4 :
           layout == Qwen4LaneLayout::KQuantPairs4 ? (column / 4) % 4 : (column / 32) % 4;
}

#undef STRATA_RANK_HD

} // namespace strata::kernels
