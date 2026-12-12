// Standalone Qwen DFlash2 forward for gfx906 (CUDA-source HIP).
#pragma once

#include <cuda_runtime.h>
#include "strata/core/geometry.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::core::dflash2_qwen {

inline constexpr int kWidth = (int) kCompiledGeometry.n_embd, kTaps = 5, kTapWidth = kWidth * kTaps;
inline constexpr int kBlock = 8, kWindow = 2048, kTop = 16, kVocab = 248320, kMask = 248077;

struct Result {
    int steps = 0;
    std::array<int32_t, kBlock - 1> tokens{};
    std::array<float, kBlock - 1> prob{};  // realized q of the selected token (1 in greedy mode)
    std::array<int32_t, (kBlock - 1) * kTop> top_ids{};
    std::array<float, (kBlock - 1) * kTop> unary{};  // raw logits, no softcap
};

struct Timing {
    // Private body replay only: 5 layers, or 6 including a repeated L2.
    int replay = 0;
    std::array<float, 6> layer_ms{};
    float layers_ms = 0;    // includes embeddings and final RMSNorm
    float head_ms = 0;      // vocabulary projection + top-16
    float selector_ms = 0;  // projection, edges, walk; excludes host readback
    float total_ms = 0;     // GPU events, from embeddings through walk
};

#ifdef STRATA_DFLASH2_INSPECT
// Benchmark-only observation. The engine target does not define this macro.
inline constexpr int kInspectTop = 64, kInspectRank = 256;
struct Inspection {
    int steps = 0;
    std::array<int32_t, kBlock - 1> gold_rank{};  // 1-based full-vocabulary rank, ID tie-break
    std::array<int32_t, (kBlock - 1) * kInspectTop> top_ids{};
    std::array<float, (kBlock - 1) * kInspectTop> unary{};
    std::array<float, (kBlock - 1) * kInspectRank> projected{};
};
#endif

// One request/cache per instance, not thread-safe. Owns a nonblocking stream and all scratch.
// Model files are read-only; only the target embedding and output tensors are uploaded.
// Engine integration: the drafter can borrow the target's resident output head (unchanged GGUF rows on the
// drafter's device) instead of uploading its own copy, and read the two embedding rows an ask needs from the host
// file instead of uploading the whole embedding table.
struct Borrow {
    const void* head = nullptr;   // device, [kVocab] native GGUF rows, on the drafter's device
    size_t head_stride = 0;
    int head_type = 14;           // native GGUF row format; Q4_0, Q8_0 and Q6_K supported
    bool host_embed = false;
    bool body_only = false;
};

class Drafter {
public:
    Drafter(const std::string& draft_gguf, const std::string& target_shard, int device = 0, Borrow borrow = {});
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;

    cudaStream_t stream() const;
    void reset();

    // Taps are contiguous device float32 [rows,5,kWidth] after each *committed* token,
    // at absolute positions first_pos .. first_pos+rows-1. The first append after
    // construction/reset may start at any nonnegative position; later appends must
    // abut the preceding ones. Enqueues work on stream(), does not synchronize.
    // The caller orders writes/reads and keeps the input alive until consumed.
    void context(const float* device_taps, int64_t first_pos, int rows);

    // Private PP offload only. Caller owns the staging buffers and
    // must keep them live until the body stream has drained.
    void mirror(const void* host_half, int64_t p, int rows, bool exact=false);
    // Legacy host input: PP2 FP16. With late != nullptr both inputs and
    // output are FP32, [rows,3,width], [rows,2,width], [8,width].
    void fit_suffix(const float* coefficients, int layers);
    void provisional(const uint16_t* host_half, int64_t p, int rows, int anchor, Timing& t, uint16_t* output, const float* late=nullptr);
    void provisional_times(float& copy, float& encode);
    void mirror_done(float& copy_ms, float& encode_ms);
    void replay_body(int32_t anchor, int64_t p, int n, Timing& timing, uint16_t* host_out, bool defer=false);
    void drain_body(Timing& timing, bool host_out, bool signaled = false);

    // Positions p .. p+B-1 belong to [anchor, mask, ...]. Requires p at the end
    // of the committed prefix (or an empty prefix). Does not mutate the cache.
    // Synchronous result; optional host_hidden has room for B*kWidth floats.
    Result ask(int32_t anchor_id, int64_t p, int B, Timing* timing = nullptr, float* host_hidden = nullptr,
               const uint16_t* landed = nullptr, int completed_layers = 0, bool exact = false);
    void check_prefix(int anchor, int64_t p, int cut, const uint16_t* landed);

    // Quiescent setup only. Caller verifies PP4 ownership before enabling.
    // Floors are free bytes required AFTER allocating all resident shards.
    void split_head(bool enabled, size_t primary_floor = 256u << 20, size_t later_floor = 256u << 20);

#ifdef STRATA_DFLASH2_INSPECT
    // Observe the immediately preceding ask; context/reset invalidate it.
    // trajectory contains its anchor followed by B-1 true continuation IDs.
    // Allocates lazily and reruns only the fast head. Exclude this from timing.
    Inspection inspect_last(const std::array<int32_t, kBlock>& trajectory, int B);

    // Benchmark-only two-pass mechanism control. First run the ordinary ask,
    // then replace the first 1/2 mask embeddings with that ask's own proposals.
    // Those proposals are frozen; the remaining selector walk starts from the
    // last frozen token. There is no gold-token input and no context mutation.
    // timing sums both passes; first receives the ordinary result when nonnull.
    Result ask_refined(int32_t anchor_id, int64_t p, int B, int frozen,
                       Result* first = nullptr, Timing* timing = nullptr, float* host_hidden = nullptr);
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::core::dflash2_qwen
