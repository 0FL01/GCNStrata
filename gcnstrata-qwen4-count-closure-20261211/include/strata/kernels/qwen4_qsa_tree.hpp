#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include <cstdint>

namespace strata::kernels {

// Explicit component API only; no engine dispatch, allocation, or cache mutation.
// The host validates the topologically ordered tree. Device storage remains at
// fixed addresses across graph replay. paths[row*8+depth] names that ancestor
// row, including itself; unused entries are -1. Row zero is the pending anchor.
// steps[row] describes logical position steps[0].pos + depth, not storage row.
struct Qwen4QsaTreeView {
    const int32_t* paths = nullptr;    // [8][8]
    const int32_t* steps = nullptr;    // [n][kStepCount]
    int n = 0;
    int max_cells = 0;
};

// Small branch-local indexer state, never a copy of the complete pooled prefix.
// pooled[row][relative_block][128] covers three blocks starting at base_pos/4.
// dead is shared: existing committed dead, or the newly computed cell-zero key.
struct Qwen4QsaTreeIndexer {
    float* pooled = nullptr;          // [n][3][128]
    float* tail = nullptr;            // [n][3][128]
    float* dead = nullptr;            // [128]
    int32_t* block_pos = nullptr;     // [n]
};

// Retains native F16 raw-key rounding, ordered four-key FP32 pooling, logical
// XOR32 RMS reduction, gamma and RoPE. Committed inputs are immutable. error is
// caller-owned, zeroed before every epoch and inspected before using a verdict.
bool qwen4_qsa_tree_indexer(const Qwen4QsaTreeView& tree, const float* raw,
                          const float* committed_tail, const float* committed_dead,
                          const int32_t* committed_block_pos, const float* gamma, float epsilon,
                          const Qwen4QsaTreeIndexer& output, const QsaShapes& shape,
                          int pos_base, const RopeScaling& scaling, uint32_t* error, void* stream);

// Call unchanged qsa_block_scores with committed pooled and output.dead first.
// Patch only newly completed ancestor blocks, then use unchanged top-k. Future
// and incomplete-tail scores retain the native dead-key/+1e9 behavior.
bool qwen4_qsa_tree_score_patch(const Qwen4QsaTreeView& tree, const float* branch_pooled,
                              const float* q_idx, int max_blocks, float* scores,
                              uint32_t* error, void* stream);

// Pools have original canonical pages followed by exactly n*3 spare pages.
// codes/scales retain INT8 layout [physical_page][2][4][256 or4]. The canonical
// page table and all prefix bytes remain immutable. tables stores n complete
// logical-page tables (metadata only). No full KV cache is duplicated.
struct Qwen4QsaTreeKv {
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    int32_t* tables = nullptr;        // [n][logical_pages]
    int logical_pages = 0;
};

// node_pools holds independently quantized rows at cell=node, using an identity
// table and the original kv_append_q8_steps. The current K/V projections have
// already used their logical RoPE positions. This helper only copies exact code
// and scale bits into ancestor pages and generates each row's logical map.
bool qwen4_qsa_tree_kv(const Qwen4QsaTreeView& tree, const int32_t* canonical_table,
                      const QsaAttnPools& node_pools, const Qwen4QsaTreeKv& output,
                      uint32_t* error, void* stream);

// Whole-stage micro groups retain the complete tree and original node IDs.
// Only [first,first+count) is written or consumed. Ancestor raw keys and node
// KV remain in their per-layer full-window buffers until all groups finish.
// The committed prefix stays immutable exactly as in the full-tree calls.
bool qwen4_qsa_tree_indexer_rows(const Qwen4QsaTreeView& tree, int first, int count,
                          const float* raw, const float* committed_tail, const float* committed_dead,
                          const int32_t* committed_block_pos, const float* gamma, float epsilon,
                          const Qwen4QsaTreeIndexer& output, const QsaShapes& shape,
                          int pos_base, const RopeScaling& scaling, uint32_t* error, void* stream);
bool qwen4_qsa_tree_score_patch_rows(const Qwen4QsaTreeView& tree, int first, int count,
                          const float* branch_pooled, const float* q_idx, int max_blocks,
                          float* scores, uint32_t* error, void* stream);
bool qwen4_qsa_tree_kv_rows(const Qwen4QsaTreeView& tree, int first, int count,
                          const int32_t* canonical_table, const QsaAttnPools& node_pools,
                          const Qwen4QsaTreeKv& output, uint32_t* error, void* stream);

// After target acceptance, publish exactly one selected input path to canonical
// KV. accepted_rows[0..keep) must be root followed by direct children; keep and
// paths live at stable device addresses. Other rows and spare pages never become
// session state. The copy preserves native INT8 codes and FP16 scales verbatim.
bool qwen4_qsa_tree_commit(const Qwen4QsaTreeView& tree, const int32_t* accepted_rows,
                          const int32_t* keep, const QsaAttnPools& node_pools,
                          const Qwen4QsaTreeKv& canonical, const int32_t* canonical_table,
                          uint32_t* error, void* stream, const int32_t* active = nullptr);

} // namespace strata::kernels
