#pragma once

#include "strata/core/qwen4_token_tree.hpp"
#include "strata/core/qwen4_tree_micro.hpp"
#include <cstdint>

namespace strata::kernels {

// Experimental tree-mode entry points. Ordinary decode keeps the native path.
// Plan is device memory at a stable address, its n equals n_nodes.  All nodes
// use the same committed prefix.  Neither function writes committed state.
void qwen4_tree_gdn_conv(const float* history, const float* qkv, const float* conv_w,
                         float* h, int channels, int qk_heads, float eps,
                         const core::Qwen4TokenTree* plan, int n_nodes, void* stream);

// checkpoint contains n_nodes * 128 * h_v * 128 floats, in native state layout.
// It is scratch for ONE layer and can be reused once that layer's outputs are
// consumed. By default every node's complete recurrent state is retained.
// fork_checkpoints=true executes plan.gdn_order and writes ONLY nodes selected
// by plan.gdn_checkpoint_mask. The other checkpoint rows remain untouched;
// canonical commit still replays the selected input path through native GDN.
// h, gate/beta, z/y always retain the verifier's original matrix row layout.
void qwen4_tree_gdn_step(const float* state, const float* h, int channels,
                         const float* gate, const float* beta, const float* z,
                         const float* gamma, float eps, float* y, int h_k, int h_v,
                         const core::Qwen4TokenTree* plan, int n_nodes,
                         float* checkpoint, void* stream, bool fork_checkpoints = false);

// Whole-stage tree micro groups keep global row IDs. Only [first,first+count)
// is computed; all ancestor qkv rows and layer-owned parent checkpoints remain
// alive until the complete window finishes. Canonical state is read-only.
void qwen4_tree_gdn_conv_rows(const float* history, const float* qkv, const float* conv_w,
                            float* h, int channels, int qk_heads, float eps,
                            const core::Qwen4TokenTree* plan, int nodes, int first, int count,
                            void* stream);
void qwen4_tree_gdn_step_rows(const float* state, const float* h, int channels,
                            const float* gate, const float* beta, const float* z,
                            const float* gamma, float eps, float* y, int h_k, int h_v,
                            const core::Qwen4TokenTree* plan,
                            const core::Qwen4TreeMicroPlan* schedule, int nodes, int first, int count,
                            float* layer_checkpoint, uint32_t* error, void* stream,
                            void* local_q81 = nullptr);

} // namespace strata::kernels
