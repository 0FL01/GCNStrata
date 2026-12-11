#pragma once

#include "strata/core/qwen4_token_tree.hpp"
#include <cstdint>

namespace strata::kernels {

// Additive experimental entry points; no runtime dispatch uses these APIs.
// Plan is device memory at a stable address, its n equals n_nodes.  All nodes
// use the same committed prefix.  Neither function writes committed state.
void qwen4_tree_gdn_conv(const float* history, const float* qkv, const float* conv_w,
                         float* h, int channels, int qk_heads, float eps,
                         const core::Qwen4TokenTree* plan, int n_nodes, void* stream);

// checkpoint contains n_nodes * 128 * h_v * 128 floats, in native state layout.
// It is scratch for ONE layer and can be reused once that layer's outputs are
// consumed.  Every node's complete recurrent state is retained for the oracle
// and for later forks.  h, gate/beta, z/y retain the verifier's ordinary row layout.
void qwen4_tree_gdn_step(const float* state, const float* h, int channels,
                         const float* gate, const float* beta, const float* z,
                         const float* gamma, float eps, float* y, int h_k, int h_v,
                         const core::Qwen4TokenTree* plan, int n_nodes,
                         float* checkpoint, void* stream);

} // namespace strata::kernels
