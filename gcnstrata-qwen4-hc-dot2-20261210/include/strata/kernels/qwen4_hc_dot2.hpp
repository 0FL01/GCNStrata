#pragma once
#include "strata/kernels/fused_gr.hpp"
#include <cstdint>

namespace strata::kernels {
// Research numerical profile v1. The three matrix pointers in FusedGrArgs are
// FP16 in this API, never BF16. R, norm, rs, lo, injection and mixed remain F32.
// Allocation-free; all borrowed pointers survive completion on the given stream.
// Every row uses the same norm and dot reduction independent of row grouping.
bool qwen4_hc_dot2_read_multi(const FusedGrArgs* rows, int n, void* stream);

// Main prefill's contiguous rows. first.apply must be false: prefill has already
// materialized its pending residual. Strides are D8192/N2048/LR256/HC4.
// The optional output images use the ordinary RNE BF16 / FP16 conversions.
void qwen4_hc_dot2_read_batch(const FusedGrArgs& first, int n,
                            uint16_t* mixed_bf16, uint16_t* mixed_f16, void* stream);
} // namespace strata::kernels
