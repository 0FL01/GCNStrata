#pragma once

#include "strata/kernels/fused_gr.hpp"

namespace strata::kernels::hc_producer {

// Bench-only, T1/T2 and BF16 HC weights. prepare consumes an apply=true read's arguments.
// `partials` holds T * 4 * 8 floats; `xn` holds T * 4 * 2560 floats. Separate from R and bo.
void prepare(const FusedGrArgs* args, int t, const float* parts, const float* weights,
             const float* shared, float* bo, float* xn, float* partials, void* stream);
void read_prepared(const FusedGrArgs* args, int t, float* xn, const float* partials, unsigned* sync, void* stream);
void print_resources(int t);

}  // namespace strata::kernels::hc_producer
