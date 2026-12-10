#pragma once
#include "strata/kernels/fused_gr.hpp"
#include <cstddef>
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

// Qualified component dataflow: materialize normalized FP16 operands once,
// consume them with small down tiles, then independent eight-lane up rows.
// This is the same v1 arithmetic as the retained read functions above. The
// optional full Q8_1 image is a separate stream-ordered node included here.
// scratch must be 16-byte aligned, disjoint from all live arguments/results,
// and own at least n*8192*sizeof(uint16_t) bytes until stream completion.
// No allocation or cross-stream synchronization occurs inside either call.
bool qwen4_hc_dot2_read_packed_multi(const FusedGrArgs* rows, int n,
                                    void* scratch, std::size_t scratch_bytes, void* stream);
void qwen4_hc_dot2_read_packed_batch(const FusedGrArgs& first, int n,
                                    uint16_t* mixed_bf16, uint16_t* mixed_f16,
                                    void* scratch, std::size_t scratch_bytes, void* stream);

// Component-only discriminator: flow0 is the retained repeated-RMS path;
// flow1 packs normalized operands once, then consumes K2048 tiles. flow2 keeps
// that producer/down path and replaces up with independent eight-lane rows;
// its optional Q8_1 image is a separate, included stream-ordered node. phase=-1
// executes the full read. flow3 reuses each matrix tile across eight input rows
// with the same v1 arithmetic. Separate phases are diagnostic, not model timing.
// flow0 phases: {norm/down,up}; flow1/2: {norm/pack,down,up+image}. Borrowed scratch
// owns at least n*8192*sizeof(uint16_t) aligned bytes until stream completion.
void qwen4_hc_dot2_probe_multi(const FusedGrArgs* rows, int n, void* scratch,
                             std::size_t scratch_bytes, int flow, int phase, void* stream);
void qwen4_hc_dot2_probe_batch(const FusedGrArgs& first, int n, uint16_t* mixed_bf16,
                             uint16_t* mixed_f16, void* scratch, std::size_t scratch_bytes,
                             int flow, int phase, void* stream);
} // namespace strata::kernels
