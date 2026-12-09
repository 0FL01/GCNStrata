#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::prefill::qwen4_hc {
// Build-time opt-in plus STRATA_Q4_HC=0/1/2. Mode 1 uses separate exact down
// and GSU3 injection kernels. Mode 2 is the experimental fused equivalent.
// This API belongs to main prefill HC; it never intercepts general GEMM/MTP.
enum class Mode : int { off = 0, separate = 1, fused = 2 };
Mode requested_mode();
bool report_enabled();

// Zero means declined without launch, one means down enqueued, two means both
// down and injection enqueued. Packed BF16 X[T,8192], down[256,8192],
// injection[4,8192]; outputs are FP32. Only measured T2560/T4096 are admitted.
int down(const uint16_t* x, const uint16_t* wd, const uint16_t* wi,
         float* lo, float* inj, int64_t t, int device, void* stream);

// Separate injection after gr_silu has consumed lo. The caller lends dead FP32
// lo storage (at least 3*T*4 floats) until completion on this same stream. The
// API retains no pointer and performs no allocation or synchronization.
bool inject(const uint16_t* x, const uint16_t* wi, float* inj,
            float* dead_lo, size_t dead_lo_bytes, int64_t t, int device, void* stream);
}  // namespace strata::prefill::qwen4_hc
