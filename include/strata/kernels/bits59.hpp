#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {
// Bits59 is a laboratory-only sensitivity screen. With STRATA_BITS59 set, each
// Swift Q8 owner rewrites its own resident routed GU/Down Q8_0 slots in HBM once,
// before its first prefill, on the idle prefill stream. Files, pack and other processes are untouched.
//   g32: re-encode each 32-block with the ggml Q8_0 rule (identity control)
//   w8:  one scale per weight row, amax/127
//   w6:  one scale per weight row, limit 31, 0.8 amax start and four LS refinements
//   w4:  one scale per weight row, limit 7, as Plane58 signed W4
//   a32: re-encode each 32-block on a different grid (amax/119): one extra Q8_0-sized
//        rounding, the noise floor for an equally accurate requantization
// Codes are stored as Q8_0 with every block of a row sharing the FP16 row scale,
// so the unchanged W8A8 G32 kernels consume them. Returns false with err set on
// any check failure; returns true without action when the variable is unset.
bool bits59_apply(int owner, const std::vector<const uint8_t*>& sources, void* stream, std::string& err);
// Order-independent identity of a 2560-entry owner source map, for comparing the
// prefill and verify bindings in the log.
void bits59_digest(const char* who, int owner, const uint8_t* const* sources, int n);
}  // namespace strata::kernels
