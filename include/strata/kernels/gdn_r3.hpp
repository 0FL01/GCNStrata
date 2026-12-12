#pragma once
#include <cstddef>

namespace strata::kernels {
// Device-local Qwen4 Lite QKV + Z sidecar. Retain the native Q8_0 for all other paths.
inline constexpr std::size_t kGdnR3Bytes = 12288 * 64 * 34;
inline constexpr std::size_t kGdnR3CheckBytes = 2 * 2 * 12288 * sizeof(float) + sizeof(unsigned);

// Startup only. Pack, check every byte and compare both projections on a T2 probe.
bool gdn_r3_prepare(const void* qkv, const void* z, void* bank, void* scratch, void* xq, void* stream);
bool gdn_r3_t2(const void* bank, const void* xq, float* qkv, float* z, void* stream);
} // namespace strata::kernels
