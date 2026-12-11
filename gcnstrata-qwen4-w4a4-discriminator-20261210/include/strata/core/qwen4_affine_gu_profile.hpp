#pragma once

#include "strata/kernels/qwen4_affine_gu.hpp"
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::core::qwen4_affine_gu {

inline constexpr const char* kMathIdentity = "qwen4-q4k-affine-w4a8-v1";
inline constexpr int kLayerBegin = 8;
inline constexpr int kLayerEnd = 32;
inline constexpr size_t kExtraBytes = kernels::kQwen4AffineGuBytes - kernels::kQwen4AffineOriginalGuBytes;
static_assert(kExtraBytes == 524288);

struct Config {
    bool requested = false;
    kernels::Qwen4AffineDot dot = kernels::Qwen4AffineDot::Dot8;
    const char* error = nullptr;
};

inline Config parse(const char* value) noexcept {
    if (!value || !*value || !std::strcmp(value, "0")) return {};
    if (!std::strcmp(value, "dot4")) return {true, kernels::Qwen4AffineDot::Dot4, nullptr};
    if (!std::strcmp(value, "dot8")) return {true, kernels::Qwen4AffineDot::Dot8, nullptr};
    return {true, kernels::Qwen4AffineDot::Dot8,
            "STRATA_Q4_AFFINE_GU accepts only 0, dot4 or dot8"};
}

// Numerical profile and storage are immutable for the life of this process.
// Request RESET, cache reuse, STOP and speculative commits do not reread env.
inline const Config& config() noexcept {
    static const Config value = parse(std::getenv("STRATA_Q4_AFFINE_GU"));
    return value;
}
inline bool requested() noexcept { return config().requested; }
inline bool selected_layer(int64_t layer) noexcept {
    return requested() && layer >= kLayerBegin && layer < kLayerEnd;
}

// Source files and their NativeFmt remain original. Only the resident device
// slot contains [packedGU | original down]. Count this increase everywhere the
// cache is budgeted; do not retain another complete original GU bank in VRAM.
inline uint64_t cache_blob_bytes(int64_t layer, uint64_t original_bytes) noexcept {
    if (!selected_layer(layer)) return original_bytes;
    return original_bytes <= std::numeric_limits<uint64_t>::max() - kExtraBytes
        ? original_bytes + kExtraBytes : 0;
}

inline bool source_layout_valid(int64_t layer, const kernels::NativeExpertLayout& source) noexcept {
    if (!selected_layer(layer)) return true;
    kernels::NativeExpertLayout runtime;
    return kernels::qwen4_affine_runtime_layout(source, runtime);
}

inline bool runtime_layout(int64_t layer, const kernels::NativeExpertLayout& source,
                           kernels::NativeExpertLayout& runtime) noexcept {
    if (!selected_layer(layer)) { runtime = source; return true; }
    return kernels::qwen4_affine_runtime_layout(source, runtime);
}

} // namespace strata::core::qwen4_affine_gu
