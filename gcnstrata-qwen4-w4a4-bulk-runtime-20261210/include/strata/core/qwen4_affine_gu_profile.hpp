#pragma once

#include "strata/kernels/qwen4_affine_gu.hpp"
#include "strata/kernels/qwen4_w4a4_expert.hpp"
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
    bool w4a4 = false;
};

inline Config parse(const char* value) noexcept {
    if (!value || !*value || !std::strcmp(value, "0")) return {};
    if (!std::strcmp(value, "dot4")) return {true, kernels::Qwen4AffineDot::Dot4, nullptr};
    if (!std::strcmp(value, "dot8")) return {true, kernels::Qwen4AffineDot::Dot8, nullptr};
    return {true, kernels::Qwen4AffineDot::Dot8,
            "STRATA_Q4_AFFINE_GU accepts only 0, dot4 or dot8"};
}

inline Config parse(const char* affine, const char* w4a4) noexcept {
    const auto old = parse(affine);
    if (!w4a4 || !*w4a4 || !std::strcmp(w4a4, "0")) return old;
    if (std::strcmp(w4a4, "1"))
        return {true, kernels::Qwen4AffineDot::Dot8,
                "STRATA_Q4_W4A4 accepts only 0 or 1", true};
    if (old.requested)
        return {true, kernels::Qwen4AffineDot::Dot8,
                "STRATA_Q4_W4A4 and STRATA_Q4_AFFINE_GU are mutually exclusive", true};
    return {true, kernels::Qwen4AffineDot::Dot8, nullptr, true};
}

// Numerical profile and storage are immutable for the life of this process.
// Request RESET, cache reuse, STOP and speculative commits do not reread env.
inline const Config& config() noexcept {
    static const Config value = parse(std::getenv("STRATA_Q4_AFFINE_GU"), std::getenv("STRATA_Q4_W4A4"));
    return value;
}
inline bool requested() noexcept { return config().requested; }
inline bool w4a4() noexcept { return config().w4a4; }
inline const char* math_identity() noexcept {
    return w4a4() ? kernels::kQwen4W4A4Math : kMathIdentity;
}
inline size_t extra_bytes() noexcept {
    return w4a4() ? kernels::kQwen4W4A4ExpertBytes-kernels::kQwen4W4A4OriginalExpertBytes : kExtraBytes;
}
inline size_t gu_bytes() noexcept {
    return w4a4() ? kernels::kQwen4W4A4GuBytes : kernels::kQwen4AffineGuBytes;
}
inline size_t activation_bytes(int capacity) noexcept {
    return w4a4() ? kernels::qwen4_w4a4_activation_bytes(capacity,2048)
                 : kernels::qwen4_affine_activation_bytes(capacity);
}
inline size_t hidden_bytes(int entries) noexcept {
    return w4a4() ? kernels::qwen4_w4a4_activation_bytes(entries,512)
                 : size_t(entries)*(512/32)*36;
}
inline bool selected_layer(int64_t layer) noexcept {
    return requested() && layer >= kLayerBegin && layer < kLayerEnd;
}

// Source files and NativeFmt remain original. Resident slots hold the declared
// transformed expert: W4A8 GU plus original down, or complete W4A4. Count the
// increase everywhere; neither profile duplicates an original bank in VRAM.
inline uint64_t cache_blob_bytes(int64_t layer, uint64_t original_bytes) noexcept {
    if (!selected_layer(layer)) return original_bytes;
    return original_bytes <= std::numeric_limits<uint64_t>::max() - extra_bytes()
        ? original_bytes + extra_bytes() : 0;
}

inline bool source_layout_valid(int64_t layer, const kernels::NativeExpertLayout& source) noexcept {
    if (!selected_layer(layer)) return true;
    kernels::NativeExpertLayout runtime;
    return kernels::qwen4_affine_runtime_layout(source, runtime);
}

inline bool runtime_layout(int64_t layer, const kernels::NativeExpertLayout& source,
                           kernels::NativeExpertLayout& runtime) noexcept {
    if (!selected_layer(layer)) { runtime = source; return true; }
    if (!kernels::qwen4_affine_runtime_layout(source, runtime)) return false;
    if (w4a4()) {
        runtime.down_off = kernels::kQwen4W4A4GuBytes;
        runtime.bytes = kernels::kQwen4W4A4ExpertBytes;
    }
    return true;
}

} // namespace strata::core::qwen4_affine_gu
