#pragma once

#include "strata/kernels/qwen4_affine_gu.hpp"
#include "strata/kernels/qwen4_w4a4_expert.hpp"
#include "strata/kernels/qwen4_w4a4_g16_expert.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::core::qwen4_affine_gu {

inline constexpr const char* kMathIdentity = "qwen4-q4k-affine-w4a8-v1";
inline constexpr const char* kW4A4PhaseMathIdentity = "qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3";
inline constexpr const char* kModalityMathIdentity = "qwen4-expert-phase-image-original-v1";
inline constexpr const char* kResidentDualMathIdentity = "qwen4-expert-phase-image-original-resident-dual-v1";
inline constexpr const char* kResidentDualHostOneIdentity = "qwen4-expert-phase-image-original-resident-dual-host-one-v1";
inline constexpr const char* kResidentDualHostOneControl = "g16-g32pp-image-original-resident-dual-host-one";
inline constexpr size_t kResidentOriginalOffset = kernels::kQwen4W4A4ExpertBytes;
inline constexpr size_t kResidentOriginalBytes = kernels::kQwen4W4A4OriginalExpertBytes;
inline constexpr size_t kResidentOriginalGuard = 256;
inline constexpr size_t kResidentDualSlotBytes = kResidentOriginalOffset + kResidentOriginalBytes + kResidentOriginalGuard;
static_assert(kResidentOriginalOffset == 2359296 && kResidentOriginalBytes == 1900544 &&
              kResidentDualSlotBytes % 256 == 0);
inline constexpr const char* kOriginalLeafIdentity = "qwen4-original-native-experts-v1";
inline constexpr int kLayerBegin = 8;
inline constexpr int kLayerEnd = 32;
// Fixed canonical PP4: CUDA1 owns [10,20). No runtime-placement override.
inline constexpr int kHostRebindLayer = 10;
inline constexpr int kHostRebindOwner = kHostRebindLayer / 10;
inline constexpr uint64_t kHostRebindImageBytes = 256ull*(kResidentOriginalBytes+kResidentOriginalOffset);
static_assert(kHostRebindLayer >= kLayerBegin && kHostRebindLayer < kLayerEnd && kHostRebindOwner == 1);
inline constexpr size_t kExtraBytes = kernels::kQwen4AffineGuBytes - kernels::kQwen4AffineOriginalGuBytes;
static_assert(kExtraBytes == 524288);

struct Config {
    bool requested = false;
    kernels::Qwen4AffineDot dot = kernels::Qwen4AffineDot::Dot8;
    const char* error = nullptr;
    bool w4a4 = false;
    bool w4a4_g16 = false;
    bool w4a4_prefill_g32 = false;
    bool image_original = false;
    bool resident_dual = false;
    bool host_one = false;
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
    const bool host_one = !std::strcmp(w4a4, kResidentDualHostOneControl);
    const bool resident_dual = !std::strcmp(w4a4, "g16-g32pp-image-original-resident-dual") || host_one;
    const bool image_original = !std::strcmp(w4a4, "g16-g32pp-image-original") || resident_dual;
    const bool phase_mixed = !std::strcmp(w4a4, "g16-g32pp") || image_original;
    const bool g16 = !std::strcmp(w4a4, "g16") || phase_mixed;
    if (std::strcmp(w4a4, "1") && !g16)
        return {true, kernels::Qwen4AffineDot::Dot8,
                "STRATA_Q4_W4A4 accepts only 0, 1, g16, g16-g32pp, g16-g32pp-image-original, "
                "g16-g32pp-image-original-resident-dual or g16-g32pp-image-original-resident-dual-host-one", true};
    if (old.requested)
        return {true, kernels::Qwen4AffineDot::Dot8,
                "STRATA_Q4_W4A4 and STRATA_Q4_AFFINE_GU are mutually exclusive", true};
    return {true, kernels::Qwen4AffineDot::Dot8, nullptr, true, g16, phase_mixed, image_original, resident_dual, host_one};
}

// The numerical policy and storage geometry are immutable. Only the explicit
// modality policy may rebind its leaf, at a drained request boundary after a
// complete verified replacement. No request rereads the environment.
inline const Config& config() noexcept {
    static const Config value = parse(std::getenv("STRATA_Q4_AFFINE_GU"), std::getenv("STRATA_Q4_W4A4"));
    return value;
}
inline bool requested() noexcept { return config().requested; }
inline bool w4a4() noexcept { return config().w4a4; }
inline bool w4a4_g16() noexcept { return config().w4a4_g16; }
enum class ExpertLeaf : unsigned { Phase = 0, Original = 1 };
inline std::atomic<ExpertLeaf> modality_leaf{ExpertLeaf::Phase};
inline bool modality_requested() noexcept { return config().image_original; }
inline bool resident_dual_requested() noexcept { return config().resident_dual; }
inline bool host_one_requested() noexcept { return config().host_one; }
inline bool host_rebind_layer(int64_t layer) noexcept { return host_one_requested() && layer == kHostRebindLayer; }
inline ExpertLeaf active_leaf() noexcept {
    return modality_requested() ? modality_leaf.load(std::memory_order_acquire) : ExpertLeaf::Phase;
}
// A compatible retained prefix keeps its leaf, including a checkpoint before
// the first picture. A cold unrelated text prompt starts a new phase domain.
inline ExpertLeaf request_leaf(ExpertLeaf current, bool validated_images, bool compatible_prefix) noexcept {
    return validated_images ? ExpertLeaf::Original : compatible_prefix ? current : ExpertLeaf::Phase;
}
inline const char* leaf_identity(ExpertLeaf leaf) noexcept {
    return leaf == ExpertLeaf::Original ? kOriginalLeafIdentity : kW4A4PhaseMathIdentity;
}
inline bool publish_leaf(ExpertLeaf leaf) noexcept {
    if (!modality_requested() || (leaf != ExpertLeaf::Phase && leaf != ExpertLeaf::Original)) return false;
    modality_leaf.store(leaf, std::memory_order_release);
    return true;
}
inline const char* math_identity() noexcept {
    return host_one_requested() ? kResidentDualHostOneIdentity
         : resident_dual_requested() ? kResidentDualMathIdentity
         : modality_requested() ? kModalityMathIdentity
         : config().w4a4_prefill_g32 ? kW4A4PhaseMathIdentity
         : w4a4_g16() ? kernels::kQwen4W4A4G16Math
         : w4a4() ? kernels::kQwen4W4A4Math : kMathIdentity;
}
inline const char* modality_storage() noexcept {
    return host_one_requested() ? "resident_dual_host_one"
         : resident_dual_requested() ? "resident_dual" : "resident_rebind";
}
inline size_t extra_bytes() noexcept {
    return w4a4() ? kernels::kQwen4W4A4ExpertBytes-kernels::kQwen4W4A4OriginalExpertBytes : kExtraBytes;
}
inline size_t gu_bytes() noexcept {
    return w4a4() ? kernels::kQwen4W4A4GuBytes : kernels::kQwen4AffineGuBytes;
}
inline size_t activation_bytes(int capacity) noexcept {
    return w4a4_g16() ? kernels::qwen4_w4a4_g16_activation_bytes(capacity,2048)
         : w4a4() ? kernels::qwen4_w4a4_activation_bytes(capacity,2048)
                 : kernels::qwen4_affine_activation_bytes(capacity);
}
inline size_t hidden_bytes(int entries) noexcept {
    return w4a4_g16() ? kernels::qwen4_w4a4_g16_activation_bytes(entries,512)
         : w4a4() ? kernels::qwen4_w4a4_activation_bytes(entries,512)
                 : size_t(entries)*(512/32)*36;
}
// The mixed target explicitly declares phase arithmetic: all prompt API rows
// use per32 and every target T1/verifier row uses per16. Width only chooses
// the equivalent narrow/bulk dataflow within that declared consumer mode.
// Allocation extents above are the maximum of both modes; weights are shared.
enum class W4A4Consumer { Decode, Prefill };
inline bool w4a4_use_g16(W4A4Consumer consumer) noexcept {
    return w4a4_g16() && !(config().w4a4_prefill_g32 && consumer == W4A4Consumer::Prefill);
}
inline auto w4a4_prepare_entry(W4A4Consumer consumer = W4A4Consumer::Decode) noexcept {
    return w4a4_use_g16(consumer) ? kernels::qwen4_w4a4_g16_prepare_f32 : kernels::qwen4_w4a4_prepare_f32;
}
inline auto w4a4_gu_entry(bool bulk = false, W4A4Consumer consumer = W4A4Consumer::Decode) noexcept {
    return w4a4_use_g16(consumer)
        ? (bulk ? kernels::qwen4_w4a4_g16_gu_grouped_bulk4 : kernels::qwen4_w4a4_g16_gu_grouped)
        : (bulk ? kernels::qwen4_w4a4_gu_grouped_bulk4 : kernels::qwen4_w4a4_gu_grouped);
}
inline auto w4a4_swiglu_entry(W4A4Consumer consumer = W4A4Consumer::Decode) noexcept {
    return w4a4_use_g16(consumer) ? kernels::qwen4_w4a4_g16_swiglu_grouped : kernels::qwen4_w4a4_swiglu_grouped;
}
inline auto w4a4_down_entry(bool bulk = false, W4A4Consumer consumer = W4A4Consumer::Decode) noexcept {
    return w4a4_use_g16(consumer)
        ? (bulk ? kernels::qwen4_w4a4_g16_down_grouped_bulk4 : kernels::qwen4_w4a4_g16_down_grouped)
        : (bulk ? kernels::qwen4_w4a4_down_grouped_bulk4 : kernels::qwen4_w4a4_down_grouped);
}
inline bool selected_layer(int64_t layer) noexcept {
    return requested() && layer >= kLayerBegin && layer < kLayerEnd;
}
// Allocation and source validation use selected_layer(), never active_leaf().
// Arithmetic and its in-slot view change together at the drained boundary.
inline bool active_layer(int64_t layer) noexcept {
    return selected_layer(layer) && active_leaf() == ExpertLeaf::Phase;
}

inline bool resident_dual_layer(int64_t layer) noexcept {
    return resident_dual_requested() && selected_layer(layer) && !host_rebind_layer(layer);
}
inline uint64_t resident_dual_extra(int owner) noexcept {
    uint64_t extra=0;
    for (int l=owner*10;l<(owner+1)*10;++l)
        if (resident_dual_layer(l)) extra+=256ull*(kResidentOriginalBytes+kResidentOriginalGuard);
    return extra;
}
inline size_t payload_offset(int64_t layer, ExpertLeaf leaf) noexcept {
    return resident_dual_layer(layer) && leaf == ExpertLeaf::Original ? kResidentOriginalOffset : 0;
}

// Source files and NativeFmt remain original. The sized slot describes device
// storage, not the extent of either expert image consumed by the kernels.
inline uint64_t cache_blob_bytes(int64_t layer, uint64_t original_bytes) noexcept {
    if (resident_dual_layer(layer)) return original_bytes == kResidentOriginalBytes ? kResidentDualSlotBytes : 0;
    if (host_rebind_layer(layer)) return original_bytes == kResidentOriginalBytes ? kResidentOriginalOffset : 0;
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
