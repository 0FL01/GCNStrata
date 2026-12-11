#pragma once

#include "strata/kernels/qwen4_affine_gu.hpp"
#include "strata/kernels/qwen4_w4a4_expert.hpp"
#include "strata/kernels/qwen4_w4a4_g16_expert.hpp"
#include "strata/kernels/qwen4_w4a4_coeff16.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::core::qwen4_affine_gu {

inline constexpr const char* kMathIdentity = "qwen4-q4k-affine-w4a8-v1";
inline constexpr const char* kW4A4PhaseMathIdentity = "qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3";
inline constexpr const char* kModalityMathIdentity = "qwen4-expert-phase-image-original-v1";
inline constexpr const char* kOriginalLeafIdentity = "qwen4-original-native-experts-v1";
inline constexpr int kLayerBegin = 8;
inline constexpr int kLayerEnd = 32;
inline constexpr size_t kExtraBytes = kernels::kQwen4AffineGuBytes - kernels::kQwen4AffineOriginalGuBytes;
static_assert(kExtraBytes == 524288);

// A phase consumer schedule is shared by several distinct numerical targets.
// Compositions must select an exact target, never infer it from that schedule.
enum class W4A4Profile { Disabled, Group32, Group16, Phase, ImageOriginal, Coeff16, Front32, Front32Coeff16 };
struct Config {
    bool requested = false;
    kernels::Qwen4AffineDot dot = kernels::Qwen4AffineDot::Dot8;
    const char* error = nullptr;
    bool w4a4 = false;
    bool w4a4_g16 = false;
    bool w4a4_prefill_g32 = false;
    bool image_original = false;
    bool coeff16 = false;
    bool front32 = false;
    W4A4Profile profile = W4A4Profile::Disabled;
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
    W4A4Profile profile;
    if (!std::strcmp(w4a4, "1")) profile=W4A4Profile::Group32;
    else if (!std::strcmp(w4a4, "g16")) profile=W4A4Profile::Group16;
    else if (!std::strcmp(w4a4, "g16-g32pp")) profile=W4A4Profile::Phase;
    else if (!std::strcmp(w4a4, "g16-g32pp-image-original")) profile=W4A4Profile::ImageOriginal;
    else if (!std::strcmp(w4a4, "g16-g32pp-coeff16")) profile=W4A4Profile::Coeff16;
    else if (!std::strcmp(w4a4, "g16-g32pp-front32")) profile=W4A4Profile::Front32;
    else if (!std::strcmp(w4a4, "g16-g32pp-front32-coeff16")) profile=W4A4Profile::Front32Coeff16;
    else
        return {true, kernels::Qwen4AffineDot::Dot8,
                "STRATA_Q4_W4A4 accepts only 0, 1, g16, g16-g32pp, g16-g32pp-image-original, g16-g32pp-coeff16, g16-g32pp-front32 or g16-g32pp-front32-coeff16", true};
    if (old.requested)
        return {true, kernels::Qwen4AffineDot::Dot8,
                "STRATA_Q4_W4A4 and STRATA_Q4_AFFINE_GU are mutually exclusive", true};
    const bool image_original=profile==W4A4Profile::ImageOriginal;
    const bool coeff16=profile==W4A4Profile::Coeff16 || profile==W4A4Profile::Front32Coeff16;
    const bool front32=profile==W4A4Profile::Front32 || profile==W4A4Profile::Front32Coeff16;
    const bool phase_mixed=profile==W4A4Profile::Phase || image_original || coeff16 || front32;
    const bool g16=profile==W4A4Profile::Group16 || phase_mixed;
    return {true, kernels::Qwen4AffineDot::Dot8, nullptr, true, g16, phase_mixed, image_original, coeff16, front32, profile};
}

inline bool ordinary_phase(const Config& c) noexcept {
    return c.requested && !c.error && c.profile==W4A4Profile::Phase;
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
inline bool coeff16() noexcept { return config().coeff16; }
inline bool front32() noexcept { return config().front32; }
inline bool front32_coeff16() noexcept { return config().profile==W4A4Profile::Front32Coeff16; }
inline int layer_begin() noexcept { return front32() ? 0 : kLayerBegin; }
inline unsigned packed_experts() noexcept { return requested() ? unsigned(kLayerEnd-layer_begin())*256u : 0u; }
enum class ExpertLeaf : unsigned { Phase = 0, Original = 1 };
inline std::atomic<ExpertLeaf> modality_leaf{ExpertLeaf::Phase};
inline bool modality_requested() noexcept { return config().image_original; }
inline ExpertLeaf active_leaf() noexcept {
    return modality_requested() ? modality_leaf.load(std::memory_order_acquire) : ExpertLeaf::Phase;
}
// A compatible retained prefix keeps its leaf, including a checkpoint before
// the first picture. A cold unrelated text prompt starts a new phase domain.
inline ExpertLeaf request_leaf(ExpertLeaf current, bool validated_images, bool compatible_prefix) noexcept {
    return validated_images ? ExpertLeaf::Original : compatible_prefix ? current : ExpertLeaf::Phase;
}
inline const char* leaf_identity(ExpertLeaf leaf) noexcept {
    return leaf == ExpertLeaf::Original ? kOriginalLeafIdentity
         : front32_coeff16() ? kernels::kQwen4W4A4Front32Coeff16Math
         : front32() ? kernels::kQwen4W4A4Front32Math
         : coeff16() ? kernels::coeff16::kMath : kW4A4PhaseMathIdentity;
}
inline bool publish_leaf(ExpertLeaf leaf) noexcept {
    if (!modality_requested() || (leaf != ExpertLeaf::Phase && leaf != ExpertLeaf::Original)) return false;
    modality_leaf.store(leaf, std::memory_order_release);
    return true;
}
inline const char* math_identity() noexcept {
    return modality_requested() ? kModalityMathIdentity
         : front32_coeff16() ? kernels::kQwen4W4A4Front32Coeff16Math
         : front32() ? kernels::kQwen4W4A4Front32Math
         : coeff16() ? kernels::coeff16::kMath
         : config().w4a4_prefill_g32 ? kW4A4PhaseMathIdentity
         : w4a4_g16() ? kernels::kQwen4W4A4G16Math
         : w4a4() ? kernels::kQwen4W4A4Math : kMathIdentity;
}
inline size_t extra_bytes(int64_t layer = kLayerBegin) noexcept {
    return front32() && layer>=0 && layer<8
         ? (coeff16() ? kernels::coeff16::kExpertBytes : kernels::kQwen4W4A4ExpertBytes)-kernels::kQwen4W4A4Iq4XsExpertBytes
         : coeff16() ? kernels::coeff16::kExpertBytes-kernels::kQwen4W4A4OriginalExpertBytes
         : w4a4() ? kernels::kQwen4W4A4ExpertBytes-kernels::kQwen4W4A4OriginalExpertBytes : kExtraBytes;
}
inline uint64_t total_extra_bytes() noexcept {
    uint64_t bytes=0;
    if(requested()) for(int l=layer_begin();l<kLayerEnd;++l) bytes+=256*extra_bytes(l);
    return bytes;
}
inline size_t gu_bytes() noexcept {
    return coeff16() ? kernels::coeff16::kGuBytes
         : w4a4() ? kernels::kQwen4W4A4GuBytes : kernels::kQwen4AffineGuBytes;
}
inline size_t w4a4_down_bytes() noexcept {
    return coeff16() ? kernels::coeff16::kDownBytes : kernels::kQwen4W4A4DownBytes;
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
    if (coeff16()) return w4a4_use_g16(consumer)
        ? (bulk ? kernels::coeff16::gu_g16_bulk4 : kernels::coeff16::gu_g16)
        : (bulk ? kernels::coeff16::gu_g32_bulk4 : kernels::coeff16::gu_g32);
    return w4a4_use_g16(consumer)
        ? (bulk ? kernels::qwen4_w4a4_g16_gu_grouped_bulk4 : kernels::qwen4_w4a4_g16_gu_grouped)
        : (bulk ? kernels::qwen4_w4a4_gu_grouped_bulk4 : kernels::qwen4_w4a4_gu_grouped);
}
inline auto w4a4_swiglu_entry(W4A4Consumer consumer = W4A4Consumer::Decode) noexcept {
    return w4a4_use_g16(consumer) ? kernels::qwen4_w4a4_g16_swiglu_grouped : kernels::qwen4_w4a4_swiglu_grouped;
}
inline auto w4a4_down_entry(bool bulk = false, W4A4Consumer consumer = W4A4Consumer::Decode) noexcept {
    if (coeff16()) return w4a4_use_g16(consumer)
        ? (bulk ? kernels::coeff16::down_g16_bulk4 : kernels::coeff16::down_g16)
        : (bulk ? kernels::coeff16::down_g32_bulk4 : kernels::coeff16::down_g32);
    return w4a4_use_g16(consumer)
        ? (bulk ? kernels::qwen4_w4a4_g16_down_grouped_bulk4 : kernels::qwen4_w4a4_g16_down_grouped)
        : (bulk ? kernels::qwen4_w4a4_down_grouped_bulk4 : kernels::qwen4_w4a4_down_grouped);
}
inline bool selected_layer(int64_t layer) noexcept {
    return requested() && layer >= layer_begin() && layer < kLayerEnd;
}
// Allocation, source validation and slot offsets always use selected_layer().
// Only execution dispatch uses this predicate; original payloads occupy the
// beginning of the same larger slot after a whole-domain rebind.
inline bool active_layer(int64_t layer) noexcept {
    return selected_layer(layer) && active_leaf() == ExpertLeaf::Phase;
}

// Source files and NativeFmt remain original. Resident slots hold the declared
// transformed expert: W4A8 GU plus original down, or complete W4A4. Count the
// increase everywhere; neither profile duplicates an original bank in VRAM.
inline uint64_t cache_blob_bytes(int64_t layer, uint64_t original_bytes) noexcept {
    if (!selected_layer(layer)) return original_bytes;
    return original_bytes <= std::numeric_limits<uint64_t>::max() - extra_bytes(layer)
        ? original_bytes + extra_bytes(layer) : 0;
}

inline bool source_layout_valid(int64_t layer, const kernels::NativeExpertLayout& source) noexcept {
    if (!selected_layer(layer)) return true;
    if (front32()) return kernels::qwen4_w4a4_front32_source_layout(int(layer),source);
    kernels::NativeExpertLayout runtime;
    return kernels::qwen4_affine_runtime_layout(source, runtime);
}

inline bool runtime_layout(int64_t layer, const kernels::NativeExpertLayout& source,
                           kernels::NativeExpertLayout& runtime) noexcept {
    if (!selected_layer(layer)) { runtime = source; return true; }
    if (front32()) {
        if (!kernels::qwen4_w4a4_front32_source_layout(int(layer),source)) return false;
        runtime=source;
    } else if (!kernels::qwen4_affine_runtime_layout(source, runtime)) return false;
    if (w4a4()) {
        runtime.down_off = gu_bytes();
        runtime.bytes = runtime.down_off + w4a4_down_bytes();
    }
    return true;
}

} // namespace strata::core::qwen4_affine_gu
