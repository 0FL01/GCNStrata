#pragma once
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core::qwen4_native_composition {
inline constexpr const char* kPhaseRouterMathIdentity = "qwen4-phase-router-f32-ablation-v1";
inline constexpr const char* kMathIdentity = "qwen4-native-body-composition-v1";
inline constexpr const char* kLayoutIdentity = "qwen4-native-body-pp4-resident-v1";
inline constexpr const char* kOriginalDenseMathIdentity = "qwen4-native-body-original-dense-v1";
inline constexpr const char* kOriginalDenseLayoutIdentity = "qwen4-native-body-original-dense-pp4-resident-v1";
// Additional resident bytes relative to the original e12 banks. Experts use
// replacement banks; dense W4 and HC retain their original prompt/source banks.
inline constexpr std::array<uint64_t, 4> kExtraBytesPerOwner = {
    625999872, 1561198592, 1565523968, 621674496};
inline constexpr uint64_t kExtraBytes = 4374396928ULL;
inline constexpr std::array<uint64_t, 4> kOriginalDenseExtraBytesPerOwner = {
    403963904, 1343488000, 1343488000, 403963904};
inline constexpr uint64_t kOriginalDenseExtraBytes = 3494903808ULL;
static_assert(kExtraBytesPerOwner[0] + kExtraBytesPerOwner[1] +
              kExtraBytesPerOwner[2] + kExtraBytesPerOwner[3] == kExtraBytes);
static_assert(kOriginalDenseExtraBytesPerOwner[0] + kOriginalDenseExtraBytesPerOwner[1] +
              kOriginalDenseExtraBytesPerOwner[2] + kOriginalDenseExtraBytesPerOwner[3] == kOriginalDenseExtraBytes);
struct Controls {
    const char* composition = nullptr;
    const char* experts = nullptr;
    const char* hc = nullptr;
    const char* dense = nullptr;
    const char* router = nullptr;
    const char* hc_hpa = nullptr;
    const char* legacy_affine = nullptr;
};
struct Config {
    bool requested = false;
    const char* error = nullptr;
    bool original_dense = false;
};
inline bool is(const char* value, const char* expected) noexcept {
    return value && !std::strcmp(value, expected);
}
inline Config parse(const Controls& c) noexcept {
    if (!c.composition || !*c.composition || is(c.composition, "0")) return {};
    const bool original = is(c.composition, "dense-q8");
    if (!is(c.composition, "1") && !original)
        return {true, "STRATA_Q4_NATIVE_COMPOSITION accepts only 0, 1 or dense-q8"};
    if (!is(c.experts, "g16-g32pp") || !is(c.hc, "2") || !is(c.dense, original ? "0" : "1") ||
        !is(c.router, "1") || !is(c.hc_hpa, "1") ||
        (c.legacy_affine && *c.legacy_affine && !is(c.legacy_affine, "0")))
        return {true, original
            ? "original-dense composition requires explicit W4A4=g16-g32pp, HC_DOT2=2, DENSE_W4=0, ROUTER_F32=1 and HC_HPA_WEIGHTS=1"
            : "native composition requires explicit W4A4=g16-g32pp, HC_DOT2=2, DENSE_W4=1, ROUTER_F32=1 and HC_HPA_WEIGHTS=1", original};
    return {true, nullptr, original};
}
inline const Config& config() noexcept {
    static const Config c = parse({std::getenv("STRATA_Q4_NATIVE_COMPOSITION"),
        std::getenv("STRATA_Q4_W4A4"), std::getenv("STRATA_Q4_HC_DOT2"),
        std::getenv("STRATA_Q4_DENSE_W4"), std::getenv("STRATA_Q4_ROUTER_F32"),
        std::getenv("STRATA_Q4_HC_HPA_WEIGHTS"), std::getenv("STRATA_Q4_AFFINE_GU")});
    return c;
}
inline const char* math_identity(const Config& c) noexcept {
    return c.original_dense ? kOriginalDenseMathIdentity : kMathIdentity;
}
inline const char* layout_identity(const Config& c) noexcept {
    return c.original_dense ? kOriginalDenseLayoutIdentity : kLayoutIdentity;
}
inline uint64_t extra_bytes(const Config& c) noexcept {
    return c.original_dense ? kOriginalDenseExtraBytes : kExtraBytes;
}
inline bool original_dense_requested() noexcept {
    const auto& c = config();
    return c.requested && !c.error && c.original_dense;
}
struct Resolved {
    bool experts = false, experts_phase = false;
    bool hc = false, hc_mixed = false;
    bool dense = false, router = false;
};
// Only the immutable text/legacy-image Phase expert policy can add FP32
// routing without selecting a full body composition. The caller passes
// experts_phase=false for the modality-rebinding variant.
inline bool phase_router(const Config& c, const Resolved& r) noexcept {
    return !c.error && !c.requested && r.experts && r.experts_phase &&
           r.router && !r.hc && !r.dense;
}
inline bool resolved_ok(const Config& c, const Resolved& r) noexcept {
    if (c.error) return false;
    const int count = int(r.experts) + int(r.hc) + int(r.dense) + int(r.router);
    if (!c.requested) return count <= 1 || phase_router(c, r);
    return r.experts && r.experts_phase && r.hc && r.hc_mixed && r.router &&
           r.dense == !c.original_dense;
}
} // namespace strata::core::qwen4_native_composition
