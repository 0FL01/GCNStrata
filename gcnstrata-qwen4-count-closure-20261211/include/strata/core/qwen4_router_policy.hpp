#pragma once
#include <cstdlib>
#include <cstring>

namespace strata::core::qwen4_router {
inline constexpr const char* math_identity = "qwen4-router-f32-softmax-top8-v1";
// Process immutable. The public program rejects invalid controls before model
// allocation; all captured prompt/T1/verifier graphs retain this same choice.
inline int parse(const char* value) {
    if (!value || !*value || std::strcmp(value, "0") == 0) return 0;
    return std::strcmp(value, "1") == 0 ? 1 : -1;
}
inline int mode() {
    static const int value = parse(std::getenv("STRATA_Q4_ROUTER_F32"));
    return value;
}
inline bool enabled() { return mode() == 1; }
} // namespace strata::core::qwen4_router
