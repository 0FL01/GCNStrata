#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core {
// Whole-stage microbatches within one already-proposed verifier window.
// Invalid values remain requested so startup rejects them instead of silently
// selecting the ordinary runtime. No prediction of a later window is involved.
inline int qwen4_micro_pipeline_setting() {
    const char* value = std::getenv("STRATA_Q4_MICROPIPE");
    if (!value || !std::strcmp(value, "0")) return 0;
    if (!std::strcmp(value, "2")) return 2;
    if (!std::strcmp(value, "4")) return 4;
    return -1;
}
inline bool qwen4_micro_pipeline_requested() { return qwen4_micro_pipeline_setting() != 0; }
constexpr int qwen4_micro_pipeline_groups(int T, int setting) {
    // Keep at least two rows per group; one-row groups gave no narrow gain.
    const int useful_groups = T >= 4 ? T / 2 : 1;
    return useful_groups < setting ? useful_groups : setting;
}
constexpr int qwen4_micro_pipeline_begin(int T, int G, int group) {
    return (T * group + G - 1) / G;
}

// GPU0 only: [0,3) precedes the first QSA. Rejoin the original first
// group at layer 3; no extra handoffs or repartitioning on later owners.
constexpr int kEarlyLayers = 3;
inline int qwen4_early_setting(const char* v) {
    if (!v || !std::strcmp(v, "0")) return 0;
    if (!std::strcmp(v, "serial")) return 1;
    if (!std::strcmp(v, "overlap")) return 2;
    return -1;
}
inline int qwen4_early_setting() {
    return qwen4_early_setting(std::getenv("STRATA_Q4_EARLY"));
}
constexpr int qwen4_early_begin(int group, int layer, int ordinary) {
    return group == 0 && layer < kEarlyLayers ? 1 : ordinary;
}

// A failed device sync must leave this live: no staging reuse is safe.
// A successful sync with a route error releases ownership but cannot resume.
struct Qwen4EarlyPrefix {
    enum class State { Idle, Live, Ready } state = State::Idle;
    int32_t token = -1;
    int64_t pos = -1;
    bool idle() const { return state == State::Idle; }
    bool live() const { return state == State::Live; }
    void submitted(int32_t x, int64_t p) { token = x; pos = p; state = State::Live; }
    void drained(bool valid) { state = valid ? State::Ready : State::Idle; }
    bool consume(int32_t x, int64_t p, int rows, bool& resume) {
        resume = false;
        if (live()) return false;
        if (idle()) return true;
        state = State::Idle;
        if (token != x || pos != p) return false;
        resume = rows > 1; // T1 must run the normal self-commit path
        return true;
    }
};
} // namespace strata::core
