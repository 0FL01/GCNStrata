#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/dflash_tap_cache.hpp"
#include <cstring>

namespace strata::program::wrap_wave {
// read_part can force the ordinary checkpoint's plan before consulting the
// fresh planner. Reject even if more checks (alignment, pipe) might disqualify
// it later. A periodic checkpoint in a segment starting at zero counts too.
inline bool cold_segment(const core::ConversationCheckpoint::PromptPlan& plan, int64_t end) {
    return plan.chunk <= 0 || plan.to != end;
}

inline bool fresh_taps(int64_t prompt, int64_t checkpoint) {
    // sink_begin invalidates all tags on checkpoint restore. Never rely on
    // rejected/speculative rows or on the previous request's live ownership.
    return checkpoint > 0 && prompt - checkpoint >= core::DflashTapCarry::kMaxRows + 16;
}

inline bool completed(const char* finish, bool cancelled, bool nonfinite, bool stopped, bool flushed) {
    return !cancelled && !nonfinite && !stopped && flushed &&
           (!std::strcmp(finish, "stop") || !std::strcmp(finish, "length"));
}
}  // namespace strata::program::wrap_wave
