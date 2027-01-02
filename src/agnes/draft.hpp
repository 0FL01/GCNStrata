#pragma once
#include "agnes.hpp"

namespace agnes {
// Zero-based logical layer outputs (inputs to 6,16,34,44,54), before
// attention preparation/PLE. Mean all four residual streams, no RMSNorm.
constexpr int DRAFT_TAPS[] = {5,15,33,43,53};
constexpr int DRAFT_WINDOW=2048, DRAFT_LIMIT=262144, DRAFT_BLOCK=8;

// One device allocation, no initialization needed. Caller owns positions:
// append ONLY committed taps [r.n,5,H] FP32 device at absolute r.pos.
// To reset/re-prefill for position p, append [max(0,p-2048),p) in order.
// No calls required beyond DRAFT_LIMIT. Use one ordered stream per state.
size_t draft_bytes();
size_t draft_history_bytes(); // compact, persistent ring prefix of draft_bytes()
void draft_append(Run r, Weights w, void* state, const float* taps);

// r.pos = number of committed tokens, anchor is the next token, r.n =
// requested block width INCLUDING anchor (1..8). Returns number of proposed
// IDs written to host ids[0..6], excluding anchor; zero for AR fallback.
// Synchronous on success; never mutates committed context. embeddings is
// host BF16 [V,H]. w.prefix=""; all 2D projections including kernel_projection
// are Mat, all other consumed weights FP32 vec. Selector matrices are raw BF16.
// Shared-counter proposals may use the target sampler on draft logits.
// This must never advance the target counter before verification.
struct Proposal {
    float temperature,top_p;
    int top_k;
    uint64_t seed,draw;
};
int draft_propose(Run r, Weights w, void* state, Mat lm_head,
                  const uint16_t* embeddings, int anchor, int* ids, const Proposal* shared=nullptr);
}
