#pragma once
#include "agnes.hpp"

namespace agnes {
// Synchronous: device logits [n,V] -> host IDs [n], 1 <= n <= 8.
// Rank by descending logit then ascending ID. Temperature zero is greedy;
// k=0 keeps the vocabulary. Apply nucleus truncation after top-k softmax.
// draw counts committed generated tokens, independent of prompt and proposals.
struct Candidates { int id[16]; float score[16]; };
void top16(Run r,const float* logits,Candidates* out);
void sample(Run r, const float* logits, float temp, int top_k, float top_p,
            uint64_t seed, uint64_t draw, int* ids);
}
