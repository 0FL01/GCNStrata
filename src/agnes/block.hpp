#pragma once
#include "moe.hpp"

namespace agnes {
// Layer prefix. PLE is separate; state belongs exclusively to GDN or QSA.
void block(Run r, Weights w, int layer, float* hc, void* state, int capacity, Bank gu, Bank down);
// Language model prefix. No additional final RMSNorm.
void mixer(Run r, Weights w, const float* hc, float* x);
void tap(Run r, const float* hc, float* taps, int index);
// Layer 1 prefix. Snapshot the entire buffer together with the position.
size_t ple_bytes();
void ple(Run r, Weights w, float* hc, void* state, const float* embeddings);
} // namespace agnes
