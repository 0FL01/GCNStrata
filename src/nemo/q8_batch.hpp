#pragma once

// Dense projections use the same Q8I weight layout for prefill and decode.
inline void q8_batch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    q8i::project(w, x, y, in, out, n, s, true);
}
