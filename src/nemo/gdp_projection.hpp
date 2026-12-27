#pragma once

// Included inside nemo::gdp_detail. Only input projections share x; the
// output projection must wait for recurrence and gate normalization.
// Pad the two short matrices so a 16-row CTA never straddles matrices.
constexpr int decay_span = ((heads + 15) / 16) * 16;
constexpr int beta_span = ((steps * heads + 15) / 16) * 16;
constexpr int integer_rows = channels + decay_span + beta_span + nv;
static_assert(nq % 32 == 0 && nk % 32 == 0 && (steps * nv) % 32 == 0 && nv % 32 == 0);

__global__ void project(const void* wq, const void* wk, const void* wv,
                        const void* wd, const void* wb, const void* wg,
                        const float* __restrict__ x,
                        float* qkv, float* decay, float* beta, float* gate) {
    int base = blockIdx.x * q8i::fused_rows;
    const void* w;
    float* y;
    int count;
    if (base < nq) {
        w = wq; y = qkv; count = nq;
    } else if (base < nq + nk) {
        w = wk; y = qkv + nq; count = nk; base -= nq;
    } else if (base < channels) {
        w = wv; y = qkv + nq + nk; count = steps * nv; base -= nq + nk;
    } else if (base < channels + decay_span) {
        w = wd; y = decay; count = heads; base -= channels;
    } else if (base < channels + decay_span + beta_span) {
        w = wb; y = beta; count = steps * heads; base -= channels + decay_span;
    } else {
        w = wg; y = gate; count = nv; base -= channels + decay_span + beta_span;
    }

    q8i::fused<true>(w, x, y, count, base);
}

// One prefill grid for the six projections of the same encoded frames.
// Put the two short matrices last so each large plane starts a fresh stripe.
constexpr int stripe_rows = 256;
static_assert(q8i::tile_outputs == 16 && heads % q8i::batch_rows == 0);
static_assert(nq % stripe_rows == 0 && nk % stripe_rows == 0 && nv % stripe_rows == 0);
// Like the blocked batch kernel, take B at runtime: exposing the three
// strips at compile time risks overlapping their register lifetimes.
// 18 KiB LDS per four-wave CTA permits three CTAs/CU (three waves/SIMD).
__global__ void __launch_bounds__(q8i::batch_threads, 3)
project_batch(const void* wq, const void* wk, const void* wv, const void* wd, const void* wb, const void* wg,
              const q8i::I* a, float* raw, float* d, float* b, float* g, int n, int B) {
    int base = blockIdx.z * stripe_rows + blockIdx.x * q8i::tile_outputs;
    if (base >= integer_rows) return;
    const void* w;
    float* y;
    int count;
    if (base < nq) {
        w = wq; y = raw; count = nq;
    } else if (base < nq + nk) {
        w = wk; y = raw + n * nq; count = nk; base -= nq;
    } else if (base < channels) {
        w = wv; y = raw + n * (nq + nk); count = steps * nv; base -= nq + nk;
    } else if (base < channels + nv) {
        w = wg; y = g; count = nv; base -= channels;
    } else if (base < channels + nv + decay_span) {
        w = wd; y = d; count = heads; base -= channels + nv;
    } else {
        w = wb; y = b; count = steps * heads; base -= channels + nv + decay_span;
    }
    // Slide the last rate tile back eight rows for valid weight reads by
    // every lane at both barriers. Only publish pairs owned by this tile.
    const int start = min(base, count - q8i::tile_outputs);
    q8i::batch_tile<true, true, true>(static_cast<const q8i::I*>(w), a, y, B, count, n, start, base);
}
