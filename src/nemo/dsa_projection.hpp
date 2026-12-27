#pragma once

constexpr int cache_rows = 2*dim + idim, dense_rows = cache_rows + heads*dim;

// The grid ends after index K (MTP append), Q (dense), or index weights
// (sparse). Each matrix starts on a block boundary and owns its scale tail.
template<bool append_only>
__global__ void project(const void* wk, const void* wv, const void* wik,
                        const void* wq, const void* wiq, const void* wiw,
                        const float* x, const float* qin, float* kv, float* ik,
                        float* q, float* iq, float* iw) {
    constexpr int block = q8i::fused_rows;
    static_assert(dim % block == 0 && idim % block == 0 && ih % 2 == 0);
    int base = blockIdx.x * block;
    const void* w;
    float* y;
    int count;
    if (base < dim) {
        w = wk; y = kv; count = dim;
    } else if (base < 2*dim) {
        w = wv; y = kv + dim; count = dim; base -= dim;
    } else if (append_only || base < cache_rows) {
        w = wik; y = ik; count = idim; base -= 2*dim;
    } else if (base < dense_rows) {
        w = wq; y = q; count = heads*dim; base -= cache_rows;
    } else if (base < dense_rows + ih*idim) {
        w = wiq; y = iq; count = ih*idim; base -= dense_rows;
        x = qin; // Only index Q consumes normalized activations.
    } else {
        w = wiw; y = iw; count = ih; base -= dense_rows + ih*idim;
    }
    q8i::fused<true>(w, x, y, count, base);
}
