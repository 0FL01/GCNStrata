#pragma once

// Included inside nemo::dsa_detail. Raw Q8 keeps its own path.
const bool fuse_projection = planes && [] {
    const char* value = std::getenv("NEMO_DSA_FUSE");
    return value && value[0] == '1' && !value[1];
}();
constexpr int cache_rows = 2*dim + idim, dense_rows = cache_rows + heads*dim;

// The grid ends after index K (MTP append), Q (dense), or index weights
// (sparse). Each matrix starts on a block boundary and owns its scale tail.
template<bool append_only, int Rows, bool Striped>
__global__ void project(const void* wk, const void* wv, const void* wik,
                        const void* wq, const void* wiq, const void* wiw,
                        const float* x, const float* qin, float* kv, float* ik,
                        float* q, float* iq, float* iw) {
    using namespace plane_detail;
    constexpr int block = 4*Rows, n = width/8;
    static_assert(dim % block == 0 && idim % block == 0 && ih % Rows == 0);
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
    const int row = base + (threadIdx.x / 64)*Rows, lane = threadIdx.x % 64;
    if (row >= count) return; // Two idle waves in the four-row weight block.

    // Match plane_detail::rows: lane-local octets, scale FMA, descending tree.
    const auto* bytes = static_cast<const Octet*>(w);
    const auto* scales = reinterpret_cast<const __half*>(bytes + count*n);
    const auto* inputs = reinterpret_cast<const Inputs*>(x);
    float acc[Rows] = {};
#pragma unroll 2
    for (int k = lane; k < n; k += 64) {
        Inputs a = inputs[k];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            int i = (row+r)*n + k;
            Octet v = bytes[slot<32,Striped>(i)];
            float dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(float(v[j]), a[j], dot);
            acc[r] = fmaf(__half2float(scales[slot<8,Striped>(i/4)]), dot, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        for (int delta = 32; delta; delta >>= 1)
            acc[r] += __shfl_down(acc[r], delta, 64);
        if (!lane) y[row+r] = acc[r];
    }
}
