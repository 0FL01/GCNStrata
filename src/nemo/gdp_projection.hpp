#pragma once

// Included inside nemo::gdp_detail. Only input projections share x; the
// output projection must wait for recurrence and gate normalization.
const bool fuse_projection = planes && std::getenv("NEMO_GDP_FUSE");
constexpr int projection_rows = channels + heads + steps * heads + nv;

// Four waves per block. Even the two small projections have whole blocks
// at two rows per wave, so matrix selection is uniform across the block.
static_assert(nq % 8 == 0 && nk % 8 == 0 && (steps * nv) % 8 == 0 &&
              heads % 8 == 0 && (steps * heads) % 8 == 0 && nv % 8 == 0);

template<int Rows, int Unroll, bool Digits = false>
__global__ void project(const void* wq, const void* wk, const void* wv,
                        const void* wd, const void* wb, const void* wg,
                        const plane_detail::Inputs* __restrict__ x,
                        float* qkv, float* decay, float* beta, float* gate) {
    using namespace plane_detail;
    int base = blockIdx.x * (4 * Rows);
    const void* w;
    float* y;
    int count;
    if (base < nq) {
        w = wq; y = qkv; count = nq;
    } else if (base < nq + nk) {
        w = wk; y = qkv + nq; count = nk; base -= nq;
    } else if (base < channels) {
        w = wv; y = qkv + nq + nk; count = steps * nv; base -= nq + nk;
    } else if (base < channels + heads) {
        w = wd; y = decay; count = heads; base -= channels;
    } else if (base < channels + heads + steps * heads) {
        w = wb; y = beta; count = steps * heads; base -= channels + heads;
    } else {
        w = wg; y = gate; count = nv; base -= channels + heads + steps * heads;
    }

    if constexpr (Digits) {
        constexpr int cols = width / 32;
        auto* a = reinterpret_cast<const dot_detail::Digits*>(x);
        auto* scale = reinterpret_cast<const float*>(a+cols);
        auto* q = static_cast<const dot_detail::Weight*>(w);
        auto* d = reinterpret_cast<const __half*>(q+count*cols);
        int row = base + threadIdx.x/16, lane = threadIdx.x%16;
        float v = 0;
#pragma unroll 2
        for (int k = lane; k < cols; k += 16) {
            int i = row*cols+k;
            v = dot_detail::update(v,q[i],__half2float(d[i]),a[k],scale[k]);
        }
        v = dot_detail::reduce16(v);
        if (!lane) y[row] = v;
        return;
    }
    // Each matrix has its own scale tail. Match plane_detail::rows exactly,
    // including the per-octet FMA order and descending wave reduction.
    constexpr int n = width / 8;
    const auto* q = static_cast<const Octet*>(w);
    const auto* d = reinterpret_cast<const __half*>(q + count * n);
    const int row = base + (threadIdx.x / 64) * Rows, lane = threadIdx.x % 64;
    float acc[Rows] = {};
#pragma unroll Unroll
    for (int k = lane; k < n; k += 64) {
        Inputs a = x[k];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            int i = (row + r) * n + k;
            Octet v = q[i];
            float dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(float(v[j]), a[j], dot);
            acc[r] = fmaf(__half2float(d[i / 4]), dot, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        for (int delta = 32; delta; delta >>= 1)
            acc[r] += __shfl_down(acc[r], delta, 64);
        if (!lane) y[row + r] = acc[r];
    }
}
