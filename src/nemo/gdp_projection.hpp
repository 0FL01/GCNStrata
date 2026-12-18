#pragma once

// Included inside nemo::gdp_detail. Only input projections share x; the
// output projection must wait for recurrence and gate normalization.
const bool fuse_projection = planes && std::getenv("NEMO_GDP_FUSE");
constexpr int projection_rows = channels + heads + steps * heads + nv;

// Eight rows per block for both paths, including decay (24) and beta (72).
// Four waves of two rows normally, two waves of four rows in fast mode 2.
static_assert(nq % 8 == 0 && nk % 8 == 0 && (steps * nv) % 8 == 0 &&
              heads % 8 == 0 && (steps * heads) % 8 == 0 && nv % 8 == 0);

template<int Rows, bool Paired>
__global__ void project(const void* wq, const void* wk, const void* wv,
                        const void* wd, const void* wb, const void* wg,
                        const plane_detail::Inputs* __restrict__ x,
                        float* qkv, float* decay, float* beta, float* gate) {
    using namespace plane_detail;
    static_assert(Rows == 2 || Rows == 4);
    int base = blockIdx.x * 8;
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

    // Each matrix has its own scale tail; base is now matrix-relative.
    constexpr int n = width / 8;
    const auto* q = static_cast<const Octet*>(w);
    const auto* d = reinterpret_cast<const __half*>(q + count * n);
    if constexpr (Rows == 4) {
        stream_four_rows<n, Paired>(q, d, x, y, base);
    } else {
        const int row = base + (threadIdx.x / 64) * Rows;
        project_rows<Rows, 2, Paired>(q, d, x, y, n, row);
    }
}
