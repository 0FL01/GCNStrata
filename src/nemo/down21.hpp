#pragma once
// Included inside nemo after q8i.hpp. Singleton Down only.
namespace down21 {
using q8i::F;
using q8i::I;

// 119 CTAs for 60 CUs: two groups of 13 waves fit the grid almost
// exactly. The final CTA still needs all its producers at the barrier.
constexpr int waves = 13, threads = 64 * waves, rows = 3072;

template<int K>
__global__ void __launch_bounds__(threads)
project(const I* __restrict__ w, const F* __restrict__ x, float* __restrict__ y) {
    static_assert(K == 128 || K == 384);
    constexpr int plane = rows * K;
    __shared__ I a[2 * K];
    __shared__ float sc[K];
    const int id = threadIdx.x, lane = id % 32, row = blockIdx.x * (2 * waves) + id / 32;
    const auto* scales = reinterpret_cast<const __half*>(w + 2 * plane);
    // Only one weight triplet lives across the encode. Clamp the tail
    // before prefetch; these waves exit immediately after the barrier.
    const int first = (row < rows ? row : 0) * K + lane;
    const F v = x[id];
    const I lo = w[first], hi = w[plane + first];
    const __half dw = scales[first];
#pragma unroll
    for (int i = id; i < 8 * K; i += threads) {
        const F u = i == id ? v : x[i];
        unsigned q; float s;
        if constexpr (K == 128) q8i::byte_digits(u, q, s);
        else q8i::digits(u, q, s);
        reinterpret_cast<unsigned*>(a)[i] = q;
        if (!(i % 8)) sc[i / 8] = s;
    }
    __syncthreads();
    if (row >= rows) return;
    float z = q8i::update(lo, hi, __half2float(dw), a[2 * lane], a[2 * lane + 1], sc[lane], 0.f);
#pragma clang loop unroll_count(K == 128 ? 3 : 2)
    for (int k = lane + 32; k < K; k += 32) {
        const int j = row * K + k;
        z = q8i::update(w[j], w[plane + j], __half2float(scales[j]), a[2 * k], a[2 * k + 1], sc[k], z);
    }
    z = q8i::leader_sum<K == 128>(z);
    if (!lane) y[row] = z;
}

template<int K>
inline void launch(const void* w, const float* x, float* y, hipStream_t s) {
    constexpr int grid = (rows + 2 * waves - 1) / (2 * waves);
    project<K><<<grid, threads, 0, s>>>(static_cast<const I*>(w), reinterpret_cast<const F*>(x), y);
}
} // namespace down21
