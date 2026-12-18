#pragma once

// Included inside nemo::gdp_detail. Only input projections share x; the
// output projection must wait for recurrence and gate normalization.
const bool fuse_projection = planes && std::getenv("NEMO_GDP_FUSE");
constexpr int projection_rows = channels + heads + steps * heads + nv;

// Eight rows per block for both paths, including decay (24) and beta (72).
// Four waves of two rows normally, two waves of four rows in fast mode 2.
static_assert(nq % 8 == 0 && nk % 8 == 0 && (steps * nv) % 8 == 0 &&
              heads % 8 == 0 && (steps * heads) % 8 == 0 && nv % 8 == 0);

// A quad consumes the same packed scale for each row pair. Give its four
// lanes distinct jobs: even/odd stripe x first/second pair. Three wave loads
// cover all 192 scale words; no scale VMEM dependency in the stripe loop.
template<int Slot>
__device__ __forceinline__ void quad_scale(uint32_t packed, __half* out) {
    static_assert(Slot >= 0 && Slot < 4);
    uint32_t both = __builtin_amdgcn_mov_dpp(packed, Slot * 0x55, 15, 15, false);
    __builtin_memcpy(out, &both, sizeof(both));
}

struct ProjectionSlice {
    plane_detail::Inputs a;
    plane_detail::Pair lo, hi;
};

__device__ __forceinline__ ProjectionSlice projection_slice(const plane_detail::Pair* q,
        const plane_detail::Inputs* x, int k) {
    return {x[k], q[k], q[k + width / 8]};
}

__device__ __forceinline__ void project_quads(const plane_detail::Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const plane_detail::Inputs* __restrict__ x,
        float* __restrict__ y, int base) {
    using namespace plane_detail;
    constexpr int n = width / 8;
    static_assert(n == 6 * 64);
    const int lane = threadIdx.x % 64;
    const int row = base + 4 * __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    q += (row / 2) * n;
    d += (row / 2) * (n / 4);
    const int slot = lane / 4 + (lane & 1) * (n / 4) + ((lane >> 1) & 1) * 16;
    const uint32_t scales[3] = {d[slot], d[slot + 32], d[slot + 64]};
    float acc[4] = {};
    ProjectionSlice current = projection_slice(q, x, lane);
#pragma unroll
    for (int t = 0; t < 6; ++t) {
        ProjectionSlice next;
        if (t < 5) next = projection_slice(q, x, lane + (t + 1) * 64);
        __builtin_amdgcn_sched_barrier(0);
        __half scale[4];
        if (t & 1) {
            quad_scale<2>(scales[t / 2], scale);
            quad_scale<3>(scales[t / 2], scale + 2);
        } else {
            quad_scale<0>(scales[t / 2], scale);
            quad_scale<1>(scales[t / 2], scale + 2);
        }
        const Octet v[4] = {current.lo.lo, current.lo.hi, current.hi.lo, current.hi.hi};
        float dot[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                dot[r] = fmaf(float(v[r][j]), current.a[j], dot[r]);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[r] = fmaf(__half2float(scale[r]), dot[r], acc[r]);
        if (t < 4) __builtin_amdgcn_sched_barrier(0);
        if (t < 5) current = next;
    }
    store_tile(acc, y, row, lane);
}

template<int Rows>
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
    const auto* q = static_cast<const Pair*>(w);
    const auto* d = scale_tail(q, count, n);
    if constexpr (Rows == 4) {
        project_quads(q, d, x, y, base);
    } else {
        const int row = base + (threadIdx.x / 64) * Rows;
        project_rows(q, d, x, y, n, row);
    }
}
