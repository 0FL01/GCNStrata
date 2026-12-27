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

// K96: one float4 per lane, one CTA per 24 rows. Even decay and beta
// are whole CTAs, so every lane can request weights before packing x.
constexpr int drive_rows = 24;
static_assert(nq % drive_rows == 0 && nk % drive_rows == 0 && nv % drive_rows == 0 && heads % drive_rows == 0);

__global__ void __launch_bounds__(drive_rows * 32)
project_drive(const void* wq, const void* wk, const void* wv,
              const void* wd, const void* wb, const void* wg,
              const float* __restrict__ x, float* __restrict__ raw) {
    constexpr int K = 96;
    static_assert(drive_rows * 32 == K * 8);
    const int id = threadIdx.x, lane = id % 32;
    const q8i::F v = reinterpret_cast<const q8i::F*>(x)[id];
    __builtin_amdgcn_sched_barrier(0);

    const int base = blockIdx.x * drive_rows;
    const void* matrix;
    int start, count;
    if (base < nq) {
        matrix = wq; start = 0; count = nq;
    } else if (base < nq + nk) {
        matrix = wk; start = nq; count = nk;
    } else if (base < channels) {
        matrix = wv; start = nq + nk; count = steps * nv;
    } else if (base < channels + heads) {
        matrix = wd; start = channels; count = heads;
    } else if (base < token_words - nv) {
        matrix = wb; start = channels + heads; count = steps * heads;
    } else {
        matrix = wg; start = token_words - nv; count = nv;
    }
    const auto* w = static_cast<const q8i::I*>(matrix);
    const int row = base + id / 32, S = count * K;
    q8i::I lo[3], hi[3];
    __half ds[3];
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int j = (row - start) * K + lane + 32 * p;
        lo[p] = w[j];
        hi[p] = w[S + j];
        ds[p] = reinterpret_cast<const __half*>(w + 2 * S)[j];
    }
    // Keep x first in the VMEM queue; only x is needed to start encoding.
    __builtin_amdgcn_sched_barrier(0);
    __shared__ q8i::I a[2 * K];
    __shared__ float sc[K];
    unsigned q; float s;
    q8i::byte_digits(v, q, s);
    reinterpret_cast<unsigned*>(a)[id] = q;
    if (!(id % 8)) sc[id / 8] = s;
    __syncthreads();
    float z = 0;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k = lane + 32 * p;
        z = q8i::update(lo[p], hi[p], __half2float(ds[p]), a[2 * k], a[2 * k + 1], sc[k], z);
    }
    z = q8i::leader_sum<true>(z);
    if (!lane) raw[row] = z;
}
