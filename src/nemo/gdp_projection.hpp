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

// 24 rows x 32 lanes = exactly one float4 per lane for the 3072-wide input.
// Even the scalar banks are whole tiles. No padded rows or second encode pass.
constexpr int motor_rows = 24, motor_threads = motor_rows * 32;
static_assert(nq % motor_rows == 0 && nk % motor_rows == 0 && (steps * nv) % motor_rows == 0 &&
              heads % motor_rows == 0 && nv % motor_rows == 0);

inline bool motor_enabled() {
    static const bool enabled = [] {
        const char* p = std::getenv("NEMO_D19_MOTOR");
        return p && p[0] == '1' && !p[1];
    }();
    return enabled;
}

__global__ void __launch_bounds__(motor_threads)
motor(const void* wq, const void* wk, const void* wv, const void* wd, const void* wb, const void* wg,
      const float* __restrict__ x, float* __restrict__ raw) {
    using q8i::I;
    constexpr int K = 96;
    static_assert(motor_threads == 8 * K);
    const int base = blockIdx.x * motor_rows;
    const void* bank;
    int start, rows;
    if (base < nq) {
        bank = wq; start = 0; rows = nq;
    } else if (base < nq + nk) {
        bank = wk; start = nq; rows = nk;
    } else if (base < channels) {
        bank = wv; start = nq + nk; rows = steps * nv;
    } else if (base < channels + heads) {
        bank = wd; start = channels; rows = heads;
    } else if (base < channels + (1 + steps) * heads) {
        bank = wb; start = channels + heads; rows = steps * heads;
    } else {
        bank = wg; start = token_words - nv; rows = nv;
    }
    const auto* w = static_cast<const I*>(bank);
    const int id = threadIdx.x, lane = id % 32, row = base + id / 32, span = rows * K;
    const auto v = reinterpret_cast<const q8i::F*>(x)[id];
    __builtin_amdgcn_sched_barrier(0);
    I lo[3], hi[3];
    __half scale[3];
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int j = (row - start) * K + lane + 32 * p;
        lo[p] = w[j];
        hi[p] = w[span + j];
        scale[p] = reinterpret_cast<const __half*>(w + 2 * span)[j];
    }
    __builtin_amdgcn_sched_barrier(0);
    // Split each G32 into two contiguous int4 planes, like the weights.
    // Consumers read consecutive vectors rather than every other vector.
    // Offset the second plane by 16 banks so the two halves of each
    // producer group also write disjoint banks within a 32-lane beat.
    constexpr int pitch = K + 4;
    __shared__ I a[pitch + K];
    __shared__ float sc[K];
    unsigned q;
    float sv;
    q8i::byte_digits(v, q, sv);
    reinterpret_cast<unsigned*>(a)[(id / 8) * 4 + id % 4 + (id & 4) * pitch] = q;
    if (!(id % 8)) sc[id / 8] = sv;
    __syncthreads();
    float z = 0;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k = lane + 32 * p;
        z = q8i::update(lo[p], hi[p], __half2float(scale[p]), a[k], a[pitch + k], sc[k], z);
    }
    z = q8i::leader_sum<true>(z);
    if (!lane) raw[row] = z;
}

inline void launch_project(const void* wq, const void* wk, const void* wv,
                           const void* wd, const void* wb, const void* wg,
                           const float* x, float* raw, hipStream_t s) {
    if (motor_enabled()) {
        motor<<<token_words / motor_rows, motor_threads, 0, s>>>(wq, wk, wv, wd, wb, wg, x, raw);
    } else {
        project<<<integer_rows / q8i::fused_rows, 512, 0, s>>>(
            wq, wk, wv, wd, wb, wg, x, raw, raw + channels, raw + channels + heads, raw + token_words - nv);
    }
}
