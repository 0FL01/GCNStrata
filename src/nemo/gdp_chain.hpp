#pragma once
// Included inside nemo::gdp_detail. Lab NEMO_GDP_CHAIN=1|2, one decode row.
//
// Stock: prepare -> recurrence with gate norm -> output projection, three
// launches that take 25 us alone for about 6 us of memory traffic.
//   1: prepare moves into the recurrence. Each group convolves and normalizes
//      the K and Q vectors of its own head, so nothing waits for anything.
//   2: the output projection joins the same launch and waits as in chain.hpp.
//
// The 24-group fusion rejected in D5 needed 16 free waves on one compute unit
// and chained its loads. Here a group is 4 waves and every operand is requested
// before any is used.
constexpr int chain_side = 16;                      // value rows, or output rows, per group
constexpr int chain_split = dv / chain_side;        // groups per head
constexpr int chain_steps = heads * chain_split;
constexpr int chain_outs = width / chain_side;
static_assert(chain_split == 4 && chain_side * 16 == 256 && (steps + 1) * dk == 2 * 256);

__device__ __forceinline__ float chain_read(const float* p) {
    return __uint_as_float(__hip_atomic_load(reinterpret_cast<const unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}

// Logical columns XOR 8, 4, 2, 1 under dpp_column, as in quad_step.
__device__ __forceinline__ float chain_column(float z) {
#if defined(__gfx906__)
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x140, 15, 15, false));
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x141, 15, 15, false));
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x4e, 15, 15, false));
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0xb1, 15, 15, false));
#else
    for (int m = 8; m; m >>= 1) z += __shfl_xor(z, m, 16);
#endif
    return z;
}

// Operands of one convolution. Loading and use are separate on purpose.
struct Taps {
    float a, b, c, x, w[4];
    __device__ __forceinline__ void load(const float* history, const float* raw, const float* weights) {
        a = history[0];
        b = history[channels];
        c = history[2 * channels];
        x = raw[0];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = weights[j];
    }
    __device__ __forceinline__ float run() const { return filter4(a, b, c, x, w); }
};

// qkv, decay and beta keep the raw projections: only this group's copies are
// transformed. history and next, state and to may be the same bank.
template<bool Out>
__global__ void __launch_bounds__(256)
fused_step(const float* __restrict__ qw, const float* __restrict__ kw, const float* __restrict__ vw,
           const float* __restrict__ a_log, const float* __restrict__ dt_bias,
           const float* __restrict__ gate, const float* __restrict__ weight,
           const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ beta,
           const float* state, float* to, const float* history, float* next, float* output,
           const q8i::I* __restrict__ wo, float* y, unsigned* words, unsigned first, unsigned target) {
    constexpr int kq_words = (steps + 1) * dk;
    int job = blockIdx.x;
    if constexpr (Out) {
        __shared__ q8i::I code[2 * (nv / 32)];
        __shared__ float scale[nv / 32];
        job = chain_job(words, first);
        if (job >= chain_steps) {
            chain_rows<nv / 32, width, 2, q8i::Plain, true>(wo, reinterpret_cast<const q8i::F*>(output), y,
                                                            (job - chain_steps) * chain_side, code, scale, words, target);
            return;
        }
    }
    __shared__ float kq[kq_words];            // K0 K1 K2 Q of this head, normalized
    __shared__ float vs[steps * chain_side];  // this group's values, one row per step
    __shared__ int last;
    const int t = threadIdx.x, lane = t % 64, wave = t / 64;
    const int h = job / chain_split, base = job % chain_split * chain_side, row = base + t / 16;
    int l = t % 16;
#if defined(__gfx906__)
    l = dpp_column(l);
#endif
    const int i = (h * dv + row) * dk + l;

    // One wave per K or Q vector, two elements per lane, exactly as in prepare.
    const bool key = wave < steps;
    const int e = (key ? nq + (h * steps + wave) * dk : h * dk) + lane;
    const float* taps = key ? kw + 4 * (e - nq) : qw + 4 * e;
    Taps p, q, v;
    p.load(history + e, qkv + e, taps);
    q.load(history + e + 64, qkv + e + 64, taps + 4 * 64);
    const bool value = t < steps * chain_side;
    if (value) {
        const int j = (h * steps + t / chain_side) * dv + base + t % chain_side;
        v.load(history + nq + nk + j, qkv + nq + nk + j, vw + 4 * j);
    }
    float gv = 0, gw = 0;
    if (t < 64) { gv = gate[h * dv + t]; gw = weight[h * dv + t]; }
    float a[8], b[steps];
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = state[i + 16 * j];
#pragma unroll
    for (int u = 0; u < steps; ++u) b[u] = beta[h * steps + u];
    const float raw_decay = decay[h], bias = dt_bias[h], rate = a_log[h];
    __builtin_amdgcn_sched_barrier(0);

    {
        const float a = p.run(), b = q.run();
        float inv = rsqrtf(sum64(a * a + b * b) + 1e-6f);
        if (!key) inv *= 0.08838834764831844f; // 1/sqrt(128)
        kq[wave * dk + lane] = a * inv;
        kq[wave * dk + lane + 64] = b * inv;
    }
    if (value) vs[t] = v.run();
#pragma unroll
    for (int u = 0; u < steps; ++u) b[u] = sigmoid(b[u]);
    float keep;
    {
        const float z = raw_decay + bias;
        const float dt = z > 20.0f ? z : log1pf(expf(z));
        keep = expf(-expf(rate) * dt);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = a[j] * keep;
    __syncthreads();

    float out = 0;
#pragma unroll
    for (int u = 0; u <= steps; ++u) {
        float k[8], x[4];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = kq[u * dk + l + 16 * j];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = fmaf(a[j], k[j], a[j + 4] * k[j + 4]);
        const float z = chain_column((x[0] + x[2]) + (x[1] + x[3]));
        if (u == steps) out = z;
        else {
            const float d = b[u] * (vs[u * chain_side + t / 16] - z);
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = fmaf(k[j], d, a[j]);
        }
    }

    // Rows first, as in route_raw; the output projection may be waiting. The
    // state goes out afterwards and only has to land before the launch ends.
    if (!l) output[h * dv + row] = out;
    __threadfence();
    __syncthreads();
    if (!t) last = atomicAdd(words + chain_parts + h, 1u) % chain_split == chain_split - 1;
    __syncthreads();
    const bool closing = __builtin_amdgcn_readfirstlane(last) != 0;
    if (closing) {
        __threadfence();
        if (t < 64) {
            const float raw = chain_read(output + h * dv + t);
            float z = raw * (gv * sigmoid(gv));
            output[h * dv + t] = z * rsqrtf(sum64(z * z) / 64 + 1e-5f) * gw;
        }
        if constexpr (Out) chain_publish(words);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) to[i + 16 * j] = a[j];
    if (!closing) return;

    // The other three groups of this head have used its history, so the shift
    // may happen in place. Each channel has one owner that reads before it writes.
    constexpr int span = kq_words + steps * dv, rounds = (span + 255) / 256;
    float old[rounds][3];
    int at[rounds];
#pragma unroll
    for (int r = 0; r < rounds; ++r) {
        const int n = t + 256 * r;
        at[r] = n < steps * dk ? nq + h * steps * dk + n
              : n < kq_words ? h * dk + n - steps * dk
              : nq + nk + h * steps * dv + n - kq_words;
        if (n < span) {
            old[r][0] = history[at[r] + channels];
            old[r][1] = history[at[r] + 2 * channels];
            old[r][2] = qkv[at[r]];
        }
    }
#pragma unroll
    for (int r = 0; r < rounds; ++r) if (t + 256 * r < span) {
#pragma unroll
        for (int j = 0; j < 3; ++j) next[at[r] + j * channels] = old[r][j];
    }
}
