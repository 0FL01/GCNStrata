#pragma once

// Logical columns XOR 8, 4, 2, 1 under dpp_column.
__device__ __forceinline__ float column_sum(float z) {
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

// One raw channel per owner, including the three history stores. The two
// banks may be identical; no other lane needs the old samples.
struct Tap4 {
    float a, b, c, x;
    float4 w;

    __device__ __forceinline__ Tap4(const float* history, const float* raw, int i, const float* taps)
        : a(history[i]), b(history[channels + i]), c(history[2 * channels + i]), x(raw[i]),
          w(*reinterpret_cast<const float4*>(taps)) {}

    struct Pending {
        float b, c, x;
        __device__ __forceinline__ void publish(float* dst) const {
            dst[0] = b;
            dst[channels] = c;
            dst[2 * channels] = x;
        }
    };
    __device__ __forceinline__ Pending pending() const { return {b, c, x}; }

    __device__ __forceinline__ float filtered() const {
        const float weights[] = {w.x, w.y, w.z, w.w};
        return filter4(a, b, c, x, weights);
    }

    __device__ __forceinline__ float advance(float* dst) const {
        pending().publish(dst);
        return filtered();
    }
};

// Keep the matrix requests behind each producer's critical loads, but
// outstanding during its transcendental / reduction chain.
__device__ __forceinline__ void load_rows(float (&a)[8], const float* src) {
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = src[16 * j];
    __builtin_amdgcn_sched_barrier(0);
}

inline bool motor2_enabled() {
    static const bool enabled = [] {
        const char* p = std::getenv("NEMO_D19_MOTOR2");
        return p && p[0] == '1' && !p[1];
    }();
    return enabled;
}

// Two independent value rows share each K/Q load. Keep the per-row sum64
// tree intact: the low product is fused, then XOR 32 and 16 are local.
__device__ __forceinline__ void paired_rows(float (&a)[8], float (&b)[8], int r, int l,
                                            const float* kq, const float* values,
                                            const float* rates, float* rows) {
    const float keep = rates[steps];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        a[j] *= keep;
        b[j] *= keep;
    }
#pragma unroll
    for (int u = 0; u <= steps; ++u) {
        // Bound the live key window to two passes on a 1024-thread CTA.
        if (u == 2) __builtin_amdgcn_sched_barrier(0);
        float k[8], x[4], y[4];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = kq[u * dk + l + 16 * j];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = fmaf(a[j], k[j], a[j + 4] * k[j + 4]);
            y[j] = fmaf(b[j], k[j], b[j + 4] * k[j + 4]);
        }
        const float p = column_sum((x[0] + x[2]) + (x[1] + x[3]));
        const float q = column_sum((y[0] + y[2]) + (y[1] + y[3]));
        if (u == steps) {
            if (!l) {
                rows[r] = p;
                rows[r + dv / 2] = q;
            }
        } else {
            const float dx = rates[u] * (values[u * dv + r] - p);
            const float dy = rates[u] * (values[u * dv + r + dv / 2] - q);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                a[j] = fmaf(k[j], dx, a[j]);
                b[j] = fmaf(k[j], dy, b[j]);
            }
        }
    }
}

// 16 wave64s per head. The first eight produce all recurrence operands
// (708 LDS words), wave 8 owns the gate and final norm. All sixteen then
// update four rows each. In Split, waves 8..15 instead own all matrix
// traffic, waves 1..7 retire history during their work and wave 7 gates.
// No workgroup ever consumes another's history.
template<bool Split>
__global__ void __launch_bounds__(1024)
head_step(const float* state, float* dst, const float* history, float* next,
           const float* __restrict__ raw, const float* __restrict__ qw,
           const float* __restrict__ kw, const float* __restrict__ vw,
           const float* __restrict__ decay, const float* __restrict__ beta,
           const float* __restrict__ a_log, const float* __restrict__ dt_bias,
           const float* __restrict__ gate, const float* __restrict__ weight, float* output) {
    static_assert(dv == 64 && dk == 128 && steps == 3);
    __shared__ float kq[(steps + 1) * dk], values[steps * dv], rates[steps + 1];
    const int t = threadIdx.x, h = blockIdx.x, lane = t % 64;
    const int wave = __builtin_amdgcn_readfirstlane(t / 64);
    const int r = Split ? (t / 16) % (dv / 2) : t / 16;
    int l = t % 16;
#if defined(__gfx906__)
    l = dpp_column(l);
#endif
    const int i = (h * dv + r) * dk + l;
    constexpr int half_bank = (dv / 2) * dk;
    float a[8], second[8], gv = 0, gw = 0;
    Tap4::Pending low, high;
    int first = 0;
    if (wave == 0) {
        // Lanes 0..2 produce beta, lane 0 also produces keep.
        float b = 0;
        if (lane < steps) b = beta[h * steps + lane];
        const float d = decay[h], bias = dt_bias[h], log_rate = a_log[h];
        if constexpr (!Split) load_rows(a, state + i);
        if (lane < steps) rates[lane] = sigmoid(b);
        if (!lane) {
            const float z = d + bias;
            const float dt = z > 20.0f ? z : log1pf(expf(z));
            rates[steps] = expf(-expf(log_rate) * dt);
        }
    } else if (wave <= steps + 1) {
        // K0,K1,K2,Q in consumption order. Exactly one normalization each.
        const int u = wave - 1;
        const int j = (u == steps ? h : h * steps + u) * dk + lane;
        const int channel = (u == steps ? 0 : nq) + j;
        const float* w = (u == steps ? qw : kw) + 4 * j;
        const Tap4 lo(history, raw, channel, w), hi(history, raw, channel + 64, w + 4 * 64);
        if constexpr (!Split) load_rows(a, state + i);
        float x, y;
        if constexpr (Split) {
            first = channel;
            low = lo.pending(); high = hi.pending();
            x = lo.filtered(); y = hi.filtered();
        } else {
            x = lo.advance(next + channel); y = hi.advance(next + channel + 64);
        }
        float inv = rsqrtf(sum64(x * x + y * y) + 1e-6f);
        if (u == steps) inv *= 0.08838834764831844f;
        kq[u * dk + lane] = x * inv;
        kq[u * dk + lane + 64] = y * inv;
    } else if (wave <= 2 * steps + 1) {
        const int offset = (wave - steps - 2) * dv + lane;
        const int j = h * steps * dv + offset, channel = nq + nk + j;
        const Tap4 v(history, raw, channel, vw + 4 * j);
        if constexpr (!Split) load_rows(a, state + i);
        if constexpr (Split) {
            if (wave == 7) { gv = gate[h * dv + lane]; gw = weight[h * dv + lane]; }
            first = channel;
            low = v.pending();
            values[offset] = v.filtered();
            if (wave == 7) gv *= sigmoid(gv);
        } else values[offset] = v.advance(next + channel);
    } else {
        if constexpr (Split) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                a[j] = state[i + 16 * j];
                second[j] = state[i + half_bank + 16 * j];
            }
        } else {
            if (wave == 8) { gv = gate[h * dv + lane]; gw = weight[h * dv + lane]; }
            load_rows(a, state + i);
        }
    }
    __syncthreads();
    if constexpr (Split) {
        __shared__ float paired[dv];
        if (wave >= 8) {
            paired_rows(a, second, r, l, kq, values, rates, paired);
        } else if (wave) {
            // Every old tap has been consumed even for an in-place bank.
            low.publish(next + first);
            if (wave <= steps + 1) high.publish(next + first + 64);
        }
        __syncthreads();
        // Gate and matrix retirement now run on disjoint waves.
        if (wave == 7) {
            const float z = paired[lane] * gv;
            output[h * dv + lane] = z * rsqrtf(sum64(z * z) / 64 + 1e-5f) * gw;
        } else if (wave >= 8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst[i + 16 * j] = a[j];
                dst[i + half_bank + 16 * j] = second[j];
            }
        }
        return;
    }
    const float keep = rates[steps];
    float v[steps], b[steps];
#pragma unroll
    for (int u = 0; u < steps; ++u) {
        v[u] = values[u * dv + r];
        b[u] = rates[u];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = a[j] * keep;
    float out = 0;
#pragma unroll
    for (int u = 0; u <= steps; ++u) {
        // Match recur's sum64: pair columns 64 apart (low product fused),
        // then XOR 32 and 16 locally before the four row permutations.
        float k[8], x[4];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = kq[u * dk + l + 16 * j];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = fmaf(a[j], k[j], a[j + 4] * k[j + 4]);
        const float z = column_sum((x[0] + x[2]) + (x[1] + x[3]));
        if (u == steps) out = z;
        else {
            const float d = b[u] * (v[u] - z);
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = fmaf(k[j], d, a[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[i + 16 * j] = a[j];
    __shared__ float rows[dv];
    if (!l) rows[r] = out;
    __syncthreads();
    if (wave == 8) {
        float z = rows[lane] * (gv * sigmoid(gv));
        output[h * dv + lane] = z * rsqrtf(sum64(z * z) / 64 + 1e-5f) * gw;
    }
}
