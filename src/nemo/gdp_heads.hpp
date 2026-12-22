#pragma once
// Included inside nemo::gdp_detail, after gdp_projection.hpp. Lab
// NEMO_GDP_HEADS=1, one decode row.
//
// Stock: input projection -> prepare -> recurrence -> output projection. For
// two small launches the main path streams nothing. But a head needs only its
// own rows: 128 Q, 384 K, 192 V, 64 gate, one decay and three beta. So the
// input launch projects head by head, and the CTA that finishes a head's last
// row also runs its prepare, recurrence and gate norm, while the other CTAs keep
// the memory busy with the next heads. Only the last heads still cost time.
//
// No CTA waits for another. Each counts once per head it feeds, after its rows
// are visible, so exactly one sees the full count in any dispatch order (as in
// route_raw).
constexpr int head_side = q8i::fused_rows;                   // rows per CTA
constexpr int head_rows = dk + steps * (dk + dv);            // Q, K and V of one head
constexpr int input_blocks = integer_rows / head_side;
static_assert(head_rows % head_side == 0 && dk % head_side == 0 && dv % head_side == 0);
static_assert((steps + 1) * dk == 32 * head_side && dv == 64);

// Rows of one CTA and the heads [lo, hi) they belong to. The rows shared by
// several heads come first, so that a head normally completes with its own.
struct Part { int matrix, base, lo, hi; }; // matrix: Q, K, V, decay, beta, gate
__host__ __device__ constexpr Part input_part(int block) {
    int row = block * head_side;
    if (row < decay_span) return {3, row, row, row + head_side < heads ? row + head_side : heads};
    row -= decay_span;
    if (row < beta_span) {
        const int end = (row + head_side - 1) / steps + 1;
        return {4, row, row / steps, end < heads ? end : heads};
    }
    row -= beta_span;
    if (row < nv) return {5, row, row / dv, row / dv + 1};
    row -= nv;
    const int h = row / head_rows, r = row % head_rows;
    if (r < dk) return {0, h * dk + r, h, h + 1};
    if (r < (steps + 1) * dk) return {1, h * steps * dk + r - dk, h, h + 1};
    return {2, h * steps * dv + r - (steps + 1) * dk, h, h + 1};
}
// CTAs that feed head h: its own, four of the gate, one of decay, one or two of beta.
__host__ __device__ constexpr int head_feeds(int h) {
    return (head_rows + dv) / head_side + 1 + (steps * h + steps - 1) / head_side - steps * h / head_side + 1;
}
constexpr bool feeds_match() {
    int n[heads] = {};
    for (int b = 0; b < input_blocks; ++b) {
        const Part p = input_part(b);
        for (int h = p.lo; h < p.hi; ++h) ++n[h];
    }
    for (int h = 0; h < heads; ++h) if (n[h] != head_feeds(h)) return false;
    return true;
}
static_assert(feeds_match(), "a head would close early or never");

// Written by other CTAs of this launch: read past this CU's L1.
__device__ __forceinline__ float settled(const float* p) {
    return __uint_as_float(__hip_atomic_load(reinterpret_cast<const unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}

// convolve() with its loads split off, so that all of them are issued first.
// history and next may be the same bank: a channel has one owner, and it reads
// before it writes.
struct Channel {
    float a, b, c, x, w[4];
    __device__ __forceinline__ void load(const float* history, const float* raw, const float* weights) {
        a = history[0];
        b = history[channels];
        c = history[2 * channels];
        x = settled(raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = weights[j];
    }
    __device__ __forceinline__ float run(float* next) const {
        next[0] = b;
        next[channels] = c;
        next[2 * channels] = x;
        return filter4(a, b, c, x, w);
    }
};

struct HeadData {
    const float *qkv, *decay, *beta, *gate; // raw rows of this launch, left as they are
    const float *cq, *ck, *cv, *a_log, *dt_bias, *weight;
    const float* state;
    float* to;
    const float* history;
    float *next, *output;
};

// prepare and quad_step of one head on 512 threads. The 64 value rows go in two
// halves: eight state elements per lane, as in quad_step, keep the registers of
// this path near those of the projection, which decide how many CTAs fit a CU.
__device__ __forceinline__ void finish_head(int h, const HeadData& d) {
    __shared__ float kq[(steps + 1) * dk]; // K0 K1 K2 Q
    __shared__ float vs[steps * dv], gated[dv], gain[dv], rows[dv], scalar[steps + 1];
    const int t = threadIdx.x, lane = t % 64, wave = t / 64;

    // Every thread owns one K or Q channel. Waves 0..2 also own a V row, wave 3
    // the gate, wave 4 beta and decay.
    const bool key = t < steps * dk;
    const int e = key ? nq + h * steps * dk + t : h * dk + t - steps * dk;
    const int f = (h * steps + wave) * dv + lane;
    Channel p, q;
    p.load(d.history + e, d.qkv + e, key ? d.ck + 4 * (e - nq) : d.cq + 4 * e);
    float raw = 0, x0 = 0, x1 = 0;
    if (wave < steps) q.load(d.history + nq + nk + f, d.qkv + nq + nk + f, d.cv + 4 * f);
    else if (wave == steps) {
        raw = settled(d.gate + h * dv + lane);
        x0 = d.weight[h * dv + lane];
    } else if (wave == steps + 1 && lane <= steps) {
        raw = settled(lane < steps ? d.beta + h * steps + lane : d.decay + h);
        x0 = d.dt_bias[h];
        x1 = d.a_log[h];
    }
    __builtin_amdgcn_sched_barrier(0);

    kq[t] = p.run(d.next + e);
    if (wave < steps) vs[t] = q.run(d.next + nq + nk + f);
    else if (wave == steps) {
        gated[lane] = raw * sigmoid(raw);
        gain[lane] = x0;
    } else if (wave == steps + 1 && lane < steps) scalar[lane] = sigmoid(raw);
    else if (wave == steps + 1 && lane == steps) {
        const float z = raw + x0;
        const float dt = z > 20.0f ? z : log1pf(expf(z));
        scalar[steps] = expf(-expf(x1) * dt);
    }

    int l = t % 16;
#if defined(__gfx906__)
    l = dpp_column(l);
#endif
    constexpr int half = dv / 2;
    const int r = t / 16, i = (h * dv + r) * dk + l;
    float a[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = d.state[i + 16 * j];
    __syncthreads();

    // One wave per vector, elements lane and lane + 64, in prepare's order: the
    // compiler rounds one of the two squares first, and that depends on it.
    if (wave <= steps) {
        float* v = kq + wave * dk + lane;
        const float y0 = v[0], y1 = v[64];
        float inv = rsqrtf(sum64(y0 * y0 + y1 * y1) + 1e-6f);
        if (wave == steps) inv *= 0.08838834764831844f; // Q: 1/sqrt(128)
        v[0] = y0 * inv;
        v[64] = y1 * inv;
    }
    __syncthreads();

#pragma unroll 1
    for (int m = 0; m < 2; ++m) {
        if (m) {
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = d.state[i + half * dk + 16 * j];
        }
        const float keep = scalar[steps];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = a[j] * keep;
        float z = 0;
#pragma unroll
        for (int u = 0; u <= steps; ++u) {
            float k[8], x[4];
#pragma unroll
            for (int j = 0; j < 8; ++j) k[j] = kq[u * dk + l + 16 * j];
#pragma unroll
            for (int j = 0; j < 4; ++j) x[j] = fmaf(a[j], k[j], a[j + 4] * k[j + 4]);
            z = column_sum((x[0] + x[2]) + (x[1] + x[3]));
            if (u < steps) {
                const float g = scalar[u] * (vs[u * dv + m * half + r] - z);
#pragma unroll
                for (int j = 0; j < 8; ++j) a[j] = fmaf(k[j], g, a[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) d.to[i + m * half * dk + 16 * j] = a[j];
        if (!l) rows[m * half + r] = z;
    }
    __syncthreads();
    if (t < dv) {
        const float z = rows[t] * gated[t];
        d.output[h * dv + t] = z * rsqrtf(sum64(z * z) / 64 + 1e-5f) * gain[t];
    }
    __syncthreads(); // this CTA may close another head with the same LDS
}

// late = 1 reverses the dispatch order (probe only): the shared rows then come
// last, and their CTAs close several heads each.
__global__ void __launch_bounds__(512)
project_heads(const void* wq, const void* wk, const void* wv, const void* wd, const void* wb, const void* wg,
              const float* __restrict__ x, float* qkv, float* decay, float* beta, float* gate,
              const float* __restrict__ cq, const float* __restrict__ ck, const float* __restrict__ cv,
              const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ weight,
              const float* state, float* to, const float* history, float* next, float* output,
              unsigned* counter, int late) {
    const int t = threadIdx.x, block = blockIdx.x;
    const Part part = input_part(late ? input_blocks - 1 - block : block);
    const void* w;
    float* y;
    int count;
    if (part.matrix == 0) {
        w = wq; y = qkv; count = nq;
    } else if (part.matrix == 1) {
        w = wk; y = qkv + nq; count = nk;
    } else if (part.matrix == 2) {
        w = wv; y = qkv + nq + nk; count = steps * nv;
    } else if (part.matrix == 3) {
        w = wd; y = decay; count = heads;
    } else if (part.matrix == 4) {
        w = wb; y = beta; count = steps * heads;
    } else {
        w = wg; y = gate; count = nv;
    }
    q8i::fused(w, x, y, count, part.base);

    // Rows, fence, count, fence, read: the publication order of route_raw. A
    // full __threadfence also drops this CU's L1, which the other CTAs still
    // read x from. Publishing needs only the release half, and only a closing
    // CTA needs the acquire half.
    __shared__ int closes[head_side];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (t < part.hi - part.lo) {
        const int h = part.lo + t;
        closes[t] = atomicAdd(counter + h, 1u) == unsigned(head_feeds(h) - 1);
    }
    __syncthreads();
    const HeadData data{qkv, decay, beta, gate, cq, ck, cv, a_log, dt_bias, weight, state, to, history, next, output};
#pragma unroll 1
    for (int h = part.lo; h < part.hi; ++h) {
        if (!__builtin_amdgcn_readfirstlane(closes[h - part.lo])) continue;
        __threadfence();
        finish_head(h, data);
        if (!t) counter[h] = 0;
    }
}
