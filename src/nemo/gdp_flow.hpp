#pragma once
// Included inside nemo after gdp.hpp. project -> head_step -> output projection
// as one flow dispatch. Same expressions and reduction trees as those three.
namespace gdp_detail {
constexpr int flow_project = integer_rows / flow::rows, flow_out = 3072 / flow::rows;
static_assert(integer_rows % flow::rows == 0 && flow::rows == q8i::fused_rows);

struct ChainWeights { const void *q, *k, *v, *decay, *beta, *gate, *out; };

// The three history taps and weights do not depend on the new projection.
struct Taps {
    float a, b, c;
    float4 w;
    __device__ __forceinline__ void load(const float* history, int i, const float* taps) {
        a = history[i]; b = history[channels + i]; c = history[2*channels + i];
        w = *reinterpret_cast<const float4*>(taps);
    }
    __device__ __forceinline__ float advance(float* dst, float x) const {
        dst[0] = b;
        dst[channels] = c;
        dst[2*channels] = x;
        const float weights[] = {w.x, w.y, w.z, w.w};
        return filter4(a, b, c, x, weights);
    }
};

// Eight lanes per value row: XOR 64 (fused pair), 32, 16 and 8 are local,
// then 4, 2, 1. The half-row mirror is XOR 4 under this column ownership.
__device__ __forceinline__ int flow_column(int lane) {
#if defined(__gfx906__)
    return lane ^ ((lane & 4) ? 3 : 0);
#else
    return lane;
#endif
}
__device__ __forceinline__ float flow_sum(float z) {
#if defined(__gfx906__)
    z += q8i::dpp<0x141>(z);
    z += q8i::dpp<0x4e>(z);
    z += q8i::dpp<0xb1>(z);
#else
    for (int m = 4; m; m >>= 1) z += __shfl_xor(z, m, 64);
#endif
    return z;
}

// raw is one memo/singleton slot [Q K V decay beta gate]. skip starts at the
// recurrence (memo hit, or projection launched separately).
// raw, output, y, both banks and gates are written here: no __restrict__.
__global__ void __launch_bounds__(flow::threads)
gdp_chain(const void* __restrict__ wq, const void* __restrict__ wk, const void* __restrict__ wv,
          const void* __restrict__ wd, const void* __restrict__ wb, const void* __restrict__ wg,
          const void* __restrict__ wo, const float* __restrict__ x, float* raw,
          const float* state, float* dst, const float* history, float* next,
          const float* __restrict__ qw, const float* __restrict__ kw, const float* __restrict__ vw,
          const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ weight,
          float* output, float* y, unsigned* gates, unsigned origin, unsigned projected, unsigned advanced, int skip) {
    static_assert(dv == 64 && dk == 128 && steps == 3 && flow::threads == 8*dv);
    __shared__ q8i::I codes[2*96];
    __shared__ float scales[96];
    __shared__ float kq[(steps + 1)*dk], values[steps*dv], rates[steps + 1], result[dv];
    __shared__ unsigned slot;
    const int t = threadIdx.x;
    // The ticket round trip hides behind the activation load and encode.
    unsigned ticket = 0;
    if (!t) ticket = atomicAdd(gates, 1u);
    if (!skip) {
        q8i::F in[flow::loads<96>];
        flow::load<96>(reinterpret_cast<const q8i::F*>(x), in);
        flow::encode<96>(in, codes, scales);
    }
    if (!t) slot = ticket - origin;
    __syncthreads();
    const int role = int(__builtin_amdgcn_readfirstlane(slot)) + skip;

    if (role < flow_project) {
        int base = role*flow::rows, count;
        const void* w;
        float* to;
        if (base < nq) {
            w = wq; to = raw; count = nq;
        } else if (base < nq + nk) {
            w = wk; to = raw + nq; count = nk; base -= nq;
        } else if (base < channels) {
            w = wv; to = raw + nq + nk; count = steps*nv; base -= nq + nk;
        } else if (base < channels + decay_span) {
            w = wd; to = raw + channels; count = heads; base -= channels;
        } else if (base < channels + decay_span + beta_span) {
            w = wb; to = raw + channels + heads; count = steps*heads; base -= channels + decay_span;
        } else {
            w = wg; to = raw + token_words - nv; count = nv; base -= channels + decay_span + beta_span;
        }
        const int row = base + t/32, l = t%32;
        if (row < count) {
            flow::Panel<96> panel;
            panel.fetch(static_cast<const q8i::I*>(w), count, row, l);
            const float z = panel.dot(codes, scales, l);
            if (!l) to[row] = z;
        }
        flow::publish(gates + flow::stride);
        return;
    }

    if (role < flow_project + heads) {
        const int h = role - flow_project, lane = t%64, r = t/8, c = flow_column(t%8);
        const int wave = __builtin_amdgcn_readfirstlane(t/64);
        const int cell = (h*dv + r)*dk + c;
        const int u = wave - 1; // K0, K1, K2, Q in consumption order
        const int value = (wave - steps - 2)*dv + lane;
        float a[16], gw = 0, log_rate = 0, bias = 0;
        Taps lo, hi;
        int channel = 0;
        // Everything independent of the new projection, before waiting.
        if (wave == 0) {
            gw = weight[h*dv + lane];
            log_rate = a_log[h];
            bias = dt_bias[h];
        } else if (wave <= steps + 1) {
            const int j = (u == steps ? h : h*steps + u)*dk + lane;
            const float* w = (u == steps ? qw : kw) + 4*j;
            channel = (u == steps ? 0 : nq) + j;
            lo.load(history, channel, w);
            hi.load(history, channel + 64, w + 4*64);
        } else {
            const int j = h*steps*dv + value;
            channel = nq + nk + j;
            lo.load(history, channel, vw + 4*j);
        }
#pragma unroll
        for (int m = 0; m < 16; ++m) a[m] = state[cell + 8*m];
        flow::wait(gates + flow::stride, projected);

        float gv = 0;
        if (wave == 0) {
            // Wave-uniform addresses: atomics keep these off the scalar cache.
            const auto* scalars = reinterpret_cast<const unsigned*>(raw + channels);
            gv = raw[token_words - nv + h*dv + lane];
            if (lane < steps) rates[lane] = sigmoid(__uint_as_float(flow::relaxed(scalars + heads + h*steps + lane)));
            if (!lane) {
                const float z = __uint_as_float(flow::relaxed(scalars + h)) + bias;
                const float dt = z > 20.0f ? z : log1pf(expf(z));
                rates[steps] = expf(-expf(log_rate) * dt);
            }
        } else if (wave <= steps + 1) {
            const float x0 = raw[channel], x1 = raw[channel + 64];
            const float x = lo.advance(next + channel, x0), y = hi.advance(next + channel + 64, x1);
            float inv = rsqrtf(sum64(x * x + y * y) + 1e-6f);
            if (u == steps) inv *= 0.08838834764831844f;
            kq[u*dk + lane] = x * inv;
            kq[u*dk + lane + 64] = y * inv;
        } else {
            values[value] = lo.advance(next + channel, raw[channel]);
        }
        __syncthreads();
        const float keep = rates[steps];
        float v[steps], b[steps];
#pragma unroll
        for (int i = 0; i < steps; ++i) {
            v[i] = values[i*dv + r];
            b[i] = rates[i];
        }
#pragma unroll
        for (int m = 0; m < 16; ++m) a[m] = a[m] * keep;
        float out = 0;
#pragma unroll
        for (int i = 0; i <= steps; ++i) {
            float k[16], p[8];
#pragma unroll
            for (int m = 0; m < 16; ++m) k[m] = kq[i*dk + c + 8*m];
#pragma unroll
            for (int m = 0; m < 8; ++m) p[m] = fmaf(a[m], k[m], a[m+8] * k[m+8]);
            const float even = (p[0] + p[4]) + (p[2] + p[6]);
            const float odd = (p[1] + p[5]) + (p[3] + p[7]);
            const float z = flow_sum(even + odd);
            if (i == steps) out = z;
            else {
                const float d = b[i] * (v[i] - z);
#pragma unroll
                for (int m = 0; m < 16; ++m) a[m] = fmaf(k[m], d, a[m]);
            }
        }
        if (!(t%8)) result[r] = out;
        __syncthreads();
        if (wave == 0) {
            float z = result[lane] * (gv * sigmoid(gv));
            output[h*dv + lane] = z * rsqrtf(sum64(z * z) / 64 + 1e-5f) * gw;
        }
        // The output projection does not need the matrix writeback.
        flow::publish(gates + 2*flow::stride);
#pragma unroll
        for (int m = 0; m < 16; ++m) dst[cell + 8*m] = a[m];
        return;
    }

    const int row = (role - flow_project - heads)*flow::rows + t/32, l = t%32;
    flow::Panel<nv/32> panel;
    panel.fetch(static_cast<const q8i::I*>(wo), 3072, row, l);
    flow::wait(gates + 2*flow::stride, advanced);
    q8i::F in[flow::loads<nv/32>];
    flow::load<nv/32>(reinterpret_cast<const q8i::F*>(output), in);
    flow::encode<nv/32>(in, codes, scales);
    __syncthreads();
    const float z = panel.dot(codes, scales, l);
    if (!l) y[row] = z;
}

// g supplies the recurrence weights and the bank selection of advance().
// filled: raw already holds this token (memo hit or separate projection).
inline void launch_gdp(const GDPRecurrence& g, const ChainWeights& w, const float* x, float* raw, float* y,
                       bool filled, flow::Gates& gates, hipStream_t s) {
    const int skip = filled ? flow_project : 0, groups = flow_project + heads + flow_out - skip;
    const unsigned made = filled ? 0 : flow_project;
    gdp_chain<<<groups, flow::threads, 0, s>>>(
        w.q, w.k, w.v, w.decay, w.beta, w.gate, w.out, x, raw,
        g.speculative ? g.read_matrix : g.matrix, g.speculative ? g.next_matrix : g.matrix,
        g.speculative ? g.read_history : g.history, g.speculative ? g.next_history : g.history,
        g.cq, g.ck, g.cv, g.a_log, g.dt_bias, g.norm, g.output, y,
        gates.device, gates.tickets, gates.first + made, gates.second + heads, skip);
    gates.accepted(groups, made, heads);
}
} // namespace gdp_detail

struct GDPFlow : GDP {
    flow::Gates gates;
    explicit GDPFlow(Layer& l) : GDP(l) {
        if (flow::recurrence()) gates.device = reinterpret_cast<unsigned*>(l.alloc(flow::Gates::words));
    }
    void run(const float* x, float* y, int /*pos*/, hipStream_t s) { token(x, y, s, slot, false); }
    void token(const float* x, float* y, hipStream_t s, float* raw, bool hit) {
        using namespace gdp_detail;
        if (!gates) return GDP::token(x, y, s, raw, hit);
        if (!hit && !flow::projection()) {
            project<<<integer_rows / q8i::fused_rows, 512, 0, s>>>(
                wq, wk, wv, wd, wb, wg, x, raw, raw + channels, raw + channels + heads, raw + token_words - nv);
            HIP_OK(hipGetLastError());
            hit = true;
        }
        local_runs += local;
        launch_gdp(*this, ChainWeights{wq, wk, wv, wd, wb, wg, wo}, x, raw, y, hit, gates, s);
    }
};
