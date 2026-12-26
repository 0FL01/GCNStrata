#pragma once

// Included inside namespace nemo. NemoChonk Nano: equal QK and V head counts,
// three ordered delta updates per token, no lower bound on log decay.
namespace gdp_detail {
constexpr int heads = 24, steps = 3, dk = 128, dv = 64;
constexpr int nq = heads * dk, nk = steps * nq, nv = heads * dv;
constexpr int channels = nq + nk + steps * nv;
constexpr int qk_waves = (nq + nk) / dk;
constexpr int conv_waves = qk_waves + steps * heads;

__device__ __forceinline__ float sum64(float x) {
#pragma unroll
    for (int mask = 32; mask; mask >>= 1)
        x += __shfl_xor(x, mask, 64);
    return x;
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float filter4(float a, float b, float c, float x, const float* w) {
    const float z = fmaf(w[3], x, fmaf(w[2], c, fmaf(w[1], b, w[0] * a)));
    return z * sigmoid(z);
}

// History is [time, Q | K | V], oldest first, and always stores raw projections.
__device__ __forceinline__ float convolve(const float* history, float* dst, float x, const float* w) {
    const float a = history[0], b = history[channels], c = history[2 * channels];
    dst[0] = b;
    dst[channels] = c;
    dst[2 * channels] = x;
    return filter4(a, b, c, x, w);
}

// Packed projections are three separate row-major planes. Negative frame
// indices refer to the unchanged canonical history until prepare completes.
struct Frames {
    const float* raw;
    const float* history;
    int n;

    __device__ __forceinline__ float at(int i, int t) const {
        if (t < 0) return history[(3 + t) * channels + i];
        if (i < nq) return raw[t * nq + i];
        if (i < nq + nk) return raw[n * nq + t * nk + (i - nq)];
        return raw[n * (nq + nk) + t * (steps * nv) + (i - nq - nk)];
    }

    __device__ __forceinline__ float conv(int i, int t, const float* w) const {
        return filter4(at(i, t - 3), at(i, t - 2), at(i, t - 1), at(i, t), w);
    }
};

__global__ void finish_history(float* history, const float* raw, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels) return;
    const Frames frames{raw, history, n};
    // One writer per channel, oldest first (also safe for n = 1 or 2).
#pragma unroll
    for (int j = 0; j < 3; ++j)
        history[j * channels + i] = frames.at(i, n - 3 + j);
}

// One wave per Q/K vector or V vector. Two more waves prepare all scalar gates.
template<bool batch, bool branch = false>
__global__ void prepare(float* __restrict__ qkv, float* __restrict__ history, const float* __restrict__ qw, const float* __restrict__ kw,
                        const float* __restrict__ vw, float* __restrict__ decay, float* __restrict__ beta,
                        const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ raw,
                        float* __restrict__ alternate) {
    float* dst = branch ? alternate : history;
    const int t = blockIdx.y;
    const Frames frames{raw, history, int(gridDim.y)};
    qkv += t * channels;
    decay += t * heads;
    beta += t * steps * heads;
    // Dispatch the long scalar gate path first in single-token decode.
    const int wave = batch ? int(blockIdx.x) : (blockIdx.x < 2 ? int(blockIdx.x)+conv_waves : int(blockIdx.x)-2), lane = threadIdx.x;
    if (wave < qk_waves) {
        const int i = wave * dk + lane;
        const float* w = wave < heads ? qw + 4 * i : kw + 4 * (i - nq);
        const float a = batch ? frames.conv(i, t, w) : convolve(history + i, dst + i, qkv[i], w);
        const float b = batch ? frames.conv(i + 64, t, w + 4 * 64)
                              : convolve(history + i + 64, dst + i + 64, qkv[i + 64], w + 4 * 64);
        float inv = rsqrtf(sum64(a * a + b * b) + 1e-6f);
        if (wave < heads) inv *= 0.08838834764831844f; // 1/sqrt(128)
        qkv[i] = a * inv;
        qkv[i + 64] = b * inv;
    } else if (wave < conv_waves) {
        const int j = (wave - qk_waves) * dv + lane;
        const int i = nq + nk + j;
        qkv[i] = batch ? frames.conv(i, t, vw + 4 * j) : convolve(history + i, dst + i, qkv[i], vw + 4 * j);
    } else {
        const int i = (wave - conv_waves) * 64 + lane;
        if (i < steps * heads) beta[i] = sigmoid(beta[i]);
        if (i < heads) {
            const float z = decay[i] + dt_bias[i];
            const float dt = z > 20.0f ? z : log1pf(expf(z));
            decay[i] = expf(-expf(a_log[i]) * dt);
        }
    }
}

// Change ownership within each 16-lane row, not the FP32 reduction tree.
// This linear permutation maps physical XORs 15 and 7 (DPP row mirror
// and half mirror) to logical XORs 8 and 4. All other basis bits stay
// fixed. State, Q and K use the same mapping; lane zero stays zero.
__device__ __forceinline__ int dpp_column(int lane) {
    return lane ^ ((lane & 8) >> 1) ^ ((lane & 4) ? 3 : 0);
}

// S is transposed relative to a [key,value] matrix. A wave owns a whole
// value row; each lane keeps two elements live from decay through readout.
// This costs one coalesced read and write of S regardless of update count.
__global__ void recur(float* __restrict__ state, const float* __restrict__ qkv,
                      const float* decay, const float* beta, float* output, int n) {
    const int row = blockIdx.x;
    int lane = threadIdx.x;
    const int h = row / dv, j = row % dv;
    float* s = state + row * dk + lane;
    float a = s[0], b = s[64];
    // Keep the row in registers across the entire ordered frame sequence.
    for (int f = 0; f < n; ++f) {
        const float* q = qkv + h * dk + lane;
        const float* k = qkv + nq + lane;
        const float* v = qkv + nq + nk + j;
        a *= decay[h];
        b *= decay[h];
#pragma unroll
        for (int u = 0; u < steps; ++u) {
            const int t = h * steps + u;
            const float ka = k[t * dk], kb = k[t * dk + 64];
            const float prediction = sum64(a * ka + b * kb);
            const float delta = beta[t] * (v[t * dv] - prediction);
            a = fmaf(ka, delta, a);
            b = fmaf(kb, delta, b);
        }
        const float result = sum64(a * q[0] + b * q[64]);
        if (!lane) output[row] = result;
        qkv += channels;
        beta += steps * heads;
        decay += heads;
        output += nv;
    }
    s[0] = a;
    s[64] = b;
}

__global__ void gate_norm(float* output, const float* gate, const float* weight) {
    const int i = blockIdx.x * dv + threadIdx.x;
    const float z = output[i] * (gate[i] * sigmoid(gate[i]));
    const float inv = rsqrtf(sum64(z * z) / dv + 1e-5f);
    output[i] = z * inv * weight[i % nv];
}

#include "gdp_step.hpp"
#include "gdp_projection.hpp"
} // namespace gdp_detail

struct GDP {
    const bool local=mi50_plan();
    size_t local_runs=0;
    const void *wq, *wk, *wv, *wd = nullptr, *wb = nullptr, *wg, *wo;
    precision::Matrix fd, fb;
    const float *cq, *ck, *cv, *a_log, *dt_bias, *norm;
    float *qkv, *decay, *beta, *gate, *output, *history, *matrix;

    // Only speculative single-row launches write the inactive bank.
    bool speculative = false;
    float *next_history = nullptr, *next_matrix = nullptr;
    // Pipelined speculation: a ring of banks; bank c is committed (history,
    // matrix), spec lists the banks written by in-flight unverified tokens in
    // position order. A speculative token reads the newest bank and writes a
    // free one; commit promotes the oldest; flush drops them all.
    float *bank_history[3] = {}, *bank_matrix[3] = {};
    int committed = 0;
    std::deque<int> spec;
    float *read_history = nullptr, *read_matrix = nullptr;
    void ring_speculate() {
        const int r = spec.empty() ? committed : spec.back();
        int w = 0;
        while (w == committed || std::find(spec.begin(), spec.end(), w) != spec.end()) ++w;
        if (w >= 3 || !bank_history[w]) throw std::runtime_error("GDP bank ring exhausted");
        read_history = bank_history[r]; read_matrix = bank_matrix[r];
        next_history = bank_history[w]; next_matrix = bank_matrix[w];
        spec.push_back(w);
        speculative = true;
    }
    void ring_commit() {
        if (spec.empty()) throw std::runtime_error("no speculative GDP bank to commit");
        committed = spec.front(); spec.pop_front();
        history = bank_history[committed]; matrix = bank_matrix[committed];
    }
    void ring_flush() { spec.clear(); speculative = false; }
    float* scratch;

    explicit GDP(Layer& l) {
        using namespace gdp_detail;
        wq = l.get("gdp_q.weight");
        wk = l.get("gdp_k.weight");
        wv = l.get("gdp_v.weight");
        precision::load_group(l, {
            {"gdp_decay.weight", 3072, heads, &fd},
            {"gdp_beta.weight", 3072, steps * heads, &fb},
        });
        if (!fd) wd = l.get("gdp_decay.weight");
        if (!fb) wb = l.get("gdp_beta.weight");
        wg = l.get("gdp_gate.weight");
        wo = l.get("gdp_out.weight");
        cq = static_cast<const float*>(l.get("gdp_q_conv.weight"));
        ck = static_cast<const float*>(l.get("gdp_k_conv.weight"));
        cv = static_cast<const float*>(l.get("gdp_v_conv.weight"));
        a_log = static_cast<const float*>(l.get("gdp_a_log.weight"));
        dt_bias = static_cast<const float*>(l.get("gdp_dt_bias.weight"));
        norm = static_cast<const float*>(l.get("gdp_o_norm.weight"));
        qkv = l.alloc(channels);
        decay = l.alloc(heads);
        beta = l.alloc(steps * heads);
        gate = l.alloc(nv);
        output = l.alloc(nv);
        history = l.state(3 * channels);
        matrix = l.state(nv * dk);
        scratch = l.workspace(tile_rows * (2 * channels + heads + steps * heads + nv));
    }

    void run(const float* x, float* y, int /*pos*/, hipStream_t s) {
        using namespace gdp_detail;
        static const int split=std::getenv("NEMO_D17_SPLIT") ? std::atoi(std::getenv("NEMO_D17_SPLIT")) : 0;
        if (split==7 && fd && fb) {
            project_rates<<<(channels+nv)/16+12,512,0,s>>>(fd,fb,decay,beta,wq,wk,wv,wg,x,qkv,gate);
        } else if (split==6 && fd && fb) {
            project_wide<<<integer_rows / q8i::fused_rows,512,0,s>>>(wq,wk,wv,wd,fd,wb,fb,wg,x,qkv,decay,beta,gate);
        } else if (split==5 && fd && fb) {
            project_low<<<integer_rows / q8i::fused_rows,512,0,s>>>(wq,wk,wv,wd,fd,wb,fb,wg,x,qkv,decay,beta,gate);
        } else if (split>=3 && fd && fb) {
            auto* codes=reinterpret_cast<unsigned*>(scratch);
            rates_encode<<<(decay_span+beta_span)/16+2,512,0,s>>>(fd,fb,x,decay,beta,codes);
            if(split==3) coded_projection<1><<<(channels+nv)/8,256,0,s>>>(wq,wk,wv,wg,codes,qkv,gate);
            else coded_projection<2><<<(channels+nv)/16,256,0,s>>>(wq,wk,wv,wg,codes,qkv,gate);
        } else if (!fd && !fb) {
            project<<<integer_rows / q8i::fused_rows, 512, 0, s>>>(
                wq, wk, wv, wd, wb, wg, x,
                qkv, decay, beta, gate);
        } else if (fd && fb && std::getenv("NEMO_D17_SPLIT")) {
            static const bool pf=*std::getenv("NEMO_D17_SPLIT")=='2';
            (pf ? main_projection<true> : main_projection<false>)<<<(channels+nv)/16,512,0,s>>>(wq,wk,wv,wg,x,qkv,gate);
            rates<<<(decay_span+beta_span)/16,512,0,s>>>(fd,fb,x,decay,beta);
        } else if (fd && fb) {
            project_mixed<true, true><<<integer_rows / q8i::fused_rows, 512, 0, s>>>(
                wq, wk, wv, wd, fd, wb, fb, wg, x,
                qkv, decay, beta, gate);
        } else if (fd) {
            project_mixed<true, false><<<integer_rows / q8i::fused_rows, 512, 0, s>>>(
                wq, wk, wv, wd, fd, wb, fb, wg, x,
                qkv, decay, beta, gate);
        } else {
            project_mixed<false, true><<<integer_rows / q8i::fused_rows, 512, 0, s>>>(
                wq, wk, wv, wd, fd, wb, fb, wg, x,
                qkv, decay, beta, gate);
        }
        if (speculative) {
            prepare<false, true><<<conv_waves + 2, 64, 0, s>>>(
                qkv, read_history, cq, ck, cv, decay, beta, a_log, dt_bias, nullptr, next_history);
        } else {
            prepare<false><<<conv_waves + 2, 64, 0, s>>>(
                qkv, history, cq, ck, cv, decay, beta, a_log, dt_bias, nullptr, nullptr);
        }
        // Four rows per wave, with gate normalization in the same kernel.
        if (local) {
            ++local_runs;
            head_step<<<heads,1024,0,s>>>(speculative ? read_matrix : matrix, qkv, decay, beta, output,
                                          speculative ? next_matrix : matrix, gate, norm);
            q8i::launch_prefetch<nv / 32, 4, 2>(wo, output, y, 3072, s);
            return;
        }
        quad_step<<<heads,1024,0,s>>>(speculative ? read_matrix : matrix, qkv, decay, beta, output,
                                      speculative ? next_matrix : matrix, gate, norm);
        q8(wo, output, y, nv, 3072, s);
    }

    void batch(const float* x, float* y, int /*pos*/, int n, hipStream_t s) {
        using namespace gdp_detail;
        if (!n) return;
        float* raw = scratch;
        float* prepared = raw + n * channels;
        float* d = prepared + n * channels;
        float* b = d + n * heads;
        float* g = b + n * steps * heads;
        q8_batch(wq, x, raw, 3072, nq, n, s);
        q8_batch(wk, x, raw + n * nq, 3072, nk, n, s);
        q8_batch(wv, x, raw + n * (nq + nk), 3072, steps * nv, n, s);
        if (fd && fb && std::getenv("NEMO_D17_SPLIT") && *std::getenv("NEMO_D17_SPLIT")=='7') {
            wave_rates<<<dim3(12,n),512,0,s>>>(fd,fb,x,d,b);
        } else if (fd && fb && std::getenv("NEMO_D17_SPLIT") && *std::getenv("NEMO_D17_SPLIT")=='6') {
            wide_rates<<<dim3((decay_span+beta_span)/16,n),512,0,s>>>(fd,fb,x,d,b);
        } else if (fd && fb && n > 1 && n <= tile_rows) {
            const auto enc = precision::encode(x, 3072, n, s);
            precision::project_encoded(fd, enc, d, heads, s);
            precision::project_encoded(fb, enc, b, steps * heads, s);
        } else {
            if (fd) precision::project(fd, x, d, 3072, heads, n, s);
            else q8_batch(wd, x, d, 3072, heads, n, s);
            if (fb) precision::project(fb, x, b, 3072, steps * heads, n, s);
            else q8_batch(wb, x, b, 3072, steps * heads, n, s);
        }
        q8_batch(wg, x, g, 3072, nv, n, s);
        prepare<true><<<dim3(conv_waves + 2, n), 64, 0, s>>>(
            prepared, history, cq, ck, cv, d, b, a_log, dt_bias, raw, nullptr);
        finish_history<<<(channels + 255) / 256, 256, 0, s>>>(history, raw, n);
        float* out = raw; // Raw projections are dead after the history commit.
        recur<<<nv, 64, 0, s>>>(matrix, prepared, d, b, out, n);
        gate_norm<<<n * heads, 64, 0, s>>>(out, g, norm);
        q8_batch(wo, out, y, nv, 3072, n, s);
    }
};
