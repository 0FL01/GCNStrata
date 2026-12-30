#pragma once

// Included inside namespace nemo. NemoChonk Nano: equal QK and V head counts,
// three ordered delta updates per token, no lower bound on log decay.
namespace gdp_detail {
constexpr int heads = 24, steps = 3, dk = 128, dv = 64;
constexpr int nq = heads * dk, nk = steps * nq, nv = heads * dv;
constexpr int channels = nq + nk + steps * nv;
// Singleton slot: raw [Q K V decay beta gate], no recurrent state.
constexpr int token_words = channels + heads + steps * heads + nv;
constexpr size_t batch_words = size_t(tile_rows) * (channels + token_words);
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
template<bool paired>
__global__ void prepare(float* __restrict__ qkv, const float* __restrict__ history, const float* __restrict__ qw, const float* __restrict__ kw,
                        const float* __restrict__ vw, float* __restrict__ decay, float* __restrict__ beta,
                        const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ raw) {
    const int t = blockIdx.y;
    const Frames frames{raw, history, int(gridDim.y)};
    qkv += t * channels;
    decay += t * heads;
    beta += t * steps * heads;
    const int wave = blockIdx.x, lane = threadIdx.x;
    if (wave < qk_waves) {
        const int i = wave * dk + lane;
        const float* w = wave < heads ? qw + 4 * i : kw + 4 * (i - nq);
        const float a = frames.conv(i, t, w);
        const float b = frames.conv(i + 64, t, w + 4 * 64);
        float inv = rsqrtf(sum64(a * a + b * b) + 1e-6f);
        if (wave < heads) inv *= 0.08838834764831844f; // 1/sqrt(128)
        if constexpr (paired) {
            static_assert(dk == 128);
            // Scratch only: each half-wave consumer needs columns l+32*j.
            const float x = a * inv, y = b * inv;
            const float u = __shfl_xor(x, 32, 64), v = __shfl_xor(y, 32, 64);
            if (lane < 32) reinterpret_cast<q8i::F*>(qkv + wave * dk)[lane] = q8i::F{x, u, y, v};
        } else {
            qkv[i] = a * inv;
            qkv[i + 64] = b * inv;
        }
    } else if (wave < conv_waves) {
        const int j = (wave - qk_waves) * dv + lane;
        const int i = nq + nk + j;
        qkv[i] = frames.conv(i, t, vw + 4 * j);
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

// One wave progresses two adjacent value rows. The first xor (32) becomes
// a local add; ds_swizzle stays inside each half and column_sum implements
// the remaining four xors under dpp_column. Canonical state stays unpacked.
struct PairFrame {
    q8i::F k[steps + 1];
    float v[steps], b[steps], keep;

    __device__ __forceinline__ void load(const float* qkv, const float* decay, const float* beta,
                                         int f, int h, int j, int l) {
        const float* p = qkv + f * channels;
        keep = decay[f * heads + h];
#pragma unroll
        for (int u = 0; u < steps; ++u) {
            const int t = h * steps + u;
            k[u] = reinterpret_cast<const q8i::F*>(p + nq + t * dk)[l];
            v[u] = p[nq + nk + t * dv + j];
            b[u] = beta[f * steps * heads + t];
        }
        k[steps] = reinterpret_cast<const q8i::F*>(p + h * dk)[l];
    }

    __device__ __forceinline__ float apply(q8i::F& a) const {
        a *= keep;
        float z = 0.f;
#pragma unroll
        for (int u = 0; u <= steps; ++u) {
            const auto x = k[u];
            const float lo = a[0] * x[0] + a[2] * x[2];
            const float hi = a[1] * x[1] + a[3] * x[3];
            z = lo + hi;
            z += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(z), (16 << 10) | 31));
            z = column_sum(z);
            if (u < steps) {
                const float d = b[u] * (v[u] - z);
#pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = fmaf(x[i], d, a[i]);
            }
        }
        return z;
    }
};

__global__ void recur_pair(float* __restrict__ state, const float* __restrict__ qkv,
                           const float* __restrict__ decay, const float* __restrict__ beta,
                           float* __restrict__ output, int n) {
    static_assert(dv % 2 == 0 && steps == 3 && dk == 128);
    const int row = blockIdx.x * 2 + threadIdx.x / 32;
    const int h = blockIdx.x / (dv / 2), j = row % dv;
    int l = threadIdx.x % 32;
#if defined(__gfx906__)
    l = dpp_column(l);
#endif
    float* s = state + row * dk + l;
    q8i::F a = {s[0], s[32], s[64], s[96]};
    PairFrame current;
    current.load(qkv, decay, beta, 0, h, j, l);
    for (int f = 1; f < n; ++f) {
        PairFrame next;
        next.load(qkv, decay, beta, f, h, j, l);
        __builtin_amdgcn_sched_barrier(0);
        const float z = current.apply(a);
        if (!l) output[(f - 1) * nv + row] = z;
        current = next;
    }
    const float z = current.apply(a);
    if (!l) output[(n - 1) * nv + row] = z;
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i * 32] = a[i];
}

#include "gdp_projection.hpp"
} // namespace gdp_detail

struct GDPRecurrence {
    const float *cq, *ck, *cv, *a_log, *dt_bias, *norm;
    float *output, *history, *matrix;

    // Only speculative single-row launches write the inactive bank.
    bool speculative = false;
    float *next_history = nullptr, *next_matrix = nullptr;
    // Pipelined speculation: a ring of banks; bank c is committed (history,
    // matrix), spec lists the banks written by in-flight unverified tokens in
    // position order. A speculative token reads the newest bank and writes a
    // free one; commit promotes the oldest; flush drops them all.
    // ColdHead adds a fourth bank on stage 0 and two single-bank roles:
    // trial holds a verified-token pass whose ID awaits its certificate, held
    // is the bank a provisional commit replaced. Neither is ever overwritten.
    static constexpr const char* ring_error = "GDP bank ring exhausted";
    static constexpr int max_banks = 6; // Helix; ring_init allocates only what a stage uses
    float *bank_history[max_banks] = {}, *bank_matrix[max_banks] = {};
    int committed = 0, trial = -1, held = -1;
    std::deque<int> spec;
    float *read_history = nullptr, *read_matrix = nullptr;
    int ring_free() const {
        int w = 0;
        while (w == committed || w == held || w == trial || std::find(spec.begin(), spec.end(), w) != spec.end()) ++w;
        if (w >= max_banks || !bank_history[w]) throw std::runtime_error(ring_error);
        return w;
    }
    void ring_open(int r, int w) {
        read_history = bank_history[r]; read_matrix = bank_matrix[r];
        next_history = bank_history[w]; next_matrix = bank_matrix[w];
        speculative = true;
    }
    void ring_speculate() {
        const int r = spec.empty() ? committed : spec.back(), w = ring_free();
        ring_open(r, w);
        spec.push_back(w);
    }
    void ring_select(int c) {
        committed = c;
        history = bank_history[c]; matrix = bank_matrix[c];
    }
    void ring_commit(bool hold = false) {
        if (spec.empty()) throw std::runtime_error(ring_error);
        if (hold) held = committed;
        ring_select(spec.front());
        spec.pop_front();
    }
    void ring_try() {
        const int w = ring_free();
        ring_open(committed, w);
        trial = w;
    }
    void ring_adopt() {
        if (trial >= 0) ring_select(trial);
        trial = -1;
    }
    void ring_revert() {
        if (held >= 0) ring_select(held);
        ring_flush();
    }
    void ring_flush() {
        spec.clear();
        speculative = false;
        trial = held = -1;
    }

    // Both ordinary projections and first-layer memo slots are immutable
    // during the step. Only the selected destination bank advances.
    void advance(const float* raw, hipStream_t s) {
        using namespace gdp_detail;
        head_step<<<heads, 1024, 0, s>>>(
            speculative ? read_matrix : matrix, speculative ? next_matrix : matrix,
            speculative ? read_history : history, speculative ? next_history : history,
            raw, cq, ck, cv, raw + channels, raw + channels + heads,
            a_log, dt_bias, raw + token_words - nv, norm, output);
    }

    // Nonempty prefill chunk. Reuse the raw planes for the gated output
    // only after finish_history has committed the last three frames.
    void advance_batch(float* raw, float* prepared, float* d, float* b, const float* g, int n, hipStream_t s) {
        using namespace gdp_detail;
        const bool paired = n >= 16;
        (paired ? prepare<true> : prepare<false>)<<<dim3(conv_waves + 2, n), 64, 0, s>>>(
            prepared, history, cq, ck, cv, d, b, a_log, dt_bias, raw);
        finish_history<<<(channels + 255) / 256, 256, 0, s>>>(history, raw, n);
        if (paired) recur_pair<<<nv / 2, 64, 0, s>>>(matrix, prepared, d, b, raw, n);
        else recur<<<nv, 64, 0, s>>>(matrix, prepared, d, b, raw, n);
        gate_norm<<<n * heads, 64, 0, s>>>(raw, g, norm);
    }
};

struct GDP : GDPRecurrence {
    const bool local=mi50_plan();
    size_t local_runs=0;
    basalt::Op out_delta,dq,dk_,dv_,dd,db,dg;
    // Correct before conv/history. Batch keeps a second channels plane
    // between raw QKV and decay, unlike the singleton memo slot.
    void input_delta(const float* x,float* raw,float* d,float* b,float* g,int n,hipStream_t s) const {
        using namespace gdp_detail;
        if(!dq.w)return;
        dq.apply(x,raw,n,s);
        dk_.apply(x,raw+n*nq,n,s);
        dv_.apply(x,raw+n*(nq+nk),n,s);
        dd.apply(x,d,n,s);db.apply(x,b,n,s);dg.apply(x,g,n,s);
    }
    flex::Writer delta;
    const void *wq, *wk, *wv, *wd, *wb, *wg, *wo;
    float *slot, *scratch;

    explicit GDP(Layer& l) {
        using namespace gdp_detail;
        wq = l.get("gdp_q.weight");
        wk = l.get("gdp_k.weight");
        wv = l.get("gdp_v.weight");
        wd = l.get("gdp_decay.weight");
        wb = l.get("gdp_beta.weight");
        wg = l.get("gdp_gate.weight");
        wo = l.get("gdp_out.weight");
        delta.load(l);
        cq = static_cast<const float*>(l.get("gdp_q_conv.weight"));
        ck = static_cast<const float*>(l.get("gdp_k_conv.weight"));
        cv = static_cast<const float*>(l.get("gdp_v_conv.weight"));
        a_log = static_cast<const float*>(l.get("gdp_a_log.weight"));
        dt_bias = static_cast<const float*>(l.get("gdp_dt_bias.weight"));
        norm = static_cast<const float*>(l.get("gdp_o_norm.weight"));
        slot = l.alloc(token_words);
        output = l.alloc(nv);
        history = l.state(3 * channels);
        matrix = l.state(nv * dk);
        scratch = l.workspace(batch_words);
    }

    void run(const float* x, float* y, int /*pos*/, hipStream_t s) {
        token(x, y, s, slot, false);
    }

    void token(const float* x, float* y, hipStream_t s, float* raw, bool hit) {
        using namespace gdp_detail;
        if (!hit) project<<<integer_rows / q8i::fused_rows, 512, 0, s>>>(
            wq, wk, wv, wd, wb, wg, x, raw, raw + channels, raw + channels + heads, raw + token_words - nv);
        if(!hit)input_delta(x,raw,raw+channels,raw+channels+heads,raw+token_words-nv,1,s);
        advance(raw, s);
        if (local) {
            ++local_runs;
            q8i::launch_prefetch<nv / 32, 4, 2>(wo, output, y, 3072, s);
        } else {
            q8(wo, output, y, nv, 3072, s);
        }
        delta.apply(output,y,1,s);
        out_delta.apply(output,y,1,s);
    }

    void batch(const float* x, float* y, int /*pos*/, int n, hipStream_t s, float* separate=nullptr) {
        using namespace gdp_detail;
        if (!n) return;
        float* raw = separate ? separate : scratch;
        float* prepared = raw + n * channels;
        float* d = prepared + n * channels;
        float* b = d + n * heads;
        float* g = b + n * steps * heads;
        q8_batch(wq, x, raw, 3072, nq, n, s);
        q8_batch(wk, x, raw + n * nq, 3072, nk, n, s);
        q8_batch(wv, x, raw + n * (nq + nk), 3072, steps * nv, n, s);
        q8_batch(wd, x, d, 3072, heads, n, s);
        q8_batch(wb, x, b, 3072, steps * heads, n, s);
        q8_batch(wg, x, g, 3072, nv, n, s);
        input_delta(x,raw,d,b,g,n,s);
        advance_batch(raw, prepared, d, b, g, n, s);
        q8_batch(wo, raw, y, nv, 3072, n, s);
        delta.apply(raw,y,n,s);
        out_delta.apply(raw,y,n,s);
    }
};
