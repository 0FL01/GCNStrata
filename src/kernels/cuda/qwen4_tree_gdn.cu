#include "strata/kernels/qwen4_tree_gdn.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int S = 128, RG = 4, RPG = S / RG;
static_assert(core::kCompiledGeometry.ssm_state_size == S);

void check(const char* where) {
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}

// The conv arithmetic and XOR32/4-warp reduction are the native verifier's
// gdn_conv_l2_body.  Only the three preceding input addresses are tree-aware.
template<bool Rows = false>
__global__ void __launch_bounds__(S) conv_tree(const float* __restrict__ hist,
                                               const float* __restrict__ qkv,
                                               const float* __restrict__ w,
                                               float* __restrict__ h, int C,
                                               int qk_heads, float eps,
                                               const core::Qwen4TokenTree* plan, int first = 0) {
    __shared__ float part[S / 32];
    const int t = (Rows ? first : 0) + blockIdx.y;
    const int c = blockIdx.x * S + threadIdx.x;
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = plan->conv_source[t][j];
        win[j] = src < 0 ? hist[c * 3 + src + 3] : qkv[(size_t) src * C + c];
    }
    const float x = qkv[(size_t) t * C + c];
    float sum = win[0] * w[c * 4] + win[1] * w[c * 4 + 1] +
                win[2] * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

// Each thread owns the same state columns/32 rows as gdn_step_norm_multi_kernel.
// Parent loads read only values that this SAME thread stored at an earlier loop
// iteration.  There is no inter-CTA parent wait or cross-stream state access.
// The dot/FMA/norm order is copied without changing the reduction tree.
template<bool ForkCheckpoints>
__global__ void __launch_bounds__(S * RG) step_tree(const float* __restrict__ state,
                                                    const float* __restrict__ hbuf, int C,
                                                    const float* __restrict__ gate,
                                                    const float* __restrict__ beta,
                                                    const float* __restrict__ z,
                                                    const float* __restrict__ gamma, float eps,
                                                    float* __restrict__ y, int h_k, int h_v, int T,
                                                    const core::Qwen4TokenTree* plan,
                                                    float* __restrict__ checkpoint) {
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][S], red_o[RG][S], wsum[S / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y;
    const int qh = head % h_k, qk = S * h_k, value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;
    const size_t state_words = (size_t) S * h_v * S;
    const size_t own = ((size_t) (rg * RPG) * h_v + head) * S + col;
    if (rg == 0) sk[0][col] = hbuf[qk + qh * S + col];
    else if (rg == 1) sq[0][col] = hbuf[qh * S + col];
    const float gam = rg == 0 ? gamma[col] : 0.0f;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = __ldg(state + own + r * row_stride);
    for (int ordinal = 0; ordinal < T; ++ordinal) {
        const int t = ForkCheckpoints ? plan->gdn_order[ordinal] : ordinal;
        const int previous = ForkCheckpoints && ordinal > 0 ? plan->gdn_order[ordinal - 1] : ordinal - 1;
        const int cur = ordinal & 1, nxt = (ordinal + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (ordinal + 1 < T) {
            const int next = ForkCheckpoints ? plan->gdn_order[ordinal + 1] : ordinal + 1;
            const float* hn = hbuf + (size_t) next * C;
            if (rg == 0) sk[nxt][col] = hn[qk + qh * S + col];
            else if (rg == 1) sq[nxt][col] = hn[qh * S + col];
        }
        const int p = plan->parent[t];
        if (ordinal > 0 && p != previous) {
            const float* src = checkpoint + (size_t) p * state_words + own;
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = src[r * row_stride];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
        }
        // DFS resumes only branching parents. Native canonical commit replays
        // the accepted original row path and does not read these checkpoints.
        if (!ForkCheckpoints || (plan->gdn_checkpoint_mask & (1u << t))) {
            float* dst = checkpoint + (size_t) t * state_words + own;
#pragma unroll
            for (int r = 0; r < RPG; ++r) dst[r * row_stride] = s[r];
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
        }
    }
}
struct TreeQ81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(TreeQ81) == 36);
__device__ __forceinline__ void tree_q81_store(TreeQ81* q, size_t index, float value) {
    // Same finite image and noncontracting reduction as gdn_q8_1_store.
#pragma clang fp contract(off)
    float amax = fabsf(value), sum = value;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    const float d = q8_1_finite(amax / 127.0f);
    q[index / 32].qs[index % 32] = q8_1_quant(value, d, amax);
    if (index % 32 == 0) q[index / 32].ds = q8_1_ds(d, sum);
}

// Per-layer checkpoints survive all later layers of this micro group. The
// same lane owns each checkpoint word when it is stored and resumed; kernels
// for later groups are on this owner's stream. No peer polls or cross-CTA
// recurrence dependencies are introduced.
template<bool Quantize>
__global__ void __launch_bounds__(S * RG) step_tree_rows(
        const float* __restrict__ state, const float* __restrict__ hbuf, int C,
        const float* __restrict__ gate, const float* __restrict__ beta,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps,
        float* __restrict__ y, int h_k, int h_v, int T, int first, int count,
        const core::Qwen4TokenTree* plan, const core::Qwen4TreeMicroPlan* schedule,
        float* __restrict__ checkpoint, uint32_t* error, TreeQ81* xq) {
    __shared__ int admitted;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        bool bad = *error != 0 || plan->n != T || schedule->n != T ||
                   schedule->groups < 1 || schedule->groups > 4;
        bool group_found = false;
        if (!bad) for (int g = 0; g < schedule->groups; ++g)
            group_found |= schedule->begin[g] == first && schedule->begin[g + 1] == first + count;
        bad |= !group_found;
        for (int t = first; t < first + count && !bad; ++t) {
            const int parent = plan->parent[t];
            bad |= (t == 0 ? parent != -1 : parent < 0 || parent >= t);
            if (!bad && parent >= 0 && (t == first || parent != t - 1))
                bad |= schedule->slot[parent] < 0 || schedule->slot[parent] >= core::Qwen4TreeMicroPlan::kSlots;
            if (schedule->save_mask & (1u << t))
                bad |= schedule->slot[t] < 0 || schedule->slot[t] >= core::Qwen4TreeMicroPlan::kSlots;
        }
        admitted = !bad;
        if (bad) atomicOr(error, 16u);
    }
    __syncthreads();
    if (!admitted) return;
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][S], red_o[RG][S], wsum[S / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y;
    const int qh = head % h_k, qk = S * h_k, value_dim = S * h_v;
    const size_t row_stride = size_t(h_v) * S, state_words = size_t(S) * h_v * S;
    const size_t own = (size_t(rg * RPG) * h_v + head) * S + col;
    if (rg == 0) sk[0][col] = hbuf[size_t(first) * C + qk + qh * S + col];
    else if (rg == 1) sq[0][col] = hbuf[size_t(first) * C + qh * S + col];
    const float gam = rg == 0 ? gamma[col] : 0.0f;
    const int first_parent = plan->parent[first];
    const float* initial = first_parent < 0 ? state :
        checkpoint + size_t(schedule->slot[first_parent]) * state_words;
    float values[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) values[r] = initial[own + r * row_stride];
    for (int ordinal = 0; ordinal < count; ++ordinal) {
        const int t = first + ordinal, cur = ordinal & 1, next = (ordinal + 1) & 1;
        const float* ht = hbuf + size_t(t) * C;
        __syncthreads();
        if (ordinal + 1 < count) {
            if (rg == 0) sk[next][col] = ht[C + qk + qh * S + col];
            else if (rg == 1) sq[next][col] = ht[C + qh * S + col];
        }
        const int parent = plan->parent[t];
        if (ordinal > 0 && parent != t - 1) {
            const float* saved = checkpoint + size_t(schedule->slot[parent]) * state_words + own;
#pragma unroll
            for (int r = 0; r < RPG; ++r) values[r] = saved[r * row_stride];
        }
        const float decay = __expf(gate[size_t(t) * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(values[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - decay * kv_col) * beta[size_t(t) * h_v + head];
        float output = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            values[r] = fmaf(decay, values[r], sk[cur][rg * RPG + r] * delta);
            output = fmaf(values[r], sq[cur][rg * RPG + r], output);
        }
        if (schedule->save_mask & (1u << t)) {
            float* saved = checkpoint + size_t(schedule->slot[t]) * state_words + own;
#pragma unroll
            for (int r = 0; r < RPG; ++r) saved[r * row_stride] = values[r];
        }
        red_o[rg][col] = output;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf(float(S));
            sq_part = oc * oc;
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            sq_part += __shfl_xor_sync(0xffffffffu, sq_part, offset);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float sum = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(sum / float(S) + eps);
            const float zz = z[size_t(t) * value_dim + head * S + col];
            const float value = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[size_t(t) * value_dim + head * S + col] = value;
            if constexpr (Quantize) tree_q81_store(xq, size_t(ordinal) * value_dim + head * S + col, value);
        }
    }
}
} // namespace

void qwen4_tree_gdn_conv(const float* history, const float* qkv, const float* conv_w,
                         float* h, int C, int qk_heads, float eps,
                         const core::Qwen4TokenTree* plan, int T, void* stream) {
    if (!history || !qkv || !conv_w || !h || !plan || C != 8192 || qk_heads != 32 ||
        T < 1 || T > 8 || !(eps > 0.0f))
        throw std::invalid_argument("qwen4_tree_gdn_conv: Qwen4 geometry/extent required");
    conv_tree<false><<<dim3(C / S, T), S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, C, qk_heads, eps, plan);
    check("qwen4_tree_gdn_conv");
}

void qwen4_tree_gdn_step(const float* state, const float* h, int C,
                         const float* gate, const float* beta, const float* z,
                         const float* gamma, float eps, float* y, int h_k, int h_v,
                         const core::Qwen4TokenTree* plan, int T,
                         float* checkpoint, void* stream, bool fork_checkpoints) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || !plan || !checkpoint ||
        C != 8192 || h_k != 16 || h_v != 32 || T < 1 || T > 8 || !(eps > 0.0f))
        throw std::invalid_argument("qwen4_tree_gdn_step: Qwen4 geometry/extent required");
    if (fork_checkpoints)
        step_tree<true><<<h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, h, C, gate, beta, z,
            gamma, eps, y, h_k, h_v, T, plan, checkpoint);
    else
        step_tree<false><<<h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, h, C, gate, beta, z,
            gamma, eps, y, h_k, h_v, T, plan, checkpoint);
    check("qwen4_tree_gdn_step");
}
void qwen4_tree_gdn_conv_rows(const float* history, const float* qkv, const float* conv_w,
                            float* h, int C, int qk_heads, float eps,
                            const core::Qwen4TokenTree* plan, int T, int first, int count, void* stream) {
    if (!history || !qkv || !conv_w || !h || !plan || !stream || C != 8192 || qk_heads != 32 ||
        T < 1 || T > 8 || first < 0 || count < 1 || first > T - count || !(eps > 0.0f))
        throw std::invalid_argument("tree GDN rows: invalid convolution extent");
    conv_tree<true><<<dim3(C / S, count), S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, C, qk_heads, eps, plan, first);
    check("qwen4_tree_gdn_conv_rows");
}

void qwen4_tree_gdn_step_rows(const float* state, const float* h, int C,
                            const float* gate, const float* beta, const float* z,
                            const float* gamma, float eps, float* y, int h_k, int h_v,
                            const core::Qwen4TokenTree* plan, const core::Qwen4TreeMicroPlan* schedule,
                            int T, int first, int count, float* checkpoint, uint32_t* error,
                            void* stream, void* q81) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || !plan || !schedule || !checkpoint ||
        !error || !stream || C != 8192 || h_k != 16 || h_v != 32 || T < 1 || T > 8 ||
        first < 0 || count < 1 || first > T - count || !(eps > 0.0f))
        throw std::invalid_argument("tree GDN rows: invalid recurrence extent");
    if (q81) step_tree_rows<true><<<h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(
        state,h,C,gate,beta,z,gamma,eps,y,h_k,h_v,T,first,count,plan,schedule,checkpoint,error,(TreeQ81*)q81);
    else step_tree_rows<false><<<h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(
        state,h,C,gate,beta,z,gamma,eps,y,h_k,h_v,T,first,count,plan,schedule,checkpoint,error,nullptr);
    check("qwen4_tree_gdn_step_rows");
}
} // namespace strata::kernels
