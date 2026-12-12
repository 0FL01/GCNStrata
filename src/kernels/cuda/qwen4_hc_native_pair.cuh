// Include after fused_gr.cu's one-kernel primitives. Fixed paired body geometry,
// no serving selector. Reuse FLOW3's producer-before-consumer hierarchy only.
namespace strata::kernels {
namespace {
static_assert(N == 2048 && HC == 4 && LR == 256 && THREADS == 256);
struct PairBank {
    const int* codes;  // [row][K/32][8], signed bytes, original GGUF order
    const _Float16* scales;
};
struct PairPlanes {
    int8_t* low;
    int8_t* high;
    float* scale;
};
struct PairData {
    PairBank down, up; // Inject appended to Down
    PairPlanes x;      // caller owns 2*D bytes per plane and 2*HC floats
};
constexpr int pair_down = (LR + HC) / 4, pair_up = 2 * N / 32;
static_assert(pair_down == 65 && pair_up == 128 && pair_down <= 2 * ONE_ND);

__device__ __forceinline__ void pair_encode(PairPlanes p, int i, float x, float d) {
    int q = d > 0 && isfinite(x) ? int(nearbyintf(x / d)) : 0;
    q = max(-32639, min(32639, q));
    const int h = (q + 32896) / 256 - 128;
    p.high[i] = int8_t(h);
    p.low[i] = int8_t(q - 256 * h);
}
__device__ __forceinline__ float pair_peak(float x) {
    __shared__ float maxima[4];
#pragma unroll
    for (int d = 32; d; d >>= 1) x = fmaxf(x, __shfl_xor(x, d, 64));
    if (!(threadIdx.x & 63)) maxima[threadIdx.x >> 6] = x;
    __syncthreads();
    return fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
}
__device__ __forceinline__ void pair_norm(const GrMulti& m, PairPlanes x, int b) {
    norm_split_fast_body<true>(m, b / HC, b % HC);
    __syncthreads(); // published XN, including the in-place residual path
    float v[8], peak = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = m.xn[b * N + j * THREADS + threadIdx.x];
        peak = fmaxf(peak, fabsf(v[j]));
    }
    float d = pair_peak(peak) / 32639.f;
    if (!threadIdx.x) x.scale[b] = d;
#pragma unroll
    for (int j = 0; j < 8; ++j) pair_encode(x, b * N + j * THREADS + threadIdx.x, v[j], d);
}
__device__ __forceinline__ int pair_dot(const int* w, PairPlanes x, int group) {
    int h = 0, l = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = group * 8 + j;
        h = __builtin_amdgcn_sdot4(w[j], reinterpret_cast<const int*>(x.high)[i], h, false);
        l = __builtin_amdgcn_sdot4(w[j], reinterpret_cast<const int*>(x.low)[i], l, false);
    }
    return 256 * h + l;
}
__device__ __forceinline__ void pair_project(const GrMulti& m, PairData p, int row) {
    const int lane = threadIdx.x & 63;
    float sum[2] = {};
#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int group = c * 64 + lane, g = row * 256 + group;
        const float d = float(p.down.scales[g]);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            int dot = pair_dot(p.down.codes + g * 8, p.x, t * 256 + group);
            sum[t] = fmaf(float(dot) * d, p.x.scale[t * HC + c], sum[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        float v = sum[t];
#pragma unroll
        for (int d = 32; d; d >>= 1) v += __shfl_xor(v, d, 64);
        if (!lane) {
            if (row >= LR) m.a[t].inject_out[row - LR] = v;
            else {
                float z = v * .25f;
                m.a[t].lo[row] = z / (1.f + __expf(-z));
            }
        }
    }
}
__device__ __forceinline__ void pair_up_native(const GrMulti& m, PairBank w, int t, int bx) {
    __shared__ __align__(16) int8_t low[LR], high[LR];
    __shared__ float gate[HC][32];
    int i = threadIdx.x, j = i & 7, col = i >> 3, pos = 32 * bx + col;
    PairPlanes a{low, high, nullptr};
    float x = m.a[t].lo[i];
    float d = pair_peak(fabsf(x)) / 32639.f;
    pair_encode(a, i, x, d);
    __syncthreads();
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        int row = c * N + pos, g = row * 8 + j;
        float v = float(pair_dot(w.codes + 8 * g, a, j)) * float(w.scales[g]);
        v = xor8(v) * d;
        if (!j) gate[c][col] = m.xn[t * D + row] * sigmoidf_(v);
    }
    __syncthreads();
    if (i < 32) {
        float s = 0;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += gate[c][i];
        m.a[t].mixed[32 * bx + i] = s * .25f;
        one_quant32(m.a[t], bx, s * .25f);
    }
}
// All producers precede every consumer, no grid barrier, no extra polling
// point: one existing norm wait, then one existing Down wait per Up CTA.
// A single producer writes BOTH tokens, hence one shared Down count.
template<bool NativeUp>
__global__ void __launch_bounds__(THREADS, 3) pair_grid(GrMulti m, PairData p) {
    int b = blockIdx.x;
    if (b < pair_down) {
        if (b < 2 * HC) {
            pair_norm(m, p.x, b);
            one_signal(m.sync);
        }
        one_wait(m.sync, 2 * HC);
        pair_project(m, p, 4 * b + threadIdx.x / 64);
        one_signal(m.sync + 16);
        return;
    }
    int u = b - pair_down, t = u & 1, bx = u >> 1;
    if constexpr (NativeUp) {
        one_wait(m.sync + 16, pair_down);
        pair_up_native(m, p.up, t, bx);
    } else {
        __shared__ float sm[LR + 128];
        float* g = sm + LR;
        up_fast_body<true,1,1,true>(m, 2*bx, sm, g, m.sync + 16, pair_down, t);
        up_fast_body<true,1,2,true>(m, 2*bx+1, sm, g+64, nullptr, 0, t);
        __syncthreads();
        int i = threadIdx.x;
        if (i < 32) {
            float v = 0;
#pragma unroll
            for (int c = 0; c < HC; ++c) v += g[(i / 16) * 64 + c * 16 + i % 16];
            m.a[t].mixed[32 * bx + i] = v * .25f;
            one_quant32(m.a[t], bx, v * .25f);
        }
    }
    if (!threadIdx.x && __hip_atomic_fetch_add(m.sync + 32, 1u, __ATOMIC_ACQ_REL,
            __HIP_MEMORY_SCOPE_AGENT) == pair_up - 1) one_reset(m.sync);
}
// Caller checks occupancy once per device before capture. The stream owns
// zeroed kFusedGrSyncWords, xn, planes and outputs until completion. Never
// share this storage between concurrent graphs or partially alias residuals.
template<bool NativeUp>
bool launch_pair(const GrMulti& m, PairData p, hipStream_t stream) {
    if (m.T != 2 || !m.sync || !m.xn || !p.down.codes || !p.down.scales ||
        !p.x.low || !p.x.high || !p.x.scale || p.x.low == p.x.high ||
        (NativeUp && (!p.up.codes || !p.up.scales))) return false;
    for (int t = 0; t < 2; ++t) {
        const auto& a = m.a[t];
        if (!a.R || !a.w_norm || !a.rs || !a.lo || !a.inject_out || !a.mixed ||
            !a.q8_mixed || a.q8_cnt || !(a.eps > 0) || !std::isfinite(a.eps) ||
            (!NativeUp && (!a.w_up || a.w_up != m.a[0].w_up)) ||
            (a.apply && (!a.R_out || !a.bo_prev || !a.inj_prev || a.inj_prev == a.inject_out))) return false;
    }
    pair_grid<NativeUp><<<pair_down + pair_up, THREADS, 0, stream>>>(m, p);
    return true;
}
} // namespace
} // namespace strata::kernels
