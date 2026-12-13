// Include after fused_gr.cu's one-kernel primitives. Fixed paired body geometry,
// no serving selector. Reuse FLOW3's producer-before-consumer hierarchy only.
namespace strata::kernels {
namespace {
static_assert(N == 2048 && HC == 4 && LR == 256 && THREADS == 256);
struct PairBank {
    const int* codes;  // [row][K/32][8], signed bytes, original GGUF order
    const _Float16* scales;
    const unsigned* residual; // four words/G32: low nibble j, high j+16
    const _Float16* correction; // 4096 * residual quantum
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
// A signed nibble shifted into the upper half of a byte is 16*r. Thus
// dot4 consumes H unchanged, and 16*dr restores the missing factor of 256.
// No new activation planes, LDS, or publication points.
__device__ __forceinline__ float pair_correct(float base, PairBank w, int g,
                                               PairPlanes x, int group) {
    const auto* h = reinterpret_cast<const int*>(x.high) + 8*group;
    int v = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned r = w.residual[4*g+k];
        v = __builtin_amdgcn_sdot4(int((r << 4) & 0xf0f0f0f0u), h[k], v, false);
        v = __builtin_amdgcn_sdot4(int(r & 0xf0f0f0f0u), h[k+4], v, false);
    }
    return fmaf(float(v), float(w.correction[g]) * 0x1p-8f, base);
}
// Keep exactly the two float4s per thread in registers across the same
// ordered RMS reduction. Pack the rounded XN, not the pre-RMS numerator.
__device__ __forceinline__ void pair_norm_local(const GrMulti& m, PairPlanes x, int b) {
    const int c = b % HC, i = threadIdx.x;
    const auto& a = m.a[b / HC];
    const float gain = a.apply ? 2.f * sigmoidf_(a.inj_prev[c] * .25f) : 0.f;
    __shared__ float part[8], rs;
    float4 v[2];
    float ss = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int col = 4 * (i + j * THREADS), pos = c * N + col;
        auto r = *reinterpret_cast<const float4*>(a.R + pos);
        if (a.apply) {
            auto u = *reinterpret_cast<const float4*>(a.bo_prev + col);
            r = make_float4(fmaf(u.x,gain,r.x), fmaf(u.y,gain,r.y),
                            fmaf(u.z,gain,r.z), fmaf(u.w,gain,r.w));
            *reinterpret_cast<float4*>(a.R_out + pos) = r;
        }
        float square = r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
        ss += square;
        auto g = *reinterpret_cast<const float4*>(a.w_norm + pos);
        v[j] = make_float4(r.x*g.x,r.y*g.y,r.z*g.z,r.w*g.w);
    }
    float sum = warp_sum(ss);
    if (!(i & 31)) part[i >> 5] = sum;
    __syncthreads();
    if (!i) {
        float z = 0;
        for (int j = 0; j < 8; ++j) z += part[j];
        a.rs[c] = rs = rsqrtf(z / N + a.eps);
    }
    __syncthreads();
    float peak = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        auto& r = v[j];
        r = make_float4(r.x*rs,r.y*rs,r.z*rs,r.w*rs);
        reinterpret_cast<float4*>(m.xn + b*N)[i + THREADS*j] = r;
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(r.x),fabsf(r.y)), fmaxf(fabsf(r.z),fabsf(r.w))));
    }
    const float d = pair_peak(peak) / 32639.f;
    if (!i) x.scale[b] = d;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int k = b*N + 4*(i + THREADS*j);
        pair_encode(x,k,v[j].x,d); pair_encode(x,k+1,v[j].y,d);
        pair_encode(x,k+2,v[j].z,d); pair_encode(x,k+3,v[j].w,d);
    }
}

// Down-only correction: one physical load and nibble decode per weight
// word for both tokens. Feed the same H word to both dot chains. Keep the
// three accumulators independent and combine only at the G32 boundary.
__device__ __forceinline__ void pair_down_shared(PairData p, int g, int group,
                                                  int c, float d, float (&sum)[2]) {
    int hi[2] = {}, lo[2] = {}, corr[2] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned packed = p.down.residual[4*g+k];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int j = k + 4*half;
            int r = int((half ? packed : packed << 4) & 0xf0f0f0f0u);
            int w = p.down.codes[8*g+j];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                int i = 8*(group + 256*t) + j;
                int h = reinterpret_cast<const int*>(p.x.high)[i];
                int l = reinterpret_cast<const int*>(p.x.low)[i];
                hi[t] = __builtin_amdgcn_sdot4(w, h, hi[t], false);
                lo[t] = __builtin_amdgcn_sdot4(w, l, lo[t], false);
                corr[t] = __builtin_amdgcn_sdot4(r, h, corr[t], false);
            }
        }
    }
    float dr = float(p.down.correction[g]) * 0x1p-8f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        float base = __fmul_rn(float(256*hi[t]+lo[t]), d);
        float z = fmaf(float(corr[t]), dr, base);
        sum[t] = fmaf(z, p.x.scale[t*HC+c], sum[t]);
    }
}

template<int Unroll, bool Comp, bool Shared>
__device__ __forceinline__ void pair_project(const GrMulti& m, PairData p, int row) {
    const int lane = threadIdx.x & 63;
    float sum[2] = {};
#pragma unroll Unroll
    for (int c = 0; c < HC; ++c) {
        const int group = c * 64 + lane, g = row * 256 + group;
        const float d = float(p.down.scales[g]);
        if constexpr (Shared) {
            pair_down_shared(p, g, group, c, d, sum);
            continue;
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            int dot = pair_dot(p.down.codes + g * 8, p.x, t * 256 + group);
            float z = float(dot) * d;
            if constexpr (Comp) z = pair_correct(z, p.down, g, p.x, t * 256 + group);
            sum[t] = fmaf(z, p.x.scale[t * HC + c], sum[t]);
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
// Optional per-CTA wall clock only in a separate untimed instantiation.
// A mark samples thread zero, not a new barrier or a fence.
using PairTick = unsigned long long;
template<bool Trace>
__device__ __forceinline__ void pair_mark(PairTick* ticks, int stage) {
    if constexpr (Trace) if (!threadIdx.x) ticks[4*blockIdx.x+stage] = wall_clock64();
}

// Two complete early records instead of three partial ones. Keep both
// signed planes live across all four channels; use high for both dots.
__device__ __forceinline__ float pair_up_record(const int* w, const unsigned* r,
                                                float d, float dr, PairPlanes a, int j) {
    int hi = 0, lo = 0, corr = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int h = reinterpret_cast<const int*>(a.high)[8*j+k];
        int l = reinterpret_cast<const int*>(a.low)[8*j+k];
        unsigned packed = r[k & 3];
        int delta = int((k < 4 ? packed << 4 : packed) & 0xf0f0f0f0u);
        hi = __builtin_amdgcn_sdot4(w[k], h, hi, false);
        lo = __builtin_amdgcn_sdot4(w[k], l, lo, false);
        corr = __builtin_amdgcn_sdot4(delta, h, corr, false);
    }
    float base = __fmul_rn(float(256*hi+lo), d);
    return fmaf(float(corr), dr * 0x1p-8f, base);
}

template<bool Early, bool Trace, bool Comp, bool Complete>
__device__ __forceinline__ void pair_up_native(const GrMulti& m, PairBank w, int t, int bx, PairTick* ticks) {
    __shared__ __align__(16) int8_t low[LR], high[LR];
    __shared__ float gate[HC][32];
    int i = threadIdx.x, j = i & 7, col = i >> 3, pos = 32 * bx + col;
    PairPlanes a{low, high, nullptr};
    // Prefetch three Q8 records for W4: four spill a VGPR. The final
    // record and residuals are consumed after the existing acquire.
    constexpr int ahead = Complete ? 2 : Early ? (Comp ? HC-1 : HC) : 0;
    unsigned residual[2][4];
    float correction[2];
    int words[HC][8];
    float scales[HC];
    __shared__ float xn[HC][32];
    if constexpr (Early) {
#pragma unroll
        for (int c = 0; c < ahead; ++c) {
            int g = (c * N + pos) * 8 + j;
#pragma unroll
            for (int k = 0; k < 8; ++k) words[c][k] = w.codes[8*g+k];
            scales[c] = float(w.scales[g]);
            if constexpr (Complete) {
#pragma unroll
                for (int k = 0; k < 4; ++k) residual[c][k] = w.residual[4*g+k];
                correction[c] = float(w.correction[g]);
            }
        }
    }
    one_wait(m.sync + 16, pair_down);
    pair_mark<Trace>(ticks,1);
    float x = m.a[t].lo[i];
    if constexpr (Early) {
        // Each live lane fetches one element. Reuse the peak barrier and
        // avoid keeping four strided loads live across the whole projection.
        if (i < HC * 32) xn[i/32][i%32] = m.xn[t*D+(i/32)*N+32*bx+i%32];
    }
    // A lone NaN would otherwise be ignored by fmax and encoded as zero.
    // For R1 make the scale infinite: all codes are zero and 0*inf makes
    // the downstream mixed result nonfinite, rejected by the comparator.
    float d = pair_peak(Early && !isfinite(x) ? INFINITY : fabsf(x)) / 32639.f;
    pair_encode(a, i, x, d);
    __syncthreads();
    pair_mark<Trace>(ticks,2);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        int row = c * N + pos, g = row * 8 + j;
        if constexpr (Complete) {
            float z = pair_up_record(c < ahead ? words[c] : w.codes + 8*g,
                                     c < ahead ? residual[c] : w.residual + 4*g,
                                     c < ahead ? scales[c] : float(w.scales[g]),
                                     c < ahead ? correction[c] : float(w.correction[g]), a, j);
            float v = xor8(z) * d;
            if (!j) gate[c][col] = sigmoidf_(v);
            continue;
        }
        int dot = pair_dot(c < ahead ? words[c] : w.codes + 8*g, a, j);
        float scale = c < ahead ? scales[c] : float(w.scales[g]);
        float base = __fmul_rn(float(dot), scale);
        float v;
        if constexpr (Comp) {
            v = xor8(pair_correct(base, w, g, a, j));
        } else {
            // Preserve R19's contracted first XOR: the remote product is
            // rounded for the shuffle, the local one is fused into the sum.
            v = fmaf(float(dot), scale, __shfl_xor(base, 4, 64));
            v += __shfl_xor(v, 2, 64);
            v += __shfl_xor(v, 1, 64);
        }
        v *= d;
        if (!j) gate[c][col] = Early ? sigmoidf_(v) : m.xn[t * D + row] * sigmoidf_(v);
    }
    __syncthreads();
    if (i < 32) {
        float s = 0;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            if constexpr (Early) s = __fadd_rn(s,__fmul_rn(xn[c][i],gate[c][i]));
            else s += gate[c][i];
        }
        m.a[t].mixed[32 * bx + i] = s * .25f;
        one_quant32(m.a[t], bx, s * .25f);
    }
    pair_mark<Trace>(ticks,3);
}
// All producers precede every consumer, no grid barrier, no extra polling
// point: one existing norm wait, then one existing Down wait per Up CTA.
// A single producer writes BOTH tokens, hence one shared Down count.
template<int Mode, bool Trace = false>
__global__ void __launch_bounds__(THREADS, (Mode >= 3 ? 4 : 3)) pair_grid(GrMulti m, PairData p, PairTick* ticks) {
    pair_mark<Trace>(ticks,0);
    int b = blockIdx.x;
    if (b < pair_down) {
        if (b < 2 * HC) {
            if constexpr (Mode >= 4) pair_norm_local(m,p.x,b);
            else pair_norm(m, p.x, b);
            pair_mark<Trace>(ticks,1);
            one_signal(m.sync);
        }
        one_wait(m.sync, 2 * HC);
        pair_mark<Trace>(ticks,2);
        pair_project<Mode == 5 ? 2 : 1, Mode == 6, Mode == 7>(m, p, 4 * b + threadIdx.x / 64);
        pair_mark<Trace>(ticks,3);
        one_signal(m.sync + 16);
        return;
    }
    int u = b - pair_down, t = u & 1, bx = u >> 1;
    if constexpr (Mode >= 2) {
        pair_up_native<(Mode >= 3),Trace,Mode == 6 || Mode >= 8,Mode == 9>(m, p.up, t, bx, ticks);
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
template<int Mode, bool Trace = false>
bool launch_pair(const GrMulti& m, PairData p, hipStream_t stream, PairTick* ticks = nullptr) {
    static_assert(Mode >= 1 && Mode <= 9);
    constexpr bool NativeUp = Mode >= 2;
    if constexpr (Mode == 6 || Mode == 7)
        if (!p.down.residual || !p.down.correction) return false;
    if constexpr (Mode == 6 || Mode >= 8)
        if (!p.up.residual || !p.up.correction) return false;
    if (Trace && !ticks) return false;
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
    pair_grid<Mode,Trace><<<pair_down + pair_up, THREADS, 0, stream>>>(m, p, ticks);
    return true;
}
} // namespace
} // namespace strata::kernels
