// Derived from 77f894d2 comp_high8. T1 uses the same lane and reduction
// topology, not a second residual read or an alias of the live row.
namespace strata::kernels {
namespace {
static_assert(N == 2048 && HC == 4 && LR == 256 && THREADS == 256);
struct PairBank {
    const int* codes;  // [row][K/32][8], signed bytes, original GGUF order
    const _Float16* scales;
    const unsigned* residual;
    const _Float16* correction;
};
struct PairPlanes {
    int8_t* low;
    int8_t* high;
    float* scale;
};
struct PairData {
    PairBank down, up; // Inject appended to Down
    uint32_t* invalid; // sticky mapped owner error, inspected after window sync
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
__device__ __forceinline__ void pair_norm_local(const GrMulti& m, PairPlanes x, int b, uint32_t* invalid) {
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
        if (!isfinite(r.x) || !isfinite(r.y) || !isfinite(r.z) || !isfinite(r.w)) atomicExch(invalid, 1u);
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

template<int T>
__device__ __forceinline__ void pair_project(const GrMulti& m, PairData p, int row) {
    const int lane = threadIdx.x & 63;
    float sum[T] = {};
#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int group = c * 64 + lane, g = row * 256 + group;
        const float d = float(p.down.scales[g]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            int dot = pair_dot(p.down.codes + g * 8, p.x, t * 256 + group);
            float z = pair_correct(float(dot) * d, p.down, g, p.x, t * 256 + group);
            sum[t] = fmaf(z, p.x.scale[t * HC + c], sum[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = sum[t];
#pragma unroll
        for (int d = 32; d; d >>= 1) v += __shfl_xor(v, d, 64);
        if (!lane) {
            if (!isfinite(v)) atomicExch(p.invalid, 1u);
            if (row >= LR) m.a[t].inject_out[row - LR] = v;
            else {
                float z = v * .25f;
                m.a[t].lo[row] = z / (1.f + __expf(-z));
            }
        }
    }
}
__device__ __forceinline__ void pair_up_native(const GrMulti& m, PairBank w, int t, int bx, uint32_t* invalid) {
    __shared__ __align__(16) int8_t low[LR], high[LR];
    __shared__ float gate[HC][32];
    int i = threadIdx.x, j = i & 7, col = i >> 3, pos = 32 * bx + col;
    PairPlanes a{low, high, nullptr};
    // Three Q8 records fit across the acquire; leave the last and W4 until after it.
    constexpr int ahead = HC - 1;
    int words[HC][8];
    float scales[HC];
    __shared__ float xn[HC][32];
#pragma unroll
    for (int c = 0; c < ahead; ++c) {
        int g = (c * N + pos) * 8 + j;
#pragma unroll
        for (int k = 0; k < 8; ++k) words[c][k] = w.codes[8*g+k];
        scales[c] = float(w.scales[g]);
    }
    one_wait(m.sync + 16, pair_down);
    float x = m.a[t].lo[i];
    if (i < HC * 32) xn[i/32][i%32] = m.xn[t*D+(i/32)*N+32*bx+i%32];
    float d = pair_peak(!isfinite(x) ? INFINITY : fabsf(x)) / 32639.f;
    pair_encode(a, i, x, d);
    __syncthreads();
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        int row = c * N + pos, g = row * 8 + j;
        int dot = pair_dot(c < ahead ? words[c] : w.codes + 8*g, a, j);
        float scale = c < ahead ? scales[c] : float(w.scales[g]);
        float base = __fmul_rn(float(dot), scale);
        float v = xor8(pair_correct(base, w, g, a, j)) * d;
        if (!j) gate[c][col] = sigmoidf_(v);
    }
    __syncthreads();
    if (i < 32) {
        float s = 0;
#pragma unroll
        for (int c = 0; c < HC; ++c) s = __fadd_rn(s, __fmul_rn(xn[c][i], gate[c][i]));
        if (!isfinite(s)) atomicExch(invalid, 1u);
        m.a[t].mixed[32 * bx + i] = s * .25f;
        one_quant32(m.a[t], bx, s * .25f);
    }
}
// All producers precede every consumer, no grid barrier, no extra polling
// point: one existing norm wait, then one existing Down wait per Up CTA.
// A single producer writes BOTH tokens, hence one shared Down count.
template<int T>
__global__ void __launch_bounds__(THREADS, 4) pair_grid(GrMulti m, PairData p) {
    int b = blockIdx.x;
    if (b < pair_down) {
        if (b < T * HC) {
            pair_norm_local(m, p.x, b, p.invalid);
            one_signal(m.sync);
        }
        one_wait(m.sync, T * HC);
        pair_project<T>(m, p, 4 * b + threadIdx.x / 64);
        one_signal(m.sync + 16);
        return;
    }
    int u = b - pair_down;
    pair_up_native(m, p.up, u % T, u / T, p.invalid);
    if (!threadIdx.x && __hip_atomic_fetch_add(m.sync + 32, 1u, __ATOMIC_ACQ_REL,
            __HIP_MEMORY_SCOPE_AGENT) == T * N / 32 - 1) one_reset(m.sync);
}
} // namespace

int hc_pair_resident(int device) {
    int cu = 0, singles = 0, pairs = 0;
    if (hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&singles, pair_grid<1>, THREADS, 0) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&pairs, pair_grid<2>, THREADS, 0) != hipSuccess ||
        singles * cu < pair_down + N / 32 || pairs * cu < pair_down + pair_up) return 0;
    return pairs * cu;
}

bool hc_pair_read(const FusedGrArgs* a, int n, float* xn, unsigned* sync, const uint8_t* bank,
                  uint8_t* scratch, uint32_t* invalid, void* stream) {
    if (!a || n < 1 || n > kFusedGrMaxT || !xn || !sync || !bank || !scratch || !invalid) return false;
    auto view = [](const uint8_t* b, int groups) -> PairBank {
        return {(const int*)b, (const _Float16*)(b + groups*32),
                (const unsigned*)(b + groups*34), (const _Float16*)(b + groups*50)};
    };
    PairData p{view(bank, kPairDownGroups),
               view(bank + kPairDownGroups*kPairGroupBytes, kPairUpGroups), invalid,
               {(int8_t*)scratch, (int8_t*)scratch + 2 * D, (float*)(scratch + 4 * D)}};
    for (int i = 0; i < n; ++i) {
        const auto& r = a[i];
        if (!r.R || !r.w_norm || !r.lo || !r.rs || !r.inject_out || !r.mixed || !r.q8_mixed || r.q8_cnt ||
            !(r.eps > 0) || !std::isfinite(r.eps) ||
            (r.apply && (r.R_out != r.R || !r.bo_prev || !r.inj_prev || r.inj_prev == r.inject_out))) return false;
    }
    // Odd microgroups: serialize the tail on the same stream and reuse only
    // plane/sync storage. Caller already assigned each row's Q8_1 destination.
    for (int i = 0; i < n; i += 2) {
        GrMulti m{};
        m.sync = sync;
        m.xn = xn + i * D;
        m.T = n - i >= 2 ? 2 : 1;
        for (int t = 0; t < m.T; ++t) m.a[t] = a[i + t];
        if (m.T == 2) pair_grid<2><<<pair_down + pair_up, THREADS, 0, (hipStream_t)stream>>>(m, p);
        else pair_grid<1><<<pair_down + N / 32, THREADS, 0, (hipStream_t)stream>>>(m, p);
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
}
} // namespace strata::kernels
