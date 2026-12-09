// Included inside strata::kernels after the unchanged norm/up kernels.
// Component API only: no environment switch or production dispatch change.
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
namespace {
static_assert(N == 2048 && HC == 4 && LR == 256);

template<int T, int BT, int TILE>
__device__ __forceinline__ void q4_hc_stage(const GrMulti& m, int h, float4* dst) {
    for (int i = int(threadIdx.x); i < T * (TILE / 4); i += BT) {
        const int token = i / (TILE / 4), part = i % (TILE / 4);
        const float* src = m.xn + size_t(token) * D + size_t(h) * TILE + part * 4;
        // The same planar float4 layout as stage_htile, including its bank
        // mapping; only the tile extent and cooperating block size differ.
        dst[size_t(token) * (TILE / 4) + (part & 1) * (TILE / 8) + (part >> 1)] =
            *reinterpret_cast<const float4*>(src);
    }
}

template<int T, int BT, int TILE>
__global__ void __launch_bounds__(BT) q4_hc_down_rows_kernel(GrMulti m) {
    static_assert(BT == 64 || BT == 128);
    static_assert(TILE % 256 == 0 && D % TILE == 0);
    constexpr int W = BT / 32, Q = TILE / 256, NTILES = D / TILE;
    extern __shared__ __align__(16) float4 tiles[];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int global_row = int(blockIdx.x) * W + warp;
    const bool inject = global_row >= LR;
    const int row = inject ? global_row - LR : global_row;
    const bool active = global_row < LR + HC && (!inject || m.a[0].w_inject);
    const uint16_t* matrix = inject && active ? m.a[0].w_inject : m.a[0].w_down;
    const auto* weights = reinterpret_cast<const uint4*>(matrix + size_t(active ? row : 0) * D);
    constexpr size_t buffer = size_t(T) * (TILE / 4);
    uint4 current[Q], next[Q];
    float acc[T] = {};
    if (active) {
#pragma unroll
        for (int q = 0; q < Q; ++q) current[q] = __ldg(weights + lane + 32 * q);
    }
    q4_hc_stage<T,BT,TILE>(m, 0, tiles);
    q4_hc_stage<T,BT,TILE>(m, 1, tiles + buffer);
#pragma unroll 1
    for (int h = 0; h < NTILES; ++h) {
        if (active && h + 1 < NTILES) {
#pragma unroll
            for (int q = 0; q < Q; ++q)
                next[q] = __ldg(weights + (h + 1) * (TILE / 8) + lane + 32 * q);
        }
        __syncthreads();
        const float4* tile = tiles + (h & 1) * buffer;
        if (active) {
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const int chunk = lane + 32 * q;
                const Bf16x8 w = unpack8(current[q]);
#pragma unroll
                for (int token = 0; token < T; ++token) {
                    const float4* x = tile + size_t(token) * (TILE / 4);
                    // h/q still visits lane, lane+32, lane+64, ... in order.
                    // Each term is the same eight ordered FMAs as staged down.
                    acc[token] += dot8u(w, x[chunk], x[TILE / 8 + chunk]);
                }
            }
        }
        __syncthreads();
        if (h + 2 < NTILES) q4_hc_stage<T,BT,TILE>(m, h + 2, tiles + (h & 1) * buffer);
        if (active && h + 1 < NTILES) {
#pragma unroll
            for (int q = 0; q < Q; ++q) current[q] = next[q];
        }
    }
    if (!active) return;
#pragma unroll
    for (int token = 0; token < T; ++token) {
        const float sum = warp_sum(acc[token]);
        if (lane == token) {
            if (inject) m.a[token].inject_out[row] = sum;
            else {
                const float x = sum / float(HC);
                m.a[token].lo[row] = x / (1.0f + __expf(-x));
            }
        }
    }
}

template<int BT, int TILE>
void q4_hc_down_rows(const GrMulti& m, cudaStream_t stream) {
    const unsigned blocks = unsigned((LR + HC + BT / 32 - 1) / (BT / 32));
    const size_t lds = size_t(2 * m.T * TILE) * sizeof(float);
#define Q4_HC_CASE(T) case T: q4_hc_down_rows_kernel<T,BT,TILE><<<blocks,BT,lds,stream>>>(m); break
    switch (m.T) {
        Q4_HC_CASE(1); Q4_HC_CASE(2); Q4_HC_CASE(3); Q4_HC_CASE(4);
        Q4_HC_CASE(5); Q4_HC_CASE(6); Q4_HC_CASE(7); Q4_HC_CASE(8);
    }
#undef Q4_HC_CASE
}

// Separate the activation-staging cost from row/CTA geometry. Every output
// retains one logical warp and the original h/q K order. Independent token
// groups are interleaved in the CTA index so nearby CTAs can reuse the same
// immutable weight rows through the cache; no cache residency is assumed.
template<int T, int TOKENS, int PREFETCH_CHUNKS>
__global__ void __launch_bounds__(128) q4_hc_down_direct_kernel(GrMulti m) {
    static_assert(T >= 1 && T <= 8 && TOKENS >= 1 && TOKENS <= T);
    static_assert(PREFETCH_CHUNKS == 1 || PREFETCH_CHUNKS == 4);
    constexpr int BT = 128, W = BT / 32, GROUPS = (T + TOKENS - 1) / TOKENS;
    // A one-chunk prefetch retains the same32 ordered per-lane chunk sums,
    // but prevents four unrolled chunks from extending activation lifetimes.
    // This path has no staging barriers, so smaller register tiles do not
    // repeat the activation-staging work of rejected variants1/2.
    constexpr int Q = PREFETCH_CHUNKS, TILE = 256 * Q, NTILES = D / TILE;
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int global_row = (int(blockIdx.x) / GROUPS) * W + warp;
    const int first_token = (int(blockIdx.x) % GROUPS) * TOKENS;
    const bool inject = global_row >= LR;
    const int row = inject ? global_row - LR : global_row;
    const bool active = global_row < LR + HC && (!inject || m.a[0].w_inject);
    if (!active) return;
    const uint16_t* matrix = inject ? m.a[0].w_inject : m.a[0].w_down;
    const auto* weights = reinterpret_cast<const uint4*>(matrix + size_t(row) * D);
    uint4 current[Q], next[Q];
    float acc[TOKENS] = {};
#pragma unroll
    for (int q = 0; q < Q; ++q) current[q] = __ldg(weights + lane + 32 * q);
#pragma unroll 1
    for (int h = 0; h < NTILES; ++h) {
        if (h + 1 < NTILES) {
#pragma unroll
            for (int q = 0; q < Q; ++q)
                next[q] = __ldg(weights + (h + 1) * (TILE / 8) + lane + 32 * q);
        }
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const int chunk = h * (TILE / 8) + lane + 32 * q;
            const Bf16x8 w = unpack8(current[q]);
#pragma unroll
            for (int local_token = 0; local_token < TOKENS; ++local_token) {
                const int token = first_token + local_token;
                if (token < T) {
                    const float* x = m.xn + size_t(token) * D + chunk * 8;
                    acc[local_token] += dot8u_ptr(w, x);
                }
            }
        }
        if (h + 1 < NTILES) {
#pragma unroll
            for (int q = 0; q < Q; ++q) current[q] = next[q];
        }
    }
#pragma unroll
    for (int local_token = 0; local_token < TOKENS; ++local_token) {
        const int token = first_token + local_token;
        if (token < T) {
            const float sum = warp_sum(acc[local_token]);
            if (lane == local_token) {
                if (inject) m.a[token].inject_out[row] = sum;
                else {
                    const float x = sum / float(HC);
                    m.a[token].lo[row] = x / (1.0f + __expf(-x));
                }
            }
        }
    }
}

template<int MAX_TOKENS, int PREFETCH_CHUNKS = 4>
void q4_hc_down_direct(const GrMulti& m, cudaStream_t stream) {
    constexpr unsigned row_blocks = unsigned((LR + HC + 3) / 4);
#define Q4_HC_DIRECT_CASE(T) case T: { \
    constexpr int tokens = T < MAX_TOKENS ? T : MAX_TOKENS; \
    q4_hc_down_direct_kernel<T,tokens,PREFETCH_CHUNKS><<<row_blocks * ((T + tokens - 1) / tokens),128,0,stream>>>(m); \
    break; }
    switch (m.T) {
        Q4_HC_DIRECT_CASE(1); Q4_HC_DIRECT_CASE(2); Q4_HC_DIRECT_CASE(3); Q4_HC_DIRECT_CASE(4);
        Q4_HC_DIRECT_CASE(5); Q4_HC_DIRECT_CASE(6); Q4_HC_DIRECT_CASE(7); Q4_HC_DIRECT_CASE(8);
    }
#undef Q4_HC_DIRECT_CASE
}
} // namespace
#endif

bool fused_gr_qwen4_narrow(const FusedGrArgs* a, int n_tok, float* xn_scratch,
                           int variant, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    if (!a || !xn_scratch || !stream || n_tok < 1 || n_tok > 8 || variant < 1 || variant > 8) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess || prop.warpSize != 64 ||
        !gfx_arch_is(prop.gcnArchName, "gfx906")) return false;
    GrMulti m{};m.T=n_tok;m.xn=xn_scratch;
    for (int t=0;t<n_tok;++t) {
        const auto& x=a[t];
        if (!x.R || !x.w_norm || !x.w_down || !x.w_up || !x.lo || !x.rs || !x.mixed ||
            (x.w_inject && !x.inject_out) || (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) ||
            x.q8_down || x.q8_up || x.q8_inject || x.s_down || x.s_up || x.q8_mixed ||
            x.w_down!=a[0].w_down || x.w_up!=a[0].w_up || x.w_inject!=a[0].w_inject || x.w_norm!=a[0].w_norm)
            return false;
        m.a[t]=x;
    }
    const auto s=static_cast<cudaStream_t>(stream);
    gr_norm_split_fast_kernel<<<dim3(unsigned(n_tok),HC),THREADS,0,s>>>(m);
    switch (variant) {
        case 1: q4_hc_down_rows<128,512>(m,s); break;
        case 2: q4_hc_down_rows<64,256>(m,s); break;
        case 3: q4_hc_down_rows<128,1024>(m,s); break;
        case 4: q4_hc_down_rows<64,1024>(m,s); break;
        case 5: q4_hc_down_direct<8>(m,s); break;
        case 6: q4_hc_down_direct<2>(m,s); break;
        case 7: q4_hc_down_direct<8,1>(m,s); break;
        case 8: q4_hc_down_direct<2,1>(m,s); break;
    }
    gr_up_fast_kernel<<<UPM_BLOCKS,THREADS,0,s>>>(m);
    return true;
#else
    (void)a;(void)n_tok;(void)xn_scratch;(void)variant;(void)stream;return false;
#endif
}
