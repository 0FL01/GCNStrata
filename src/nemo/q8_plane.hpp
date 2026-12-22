// Included inside nemo after QBlock. Layout: all signed bytes, then all
// original half scales. Both planes use the same row grouping, no padding.
namespace plane_detail {
using Octet = signed char __attribute__((ext_vector_type(8)));
using Inputs = float __attribute__((ext_vector_type(8), aligned(16)));

// A lane consumes one aligned 16-byte vector. Four adjacent lanes share
// one 32-bit scale pair. Offsets below count octets per original row.
using Pair = signed char __attribute__((ext_vector_type(16)));
using Words = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
static_assert(sizeof(Pair) == 16 && alignof(Pair) >= 16 && sizeof(__half) == 2);
static_assert(sizeof(Words) == 16 && alignof(Words) >= 16);

__host__ __device__ inline const uint32_t* scale_tail(const Pair* q, int rows, int cols) {
    return reinterpret_cast<const uint32_t*>(q + (rows/2)*cols);
}

__global__ void split_pairs(const QBlock* src, Pair* q, uint32_t* d,
                            int blocks_per_row, int pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int first = i + (i / blocks_per_row) * blocks_per_row;
    const QBlock& a = src[first];
    const QBlock& b = src[first + blocks_per_row];
    const __half scales[2] = {a.d, b.d};
    __builtin_memcpy(d+i, scales, sizeof(uint32_t));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        Octet lo, hi;
        __builtin_memcpy(&lo, a.q + 8*j, 8);
        __builtin_memcpy(&hi, b.q + 8*j, 8);
        Pair v;
        v.lo = lo;
        v.hi = hi;
        q[4*i+j] = v;
    }
}

template<int Rows>
__device__ __forceinline__ void load_pairs(const Pair* q, const uint32_t* d,
        int n, int row, int k, Octet (&v)[Rows], __half (&scale)[Rows]) {
    static_assert(Rows % 2 == 0);
#pragma unroll
    for (int r = 0; r < Rows; r += 2) {
        int i = ((row+r)/2)*n + k;
        Pair w = q[i];
        uint32_t s = d[i/4];
        v[r] = w.lo;
        v[r+1] = w.hi;
        __builtin_memcpy(scale+r, &s, sizeof(s));
    }
}

// One row pair per wave: eight products per lane, scale FMA and wave tree.
__device__ __forceinline__ void project_rows(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int n, int row) {
    int lane = threadIdx.x % 64;
    float acc[2] = {};
#pragma unroll 2
    for (int k = lane; k < n; k += 64) {
        Inputs a = x[k];
        Octet weights[2];
        __half scales[2];
        load_pairs(q, d, n, row, k, weights, scales);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            Octet v = weights[r];
            float dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(float(v[j]), a[j], dot);
            acc[r] = fmaf(__half2float(scales[r]), dot, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        for (int delta = 32; delta; delta >>= 1)
            acc[r] += __shfl_down(acc[r], delta, 64);
        if (!lane) y[row+r] = acc[r];
    }
}

__global__ void rows(const Pair* __restrict__ q, const uint32_t* __restrict__ d,
                     const Inputs* __restrict__ x, float* __restrict__ y, int n, int out) {
    int row = (blockIdx.x * 4 + threadIdx.x / 64) * 2;
    if (row >= out) return;
    project_rows(q, d, x, y, n, row);
}

// gfx906: wave64, four 16-lane DPP rows. Only the low half of each
// successive group feeds lane zero. Let LLVM schedule DPP hazards.
__device__ __forceinline__ float reduce_first(float v) {
    v += __shfl_down(v,32,64);
    v += __shfl_down(v,16,64);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x128,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x104,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x4e,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0xb1,15,15,false));
    return v;
}

template<int Rows>
__device__ __forceinline__ void store_tile(float (&acc)[Rows], float* y, int row, int lane) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = reduce_first(acc[r]);
    if (!lane) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) y[row+r] = acc[r];
    }
}

// Four rows per wave. Keep the lookahead in raw form: no conversions
// dependent on the new VMEM reads until the previous stripe is consumed.
struct Stripe {
    Inputs a;
    Octet v[4];
    __half scale[4];
};

template<int N>
__device__ __forceinline__ Stripe fetch_stripe(const Pair* q, const uint32_t* d,
        const Inputs* x, int k) {
    Stripe p;
    p.a = x[k];
    load_pairs(q, d, N, 0, k, p.v, p.scale);
    return p;
}

template<int N>
__device__ __forceinline__ void stream_four_rows(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int base) {
    static_assert(N == 384 || N == 512);
    const int lane = threadIdx.x % 64;
    const int row = base + 4 * __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    q += (row/2)*N;
    d += (row/2)*(N/4);
    float acc[4] = {};
    Stripe current = fetch_stripe<N>(q, d, x, lane);
#pragma unroll
    for (int k = 0; k < N; k += 64) {
        Stripe next;
        if (k + 64 < N) next = fetch_stripe<N>(q, d, x, lane + k + 64);
        // Bound the scheduling window to two stripes. Not a waitcnt or
        // a workgroup barrier: the next stripe can still be in flight.
        __builtin_amdgcn_sched_barrier(0);
        float dot[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                dot[r] = fmaf(float(current.v[r][j]), current.a[j], dot[r]);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[r] = fmaf(__half2float(current.scale[r]), dot[r], acc[r]);
        if (k + 128 < N) __builtin_amdgcn_sched_barrier(0);
        if (k + 64 < N) current = next;
    }
    store_tile(acc, y, row, lane);
}

template<int N>
__global__ void __launch_bounds__(256) streamed(const Pair* q, const uint32_t* d,
        const Inputs* x, float* y) {
    stream_four_rows<N>(q, d, x, y, blockIdx.x * 16);
}

// Full tiles only. Trade two K steps x two rows for one x four: same
// four independent dot chains, half the X loads but fewer waves per grid.
template<int Rows, int Steps>
__global__ void __launch_bounds__(256) tiled(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int n) {
    const int row = (blockIdx.x*4 + threadIdx.x/64)*Rows, lane = threadIdx.x%64;
    float acc[Rows] = {};
    for (int base = 0; base < n; base += 64*Steps) {
        Inputs a[Steps];
        Octet weights[Steps][Rows];
        float scales[Steps][Rows], dot[Steps][Rows] = {};
#pragma unroll
        for (int t = 0; t < Steps; ++t) {
            int k = base + 64*t;
            a[t] = x[k+lane];
            __half scale[Rows];
            load_pairs(q, d, n, row, k+lane, weights[t], scale);
#pragma unroll
            for (int r = 0; r < Rows; ++r) scales[t][r] = __half2float(scale[r]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int t = 0; t < Steps; ++t) {
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    dot[t][r] = fmaf(float(weights[t][r][j]), a[t][j], dot[t][r]);
            }
        }
#pragma unroll
        for (int t = 0; t < Steps; ++t) {
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                acc[r] = fmaf(scales[t][r], dot[t][r], acc[r]);
        }
    }
    store_tile(acc, y, row, lane);
}

// Direct gfx906 int8 -> float via SDWA SEXT byte selectors (no v_bfe_i32 or
// weight byte shifts). Preserves exact FMA chaining, stripe order and ties.
template<int B>
__device__ __forceinline__ float cvt_i8_f32(uint32_t packed) {
    static_assert(B >= 0 && B < 4);
#if defined(__HIP_DEVICE_COMPILE__)
    float out;
    if constexpr (B == 0) __asm__("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0" : "=v"(out) : "v"(packed));
    else if constexpr (B == 1) __asm__("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1" : "=v"(out) : "v"(packed));
    else if constexpr (B == 2) __asm__("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2" : "=v"(out) : "v"(packed));
    else __asm__("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3" : "=v"(out) : "v"(packed));
    return out;
#else
    return float(static_cast<signed char>((packed >> (8 * B)) & 0xffu));
#endif
}
struct QuadWeights { Words p[2]; __half scale[4]; };
template<int N>
__device__ __forceinline__ QuadWeights fetch_quad(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, int lane, int lane4, int stripe) {
    QuadWeights w;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const Pair raw = q[g * N + stripe * 64 + lane];
        __builtin_memcpy(&w.p[g], &raw, sizeof(Words));
        const uint32_t s = d[g * (N / 4) + stripe * 16 + lane4];
        __builtin_memcpy(w.scale + 2 * g, &s, sizeof(s));
    }
    return w;
}
template<int B>
__device__ __forceinline__ void fma_quad_byte(const uint32_t (&w)[4], float a, float (&dot)[4]) {
    float f[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) f[r] = cvt_i8_f32<B>(w[r]);
#pragma unroll
    for (int r = 0; r < 4; ++r) dot[r] = fmaf(f[r], a, dot[r]);
}
__device__ __forceinline__ void accumulate_quad(const QuadWeights& w, const Inputs& a, float (&acc)[4]) {
    float dot[4] = {};
    const uint32_t lo[4] = {w.p[0][0], w.p[0][2], w.p[1][0], w.p[1][2]};
    const uint32_t hi[4] = {w.p[0][1], w.p[0][3], w.p[1][1], w.p[1][3]};
    fma_quad_byte<0>(lo, a[0], dot); fma_quad_byte<1>(lo, a[1], dot);
    fma_quad_byte<2>(lo, a[2], dot); fma_quad_byte<3>(lo, a[3], dot);
    fma_quad_byte<0>(hi, a[4], dot); fma_quad_byte<1>(hi, a[5], dot);
    fma_quad_byte<2>(hi, a[6], dot); fma_quad_byte<3>(hi, a[7], dot);
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = fmaf(__half2float(w.scale[r]), dot[r], acc[r]);
}
// Mode 1: unchanged 4-row-per-wave schedule with direct SDWA int8 -> float.
template<int N>
__global__ void __launch_bounds__(256) streamed_sdwa(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const Inputs* __restrict__ x, float* __restrict__ y) {
    static_assert(N == 384 || N == 512);
    constexpr int Stripes = N / 64;
    const int lane = int(threadIdx.x & 63), lane4 = lane >> 2;
    const int row = blockIdx.x * 16 + 4 * __builtin_amdgcn_readfirstlane(int(threadIdx.x >> 6));
    q += size_t(row / 2) * N; d += size_t(row / 2) * (N / 4);
    float acc[4] = {};
    Inputs a = x[lane];
    QuadWeights cur = fetch_quad<N>(q, d, lane, lane4, 0);
#pragma unroll
    for (int s = 0; s < Stripes; ++s) {
        Inputs na; QuadWeights nxt;
        if (s + 1 < Stripes) { na = x[(s + 1) * 64 + lane]; nxt = fetch_quad<N>(q, d, lane, lane4, s + 1); }
        __builtin_amdgcn_sched_barrier(0);
        accumulate_quad(cur, a, acc);
        if (s + 2 < Stripes) __builtin_amdgcn_sched_barrier(0);
        if (s + 1 < Stripes) { a = na; cur = nxt; }
    }
    store_tile(acc, y, row, lane);
}
// Mode 2: 8 rows per wave reusing each activation stripe across two 4-row groups.
template<int N>
__global__ void __launch_bounds__(256) streamed_sdwa8(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const Inputs* __restrict__ x, float* __restrict__ y) {
    static_assert(N == 384 || N == 512);
    constexpr int Stripes = N / 64;
    const int lane = int(threadIdx.x & 63), lane4 = lane >> 2;
    const int row = blockIdx.x * 32 + 8 * __builtin_amdgcn_readfirstlane(int(threadIdx.x >> 6));
    const Pair *q0 = q + size_t(row / 2) * N, *q1 = q0 + 2 * N;
    const uint32_t *d0 = d + size_t(row / 2) * (N / 4), *d1 = d0 + 2 * (N / 4);
    float acc0[4] = {}, acc1[4] = {};
    Inputs a = x[lane];
    QuadWeights g0 = fetch_quad<N>(q0, d0, lane, lane4, 0);
#pragma unroll
    for (int s = 0; s < Stripes; ++s) {
        QuadWeights g1 = fetch_quad<N>(q1, d1, lane, lane4, s);
        __builtin_amdgcn_sched_barrier(0);
        accumulate_quad(g0, a, acc0);
        if (s + 1 < Stripes) { __builtin_amdgcn_sched_barrier(0); g0 = fetch_quad<N>(q0, d0, lane, lane4, s + 1); }
        __builtin_amdgcn_sched_barrier(0);
        accumulate_quad(g1, a, acc1);
        // Both groups must retire before the next stripe. Without this
        // dependency LLVM hoists the independent group (256 VGPR + spills).
        asm volatile("" :: "v"(acc0[0]), "v"(acc0[1]), "v"(acc0[2]), "v"(acc0[3]),
                           "v"(acc1[0]), "v"(acc1[1]), "v"(acc1[2]), "v"(acc1[3]) : "memory");
        if (s + 1 < Stripes) { __builtin_amdgcn_sched_barrier(0); a = x[(s + 1) * 64 + lane]; }
    }
    store_tile(acc0, y, row, lane); store_tile(acc1, y, row + 4, lane);
}
// Mode 3: 8 waves/CTA sharing bank-conflict-free LDS activations + 4-row SDWA.
template<int N>
__global__ void __launch_bounds__(512) streamed_sdwa_lds(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const Inputs* __restrict__ x, float* __restrict__ y) {
    static_assert((N == 384 || N == 512) && sizeof(float2) == 8 && alignof(float2) == 8);
    constexpr int Stripes = N / 64;
    __shared__ float2 sx[Stripes][4][64];
    const auto* x2 = reinterpret_cast<const float2*>(x);
#pragma unroll
    for (int idx = int(threadIdx.x); idx < 4 * N; idx += 512)
        sx[idx >> 8][idx & 3][((idx >> 2) & 63) ^ ((idx & 3) << 2)] = x2[idx];
    __syncthreads();
    const int lane = int(threadIdx.x & 63), lane4 = lane >> 2;
    const int row = blockIdx.x * 32 + 4 * __builtin_amdgcn_readfirstlane(int(threadIdx.x >> 6));
    q += size_t(row / 2) * N; d += size_t(row / 2) * (N / 4);
    float acc[4] = {};
    QuadWeights cur = fetch_quad<N>(q, d, lane, lane4, 0);
#pragma unroll
    for (int s = 0; s < Stripes; ++s) {
        QuadWeights nxt;
        if (s + 1 < Stripes) nxt = fetch_quad<N>(q, d, lane, lane4, s + 1);
        const float2 a01 = sx[s][0][lane], a23 = sx[s][1][lane ^ 4];
        __builtin_amdgcn_sched_barrier(0);
        float dot[4] = {};
        const uint32_t lo[4] = {cur.p[0][0], cur.p[0][2], cur.p[1][0], cur.p[1][2]};
        fma_quad_byte<0>(lo, a01.x, dot); fma_quad_byte<1>(lo, a01.y, dot);
        const float2 a45 = sx[s][2][lane ^ 8];
        fma_quad_byte<2>(lo, a23.x, dot); fma_quad_byte<3>(lo, a23.y, dot);
        const float2 a67 = sx[s][3][lane ^ 12];
        const uint32_t hi[4] = {cur.p[0][1], cur.p[0][3], cur.p[1][1], cur.p[1][3]};
        fma_quad_byte<0>(hi, a45.x, dot); fma_quad_byte<1>(hi, a45.y, dot);
        fma_quad_byte<2>(hi, a67.x, dot); fma_quad_byte<3>(hi, a67.y, dot);
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] = fmaf(__half2float(cur.scale[r]), dot[r], acc[r]);
        if (s + 1 < Stripes) { __builtin_amdgcn_sched_barrier(0); cur = nxt; }
    }
    store_tile(acc, y, row, lane);
}
struct OctetStats {
    std::atomic<uint64_t> launches{0}, n32k{0}, n64k{0};
    std::atomic<int> configured{0}, last_mode{0};
    std::atomic<bool> reported{false};
    void record(int mode, int out) noexcept {
        launches.fetch_add(1, std::memory_order_relaxed);
        if (out == 32768) n32k.fetch_add(1, std::memory_order_relaxed);
        else if (out == 65536) n64k.fetch_add(1, std::memory_order_relaxed);
        last_mode.store(mode, std::memory_order_relaxed);
    }
    void report() noexcept {
        const uint64_t n = launches.load(std::memory_order_relaxed);
        const int c = configured.load(std::memory_order_relaxed), m = c ? c : last_mode.load(std::memory_order_relaxed);
        if ((!n && !c) || reported.exchange(true, std::memory_order_acq_rel)) return;
        std::fprintf(stderr, "d13 octet launches=%llu mode=%d n32k=%llu n64k=%llu\n", (unsigned long long)n, m,
                     (unsigned long long)n32k.load(std::memory_order_relaxed), (unsigned long long)n64k.load(std::memory_order_relaxed));
        std::fflush(stderr);
    }
    ~OctetStats() { report(); }
};
inline OctetStats octet_stats;
inline int d13_octet_mode() {
    static const int mode = [] {
        const char* p = std::getenv("NEMO_D13_OCTET");
        if (!p || !*p || std::string_view(p) == "0") return 0;
        if (p[1] == '\0' && p[0] >= '1' && p[0] <= '3') { octet_stats.configured.store(p[0] - '0', std::memory_order_relaxed); return p[0] - '0'; }
        throw std::runtime_error("invalid NEMO_D13_OCTET");
    }();
    return mode;
}
template<int N>
inline void launch_streamed(const Pair* q, const uint32_t* d, const Inputs* a, float* y, int out, hipStream_t s, int mode) {
    if (mode < 0 || mode > 3) throw std::runtime_error("invalid D13 octet mode");
    if (mode == 3 && !(out % 32)) { streamed_sdwa_lds<N><<<out / 32, 512, 0, s>>>(q, d, a, y); octet_stats.record(3, out); }
    else if (mode == 2 && !(out % 32)) { streamed_sdwa8<N><<<out / 32, 256, 0, s>>>(q, d, a, y); octet_stats.record(2, out); }
    else if (mode >= 1) { streamed_sdwa<N><<<out / 16, 256, 0, s>>>(q, d, a, y); octet_stats.record(1, out); }
    else streamed<N><<<out / 16, 256, 0, s>>>(q, d, a, y);
}
} // namespace plane_detail

void repack_plane(void* gpu_raw, size_t bytes, size_t in, size_t out) {
    using namespace plane_detail;
    // All device offsets fit signed int, including the unsplit vocabulary.
    const size_t blocks = bytes / sizeof(QBlock);
    if (!in || in%32 || !out || out%2 || bytes%sizeof(QBlock) ||
        blocks > INT_MAX/4 || blocks%out || blocks/out != in/32)
        throw std::runtime_error("invalid paired Q8 extent");
    // Never split a row pair between staging copies.
    const size_t stride = 2*(in/32);
    size_t chunk = std::min(blocks, size_t(65536));
    chunk -= chunk % stride;
    if (!chunk) throw std::runtime_error("Q8 row pair exceeds staging buffer");
    void* tmp = nullptr;
    HIP_OK(hipMalloc(&tmp, chunk*sizeof(QBlock) + blocks*sizeof(__half)));
    std::unique_ptr<void, decltype(&hipFree)> guard(tmp, &hipFree);
    auto* staging = static_cast<QBlock*>(tmp);
    auto* scales = reinterpret_cast<uint32_t*>(staging + chunk);
    auto* q = static_cast<Pair*>(gpu_raw);
    // Forward compaction never touches the next chunk. Delay the scale tail
    // until its source has been consumed (48 MiB + 2.125 MiB peak for LM).
    for (size_t i = 0; i < blocks; i += chunk) {
        int count = int(std::min(chunk, blocks-i));
        HIP_OK(hipMemcpy(staging, static_cast<QBlock*>(gpu_raw)+i,
                         count*sizeof(QBlock), hipMemcpyDeviceToDevice));
        split_pairs<<<(count/2+255)/256,256>>>(staging, q+2*i, scales+i/2, int(in/32), count/2);
        HIP_OK(hipGetLastError());
    }
    HIP_OK(hipMemcpy(q+2*blocks, scales, blocks*sizeof(__half), hipMemcpyDeviceToDevice));
}

void q8_plane_mode(const void* w, const float* x, float* y, int in, int out, hipStream_t s, int mode) {
    using namespace plane_detail;
    auto* q = static_cast<const Pair*>(w);
    auto* d = scale_tail(q, out, in/8);
    auto* a = reinterpret_cast<const Inputs*>(x);
    if (out >= 128 && !(out%8) && !(in%1024)) {
        if (out >= 3072 && !(out%16)) {
            if (in == 3072)
                launch_streamed<3072/8>(q, d, a, y, out, s, mode);
            else if (in == 4096)
                launch_streamed<4096/8>(q, d, a, y, out, s, mode);
            else
                tiled<4,1><<<out/16,256,0,s>>>(q,d,a,y,in/8);
        } else {
            tiled<2,2><<<out/8,256,0,s>>>(q,d,a,y,in/8);
        }
        return;
    }
    rows<<<(out+7)/8,256,0,s>>>(q,d,a,y,in/8,out);
}

void q8_plane(const void* w, const float* x, float* y, int in, int out, hipStream_t s) {
    q8_plane_mode(w, x, y, in, out, s, plane_detail::d13_octet_mode());
}
