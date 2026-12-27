#pragma once
// Included inside nemo. Native integer dense Q8 (W8A8 G32).
//
// Arithmetic (identical for every n, prefill, decode, MTP and replay):
// - Activations per 32 consecutive inputs: m = max|x|, q = rne(x * (127/m))
//   (0 when m == 0), activation scale m/127.
// - Weights: GGUF Q8_0 int8 codes and fp16 scales, unchanged values.
// - Per output row: 32 lanes; lane L sums blocks L, L+32, ... in ascending
//   order: acc = fmaf(float(int32 dot of the 32 codes), w_scale*a_scale, acc).
//   Then an xor butterfly over the 32 lanes with partners 16, 8, 4, 2, 1.
// Weight layout (K = in/32, S = out*K, j = row*K + block): 16 bytes of codes
// 0..15 at int4 j, codes 16..31 at int4 S+j, fp16 scale at byte 32*S + 2*j.
namespace q8i {
using I = int __attribute__((ext_vector_type(4)));
using F = float __attribute__((ext_vector_type(4)));

// Host conversion from GGUF Q8_0 rows (34-byte blocks, row-major).
inline std::vector<unsigned char> convert(const void* raw, size_t bytes, size_t in, size_t out) {
    if (!in || in % 32 || bytes != out * (in / 32) * 34) throw std::runtime_error("invalid Q8 extent for q8i");
    const size_t S = out * (in / 32);
    std::vector<unsigned char> v(34 * S);
    auto* src = static_cast<const unsigned char*>(raw);
    for (size_t j = 0; j < S; ++j) {
        const unsigned char* b = src + 34 * j;
        std::memcpy(&v[16 * j], b + 2, 16);
        std::memcpy(&v[16 * (S + j)], b + 18, 16);
        std::memcpy(&v[32 * S + 2 * j], b, 2);
    }
    return v;
}

__device__ __forceinline__ unsigned rne_bytes(F a, float inv) {
    unsigned h = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) h |= (unsigned(int(nearbyintf(a[j] * inv))) & 255u) << (8 * j);
    return h;
}

// One float4 per thread; eight threads per 32-block.
__device__ __forceinline__ void digits(F a, unsigned& h, float& scale) {
    float m = fmaxf(fmaxf(fabsf(a[0]), fabsf(a[1])), fmaxf(fabsf(a[2]), fabsf(a[3])));
#pragma unroll
    for (int d = 4; d; d >>= 1) m = fmaxf(m, __shfl_xor(m, d, 64));
    const float inv = m > 0.f ? 127.f / m : 0.f;
    h = rne_bytes(a, inv);
    scale = m / 127.f;
}

template<int Move>
__device__ __forceinline__ float dpp(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),Move,15,15,false));
}

// Four float inputs per lane, eight lanes per group. Mirror the two
// already reduced quads to broadcast max to all lanes without LDS traffic.
__device__ __forceinline__ void byte_digits(F a,unsigned& h,float& scale) {
    float m=fmaxf(fmaxf(fabsf(a[0]),fabsf(a[1])),fmaxf(fabsf(a[2]),fabsf(a[3])));
    m=fmaxf(m,dpp<0xb1>(m));
    m=fmaxf(m,dpp<0x4e>(m));
    m=fmaxf(m,dpp<0x141>(m));
    const float inv=m>0.f ? 127.f/m : 0.f;
    scale=m/127.f;
    // 127/m may overflow for a finite nonzero group. Match the gfx906
    // legacy RNE + V_CVT_I32_F32 (saturate infinities, zero for NaN).
    // A C++ cast of a *known* non-finite value is undefined: clang folds
    // the whole fallback to zero on the guarded path.
    if (!isfinite(inv)) {
        h=0;
#pragma unroll
        for(int j=0;j<4;++j) {
            unsigned digit;
            const float rounded=nearbyintf(a[j]*inv);
            asm("v_cvt_i32_f32 %0, %1" : "=v"(digit) : "v"(rounded));
            h|=(digit&255u)<<(8*j);
        }
        return;
    }
    unsigned q[4];
#pragma unroll
    for (int j=0;j<4;++j) {
        // FP32 has unit spacing about 1.5*2^23. The low byte of the sum
        // is the signed RNE digit modulo 256. Do NOT fuse the multiply:
        // a product rounded onto a half-integer must still tie to even.
        float scaled=a[j]*inv;
        asm("" : "+v"(scaled));
        q[j]=__float_as_int(scaled+12582912.f);
    }
    const unsigned lo=__builtin_amdgcn_perm(q[1],q[0],0x0400u);
    const unsigned hi=__builtin_amdgcn_perm(q[3],q[2],0x0400u);
    h=__builtin_amdgcn_perm(hi,lo,0x05040100u);
}

// Only the two half-wave leaders publish. At the two middle stages only
// lanes 0..7 then 0..3 still contribute, so rotate/shift match XOR there.
template<bool Packed>
__device__ __forceinline__ float leader_sum(float z) {
    if constexpr (Packed) {
        z+=__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(z),(16<<10)|31));
        z+=dpp<0x128>(z);
        z+=dpp<0x104>(z);
        z+=dpp<0x4e>(z);
        z+=dpp<0xb1>(z);
    } else {
#pragma unroll
        for (int d=16;d;d>>=1) z+=__shfl_xor(z,d,64);
    }
    return z;
}

__device__ __forceinline__ int dot(I w, I a, int s) {
#pragma unroll
    for (int j = 0; j < 4; ++j) s = __builtin_amdgcn_sdot4(w[j], a[j], s, false);
    return s;
}
__device__ __forceinline__ float update(I lo, I hi, float dw, I a0, I a1, float da, float acc) {
    return fmaf(float(dot(hi, a1, dot(lo, a0, 0))), dw * da, acc);
}

// G32 projection with in-kernel activation encoding into LDS. T tokens per
// CTA, 2*W rows per CTA (W waves, two 32-lane row groups per wave).
template<int T, int K, int W, bool Packed=false>
__device__ __forceinline__ void panel_rows(const I* __restrict__ w, const F* __restrict__ x, float* __restrict__ y, int M, int n, int base) {
    static_assert(!Packed || T == 1);
    constexpr int P = 32, B = K * T;
    __shared__ I a[2 * B];
    __shared__ float sc[B];
    const int tid = threadIdx.x, L = tid % P, r = base + tid / P, S = M * K, token = blockIdx.y * T;
    for (int i = tid; i < 8 * B; i += 64 * W) {
        unsigned h; float s; F v = {};
        if (token + i / (8 * K) < n) v = x[token * 8 * K + i];
        if constexpr (Packed) byte_digits(v,h,s);
        else digits(v, h, s);
        reinterpret_cast<unsigned*>(a)[i] = h;
        if (!(i % 8)) sc[i / 8] = s;
    }
    __syncthreads();
    if (r >= M) return;
    float z[T] = {};
#pragma unroll 4
    for (int k = L; k < K; k += P) {
        const int j = r * K + k;
        const I lo = w[j], hi = w[j + S];
        const float dw = __half2float(reinterpret_cast<const __half*>(w + 2 * S)[j]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int i = k + t * K;
            z[t] = update(lo, hi, dw, a[2 * i], a[2 * i + 1], sc[i], z[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        z[t] = leader_sum<Packed>(z[t]);
        if (!L && token + t < n) y[(token + t) * M + r] = z[t];
    }
}


template<int T, int K, int W>
__global__ void __launch_bounds__(64 * W)
panel(const I* w, const F* x, float* y, int M, int n) {
    panel_rows<T, K, W>(w, x, y, M, n, blockIdx.x * (2 * W));
}

// Single token, prefetching variant: each lane loads its first P weight blocks
// (and the input) before encoding the activation into LDS, so HBM latency
// overlaps the encode and barrier. Same per-row arithmetic as panel.
// Optional elementwise transform of each finished output row (decode only).
struct Plain {
    __device__ static float out(float v) { return v; }
};
template<int K, int W, int P, class Op = Plain>
__global__ void __launch_bounds__(64 * W)
prefetch(const I* __restrict__ w, const F* __restrict__ x, float* __restrict__ y, int M) {
    constexpr int N = 64 * W, H = (8 * K + N - 1) / N;
    __shared__ I a[2 * K];
    __shared__ float sc[K];
    const int id = threadIdx.x, l = id % 32, row = blockIdx.x * 2 * W + id / 32, S = M * K;
    F v[H];
    I lo[P + 1], hi[P + 1];
    __half ds[P + 1];
#pragma unroll
    for (int h = 0; h < H; ++h) { const int i = id + h * N; if (i < 8 * K) v[h] = x[i]; }
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int j = row * K + l + p * 32;
        if (l + p * 32 < K) { lo[p] = w[j]; hi[p] = w[S + j]; ds[p] = reinterpret_cast<const __half*>(w + 2 * S)[j]; }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int i = id + h * N;
        if (i < 8 * K) {
            unsigned q; float sv;
            byte_digits(v[h], q, sv);
            reinterpret_cast<unsigned*>(a)[i] = q;
            if (!(i % 8)) sc[i / 8] = sv;
        }
    }
    __syncthreads();
    float z = 0;
#pragma unroll
    for (int p = 0; p < (K + 31) / 32; ++p) {
        const int k = l + 32 * p;
        if (k < K) {
            const int j = row * K + k;
            const I u = p < P ? lo[p] : w[j], b = p < P ? hi[p] : w[S + j];
            const float dw = __half2float(p < P ? ds[p] : reinterpret_cast<const __half*>(w + 2 * S)[j]);
            z = update(u, b, dw, a[2 * k], a[2 * k + 1], sc[k], z);
        }
    }
    z = leader_sum<true>(z);
    if (!l) y[row] = Op::out(z);
}
template<int K, int W, int P, class Op = Plain>
void launch_prefetch(const void* w, const float* x, float* y, int out, hipStream_t s) {
    prefetch<K, W, P, Op><<<out / (2 * W), 64 * W, 0, s>>>(static_cast<const I*>(w), reinterpret_cast<const F*>(x), y, out);
}

// Matrix selection is CTA-uniform. All lanes must participate in LDS packing,
// including those in the last CTA that will not write a row.
constexpr int fused_rows = 16;
template<bool Packed=false>
__device__ __forceinline__ void fused(const void* w, const void* x, float* y, int M, int base) {
    panel_rows<1, 96, fused_rows / 2, Packed>(static_cast<const I*>(w), static_cast<const F*>(x), y, M, 1, base);
}

// Batch path: encode once into a per-stream workspace, then 32 lanes x
// (2 rows x 16 tokens) per row group. Same canonical arithmetic as panel.
__global__ void encode(const F* __restrict__ x, unsigned* __restrict__ a, int blocks) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= blocks * 8) return;
    unsigned h; float s;
    digits(x[i], h, s);
    a[i] = h;
    if (!(i % 8)) reinterpret_cast<float*>(a + 8 * blocks)[i / 8] = s;
}

// Reduce-scatter through the same xor butterfly (16, 8, 4, 2, 1).
template<int G, int H>
__device__ __forceinline__ float scatter(float* v, int l) {
    if constexpr (H > 1) {
#pragma unroll
        for (int i = 0; i < H / 2; ++i) {
            const bool b = l & (G / 2);
            const float send = b ? v[i] : v[i + H / 2];
            v[i] = (b ? v[i + H / 2] : v[i]) + __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(send), ((G / 2) << 10) | 31));
        }
        return scatter<G / 2, H / 2>(v, l);
    } else {
        float z = v[0];
#pragma unroll
        for (int i = G / 2; i; i /= 2) z += __shfl_xor(z, i, 64);
        return z;
    }
}

constexpr int batch_rows = 2, batch_tokens = 16, batch_threads = 256;
template<bool Full>
__global__ void __launch_bounds__(batch_threads)
batch(const I* __restrict__ w, const I* __restrict__ a, float* __restrict__ y, int B, int M, int n) {
    constexpr int G = 32, R = batch_rows, T = batch_tokens, N = batch_threads, H = T * G, U = R * T;
    static_assert(U == G);
    __shared__ I xx[2][H];
    __shared__ float sc[H];
    const int id = threadIdx.x, l = id % G, row = (blockIdx.x * (N / G) + id / G) * R, ft = blockIdx.y * T;
    const int S = M * B, Z = n * B;
    float sum[U] = {};
    for (int b = 0; b < B; b += G) {
        I u[R], v[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int j = (row + r) * B + b + l;
            const bool valid = Full || b + l < B;
            if (!valid) j = 0;
            u[r] = w[j];
            v[r] = w[j + S];
            dw[r] = valid ? __half2float(reinterpret_cast<const __half*>(w + 2 * S)[j]) : 0.f;
        }
#pragma unroll
        for (int j = 0; j < (H + N - 1) / N; ++j) {
            const int i = id + j * N;
            if (i < H) {
                const int t = ft + i / G;
                int k = (Full || t < n ? t : ft) * B + b + l;
                if (!Full && b + l >= B) k = 0;
                xx[0][i] = a[2 * k];
                xx[1][i] = a[2 * k + 1];
                sc[i] = reinterpret_cast<const float*>(a + 2 * Z)[k];
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int i = t * G + l;
#pragma unroll
            for (int r = 0; r < R; ++r) sum[t * R + r] = update(u[r], v[r], dw[r], xx[0][i], xx[1][i], sc[i], sum[t * R + r]);
        }
        __syncthreads();
    }
    const float z = scatter<G, U>(sum, l);
    const int t = ft + l / R;
    if (Full || t < n) y[t * M + row + l % R] = z;
}

// A full 16-token x 32-block strip, in the existing 36 bytes/block.
// Split the two int4 planes so each wave copies consecutive 16-byte words,
// not alternate words of the interleaved activation format. Permute tokens
// once here, not once per output tile: slot t in lane l holds t XOR (l/2).
struct TileStrip {
    static constexpr int count = batch_tokens * 32;
    I lo[count], hi[count];
    float scale[count];
};
static_assert(sizeof(TileStrip) == 36 * TileStrip::count);

__global__ void __launch_bounds__(batch_threads)
encode_tile(const F* __restrict__ x, TileStrip* __restrict__ a, int strips) {
    const int id = threadIdx.x, l = id / 8, token = blockIdx.y;
    const int strip = blockIdx.x;
    unsigned h; float s;
    digits(x[(token * strips + strip) * batch_threads + id], h, s);
    TileStrip& dst = a[(token / batch_tokens) * strips + strip];
    const int i = ((token % batch_tokens) ^ (l / 2)) * 32 + l;
    I* plane = id & 4 ? dst.hi : dst.lo;
    reinterpret_cast<unsigned*>(plane)[4 * i + id % 4] = h;
    if (!(id % 8)) dst.scale[i] = s;
}

// Register i represents output i XOR (l & ~1). At distance D>=2,
// register i+D in lane l XOR D therefore represents exactly our output i.
// The two rows stay in normal order until the final adjacent-lane exchange.
template<int D>
__device__ __forceinline__ float tile_reduce(float* v, int l) {
    if constexpr (D == 1) {
        const float even = v[0], odd = v[1];
        return (l & 1 ? odd : even) + dpp<0xb1>(l & 1 ? even : odd);
    } else {
#pragma unroll
        for (int i = 0; i < D; ++i) {
            const float send = v[i + D];
            if constexpr (D == 8) v[i] += dpp<0x128>(send);
            else if constexpr (D == 2) v[i] += dpp<0x4e>(send);
            else v[i] += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(send), (D << 10) | 31));
        }
        return tile_reduce<D / 2>(v, l);
    }
}

// Two G32 weights plus one thread's share of the activation strip. Issue
// the next strip after the publish barrier: clang emits a VMEM wait
// before s_barrier here. The unrolled dots then cover the reads.
struct TileLoad {
    I u0, v0, u1, v1, lo0, hi0, lo1, hi1;
    float sc0, sc1;
    __half d0, d1;
};

__device__ __forceinline__ TileLoad tile_load(const I* w, const TileStrip& src, int base, unsigned off, int B, int S) {
    const auto* scales = reinterpret_cast<const __half*>(w + 2 * S);
    const unsigned i = threadIdx.x, k = i + batch_threads;
    // Two row pairs per wave. Keep the four 64-bit bases uniform and use
    // one small vector offset (at most 2*384 + 31) across both planes.
    off &= 1023;
    w += base;
    scales += base;
    return {w[off], (w + S)[off], (w + B)[off], (w + B + S)[off], src.lo[i], src.hi[i], src.lo[k], src.hi[k],
            src.scale[i], src.scale[k], scales[off], (scales + B)[off]};
}

__global__ void __launch_bounds__(batch_threads)
batch_tile(const I* __restrict__ w, const TileStrip* __restrict__ a, float* __restrict__ y, int B, int M) {
    static_assert(batch_rows == 2 && batch_tokens == 16 && batch_threads == 256);
    __shared__ TileStrip panel;
    const unsigned id = threadIdx.x, l = id % 32, k = id + batch_threads;
    const int row = blockIdx.x * 16 + (id / 32) * 2;
    const int S = M * B, strips = B / 32;
    const int base = __builtin_amdgcn_readfirstlane(row) * B;
    const unsigned off = (id / 32 % 2) * 2 * B + l;
    a += blockIdx.y * strips;
    float sum[32] = {};
    TileLoad next = tile_load(w, a[0], base, off, B, S);
    for (int b = 0; b < strips; ++b) {
        const I u0 = next.u0, v0 = next.v0, u1 = next.u1, v1 = next.v1;
        const float d0 = __half2float(next.d0), d1 = __half2float(next.d1);
        panel.lo[id] = next.lo0;
        panel.hi[id] = next.hi0;
        panel.scale[id] = next.sc0;
        panel.lo[k] = next.lo1;
        panel.hi[k] = next.hi1;
        panel.scale[k] = next.sc1;
        __syncthreads();
        if (b + 1 < strips) next = tile_load(w, a[b + 1], base + (b + 1) * 32, off, B, S);
#pragma unroll
        for (int t = 0; t < batch_tokens; ++t) {
            // Bound LDS read-ahead while the entire next strip is live.
            if (!(t % 2)) __builtin_amdgcn_sched_barrier(0);
            const int i = t * 32 + l;
            const I lo = panel.lo[i], hi = panel.hi[i];
            const float da = panel.scale[i];
            sum[2 * t] = update(u0, v0, d0, lo, hi, da, sum[2 * t]);
            sum[2 * t + 1] = update(u1, v1, d1, lo, hi, da, sum[2 * t + 1]);
        }
        __syncthreads();
    }
    const float z = tile_reduce<16>(sum, l);
    y[(blockIdx.y * batch_tokens + l / 2) * M + row + l % 2] = z;
}

struct Workspace { hipStream_t stream; unsigned* ptr; };
inline std::mutex workspace_lock;
inline std::vector<Workspace> workspaces;
inline unsigned* workspace(hipStream_t s) {
    std::lock_guard<std::mutex> g(workspace_lock);
    for (auto& w : workspaces) if (w.stream == s) return w.ptr;
    unsigned* p = nullptr;
    // tile_rows tokens x 12288 inputs: 32 code bytes + one scale per block.
    HIP_OK(hipMalloc(&p, size_t(tile_rows) * (12288 / 32) * 36));
    try { workspaces.push_back({s, p}); }
    catch (...) { (void)hipFree(p); throw; }
    return p;
}

// Own the registration even on partial Stage/Lookahead construction.
// A recycled stream handle must never inherit an allocation on another GPU.
struct BatchStream {
    BatchStream() = default;
    BatchStream(const BatchStream&) = delete;
    BatchStream& operator=(const BatchStream&) = delete;
    hipStream_t open() {
        HIP_OK(hipGetDevice(&device));
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        workspace(stream);
        return stream;
    }
    ~BatchStream() {
        if (!stream) return;
        (void)hipSetDevice(device);
        std::lock_guard<std::mutex> g(workspace_lock);
        for (auto it=workspaces.begin(); it!=workspaces.end(); ++it) {
            if (it->stream != stream) continue;
            (void)hipFree(it->ptr);
            workspaces.erase(it);
            break;
        }
        (void)hipStreamDestroy(stream);
    }
private:
    int device=0;
    hipStream_t stream{};
};

template<int T, int K, int W>
void launch_panel(const void* w, const float* x, float* y, int out, int n, hipStream_t s) {
    constexpr int R = W * 2;
    panel<T, K, W><<<dim3((out + R - 1) / R, (n + T - 1) / T), 64 * W, 0, s>>>(
        static_cast<const I*>(w), reinterpret_cast<const F*>(x), y, out, n);
}

template<int K, int W>
void dispatch_tokens(const void* w, const float* x, float* y, int out, int n, hipStream_t s) {
    // A wide CTA on short suffixes spills up to 412 bytes/lane on gfx906,
    // retaining ~49 MiB per queue. Same K loop and XOR tree, fewer rows/CTA.
    if constexpr ((K == 96 || K == 128) && W == 8) {
        if (n == 3) return launch_panel<3, K, 8>(w, x, y, out, n, s);
        if (n > 3) return launch_panel<4, K, K == 96 ? 8 : 4>(w, x, y, out, n, s);
    }
    constexpr int cap = 768 / K;
    if constexpr (cap >= 8) { if (n > 4) return launch_panel<8, K, W>(w, x, y, out, n, s); }
    if constexpr (cap >= 4) { if (n > 2) return launch_panel<4, K, W>(w, x, y, out, n, s); }
    if constexpr (cap >= 2) { if (n > 1) return launch_panel<2, K, W>(w, x, y, out, n, s); }
    return launch_panel<1, K, W>(w, x, y, out, n, s);
}

// Single-token projection with Op applied to each output. False: the caller
// runs the plain projection and its own elementwise pass.
template<class Op>
bool project_out(const void* w, const float* x, float* y, int in, int out, hipStream_t s) {
    if (in != 3072) return false;
    if (out == 4096) { launch_prefetch<96, 4, 3, Op>(w, x, y, out, s); return true; }
    if (out == 12288) { launch_prefetch<96, 8, 3, Op>(w, x, y, out, s); return true; }
    return false;
}

void project(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    const int B = in / 32;
    if (n == 1) {
        if (B == 96 && out == 4096) return launch_prefetch<96, 4, 3>(w, x, y, out, s);
        if (B == 96 && out == 12288) return launch_prefetch<96, 8, 3>(w, x, y, out, s);
        if (B == 96 && out == 768) return launch_prefetch<96, 8, 1>(w, x, y, out, s);
        if (B == 128 && out % 8 == 0) return launch_prefetch<128, 4, 4>(w, x, y, out, s);
        if (B == 48 && out % 8 == 0) return launch_prefetch<48, 4, 0>(w, x, y, out, s);
        if (B == 24 && out % 32 == 0) return launch_prefetch<24, 16, 0>(w, x, y, out, s);
    }
    if (n == 1 || n == 2) {
        // t=1 at n=2 means two CTAs along y, still one kernel launch.
        switch (B) {
        case 24:
            if (n == 1) return launch_panel<1, 24, 4>(w, x, y, out, n, s);
            return launch_panel<2, 24, 16>(w, x, y, out, n, s);
        case 48:
            if (n == 1) return launch_panel<1, 48, 8>(w, x, y, out, n, s);
            return launch_panel<2, 48, 16>(w, x, y, out, n, s);
        case 96:
            if (out <= 512) {
                if (out == 24 || out == 512) return launch_panel<1, 96, 16>(w, x, y, out, n, s);
                return launch_panel<1, 96, 8>(w, x, y, out, n, s);
            }
            if (out <= 3072) return dispatch_tokens<96, 16>(w, x, y, out, n, s);
            return dispatch_tokens<96, 8>(w, x, y, out, n, s);
        case 128: return launch_panel<1, 128, 8>(w, x, y, out, n, s);
        case 384: return dispatch_tokens<384, 16>(w, x, y, out, n, s);
        }
    }
    if (n >= 16 && out % (batch_rows * batch_threads / 32) == 0 && n <= tile_rows && in <= 12288) {
        unsigned* a = workspace(s);
        if (n >= 64 && n % batch_tokens == 0 && B >= 32 && B % 32 == 0) {
            static const bool tile = [] {
                const char* p = std::getenv("NEMO_D19_TILE");
                return p && p[0] == '1' && !p[1];
            }();
            if (tile) {
                auto* strips = reinterpret_cast<TileStrip*>(a);
                encode_tile<<<dim3(B / 32, n), batch_threads, 0, s>>>(reinterpret_cast<const F*>(x), strips, B / 32);
                batch_tile<<<dim3(out / 16, n / batch_tokens), batch_threads, 0, s>>>(
                    static_cast<const I*>(w), strips, y, B, out);
                return;
            }
        }
        encode<<<(n * B + 15) / 16, 128, 0, s>>>(reinterpret_cast<const F*>(x), a, n * B);
        (B % 32 == 0 && n % batch_tokens == 0 ? batch<true> : batch<false>)<<<dim3(out / (batch_rows * batch_threads / 32), (n + batch_tokens - 1) / batch_tokens), batch_threads, 0, s>>>(
            static_cast<const I*>(w), reinterpret_cast<const I*>(a), y, B, out, n);
        return;
    }
    switch (in / 32) {
        case 24: return dispatch_tokens<24, 4>(w, x, y, out, n, s);
        case 48: return dispatch_tokens<48, 8>(w, x, y, out, n, s);
        case 96: return dispatch_tokens<96, 8>(w, x, y, out, n, s);
        case 128: return dispatch_tokens<128, 8>(w, x, y, out, n, s);
        case 192: return dispatch_tokens<192, 8>(w, x, y, out, n, s);
        case 384: return dispatch_tokens<384, 8>(w, x, y, out, n, s);
    }
    throw std::runtime_error("unsupported q8i input width " + std::to_string(in));
}
} // namespace q8i
