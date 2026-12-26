#pragma once
// Included inside namespace nemo after Layer and q8i.
// Native per-output-row scaled FP16 projections for upgraded target BF16 matrices
// on gfx906 using V_DOT2_F32_F16 with FP32 accumulation.
//
// Weight conversion (host, at load):
// - Input: raw uint16_t BF16 [out, in] row-major (GGUF shape {in, out}).
// - Per output row r: m = max_c |w[r,c]|.
//   If m == 0: s = 0; else s = clamp(16 - frexp(m).exponent, -126, 126).
//   inv_w[r] = ldexp(1.f, -s) (exact power of 2 in FP32).
//   w_fp16[r,c] = f32_to_fp16_rn(ldexp(w[r,c], s)).
//   Exact roundtrip for all BF16 normals in the top 30 normal octaves plus
//   all 3 FP16 subnormal octaves (e' in [-17, -15]).
//
// Canonical arithmetic (bitwise identical for decode, fused, and batched prefill):
// - Per token: mx = max_i |x[i]| (associative finite fmaxf).
//   s_x = clamp(141 - exp_bits(mx), -126, 126) -> scale_x = 2^s_x, inv_x = 2^-s_x
//   (or 0/0 when mx == 0, 1/1 when nonfinite).
//   Every 8 inputs pack into 4 __half2s via __floats2half2_rn(x*scale_x).
// - 32 lanes per output row; cells = in/8, steps = cells/32.
//   Lane L accumulates cells j*32 + L for j = 0..steps-1 in ascending order,
//   4 v_dot2_f32_f16 per cell (k = 0..3 ascending) into one FP32 accumulator.
// - XOR butterfly over the 32 lanes with partners 16, 8, 4, 2, 1.
// - Output: y = (z * inv_w[row]) * inv_x.
namespace precision {
using Words = unsigned __attribute__((ext_vector_type(4)));
using F = q8i::F;

struct Matrix {
    const Words* weights = nullptr; // [out, in/8] row-major FP16
    const float* scales = nullptr;  // [out] exact power-of-2 inverse row scales
    __host__ __device__ explicit operator bool() const { return weights != nullptr; }
};

inline bool is_mtp(const Layer& l) {
    return l.prefix.compare(0, 4, "mtp.") == 0;
}

inline bool is_upgraded(const Layer& l, const char* suffix) {
    const auto key = l.prefix + suffix;
    if (!l.model.is_bf16(key)) return false;
    if (is_mtp(l)) throw std::runtime_error("BF16 upgrade forbidden on MTP: " + key);
    return true;
}

inline float bf16_to_f32(uint16_t u) {
    const uint32_t bits = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// IEEE 754 binary32 -> binary16 round-to-nearest-even preserving subnormals.
// Exact for all scaled BF16 values with unbiased exponent in [-17, +15].
inline uint16_t f32_to_fp16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint16_t sign = uint16_t((bits >> 16) & 0x8000u);
    const uint32_t mag = bits & 0x7fffffffu;
    if (mag == 0u) return sign;
    const int exp = int(mag >> 23) - 127;
    const uint32_t mant = mag & 0x7fffffu;
    if (exp >= -14) {
        int e = exp;
        uint32_t hm = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
            if (++hm == 0x400u) { hm = 0; ++e; }
        }
        if (e > 15) return uint16_t(sign | 0x7bffu);
        return uint16_t(sign | (uint32_t(e + 15) << 10) | hm);
    }
    if (exp < -25) return sign;
    const uint32_t sig = 0x800000u | mant;
    const int shift = -1 - exp;
    uint32_t q = sig >> shift;
    const uint32_t half = 1u << (shift - 1);
    const uint32_t rem = sig & ((1u << shift) - 1u);
    if (rem > half || (rem == half && (q & 1u))) ++q;
    return uint16_t(sign | q);
}

struct Converted {
    std::vector<uint16_t> fp16;
    std::vector<float> inv_scales;
};

inline Converted convert_bf16(const void* raw, size_t bytes, int in, int out, const std::string& key) {
    if (in <= 0 || out <= 0 || (in % 256) != 0 || bytes != size_t(in) * size_t(out) * sizeof(uint16_t))
        throw std::runtime_error("invalid BF16 matrix extent: " + key);
    Converted c;
    c.fp16.resize(size_t(out) * size_t(in));
    c.inv_scales.resize(size_t(out));
    const auto* src = static_cast<const uint16_t*>(raw);
    for (int r = 0; r < out; ++r) {
        const uint16_t* row = src + size_t(r) * size_t(in);
        float maxabs = 0.f;
        for (int col = 0; col < in; ++col) {
            const uint16_t u = row[col];
            if (((u >> 7) & 0xffu) == 0xffu)
                throw std::runtime_error("nonfinite BF16 weight: " + key);
            const float a = std::fabs(bf16_to_f32(u));
            if (a > maxabs) maxabs = a;
        }
        int s = 0;
        if (maxabs > 0.f) {
            int e = 0;
            (void)std::frexp(maxabs, &e);
            s = std::max(-126, std::min(126, 16 - e));
        }
        c.inv_scales[size_t(r)] = std::ldexp(1.f, -s);
        uint16_t* dst = c.fp16.data() + size_t(r) * size_t(in);
        for (int col = 0; col < in; ++col) {
            const float v = std::ldexp(bf16_to_f32(row[col]), s);
            dst[col] = f32_to_fp16(v);
        }
    }
    return c;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

struct Spec {
    const char* suffix;
    int in;
    int out;
    Matrix* dst;
};

// Pack all upgraded BF16 matrices of a block component (weights + FP32 inverse
// scales) into one contiguous HBM slab so ROCr rounds up once per component.
inline void load_group(Layer& l, std::initializer_list<Spec> specs) {
    size_t total = 0;
    for (const auto& sp : specs) {
        *sp.dst = {};
        if (!is_upgraded(l, sp.suffix)) continue;
        const auto key = l.prefix + sp.suffix;
        const auto& sh = l.model.shape(key);
        if (sh.size() != 2 || sh[0] != uint64_t(sp.in) || sh[1] != uint64_t(sp.out))
            throw std::runtime_error("unexpected BF16 matrix shape: " + key);
        const size_t wbytes = size_t(sp.out) * size_t(sp.in) * sizeof(uint16_t);
        if (l.model.bytes(key) != wbytes)
            throw std::runtime_error("unexpected BF16 matrix size: " + key);
        total += align256(wbytes) + align256(size_t(sp.out) * sizeof(float));
    }
    if (!total) return;
    auto* base = static_cast<unsigned char*>(l.reserve(total));
    size_t off = 0;
    for (const auto& sp : specs) {
        if (!is_upgraded(l, sp.suffix)) continue;
        const auto key = l.prefix + sp.suffix;
        const size_t wbytes = size_t(sp.out) * size_t(sp.in) * sizeof(uint16_t);
        const size_t sbytes = size_t(sp.out) * sizeof(float);
        const auto conv = convert_bf16(l.model.data(key), wbytes, sp.in, sp.out, key);
        auto* wp = base + off;
        off += align256(wbytes);
        auto* sp_ptr = base + off;
        off += align256(sbytes);
        HIP_OK(hipMemcpy(wp, conv.fp16.data(), wbytes, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(sp_ptr, conv.inv_scales.data(), sbytes, hipMemcpyHostToDevice));
        *sp.dst = {reinterpret_cast<const Words*>(wp), reinterpret_cast<const float*>(sp_ptr)};
    }
}

__device__ __forceinline__ __half2 halves(unsigned v) {
    __half2 h;
    __builtin_memcpy(&h, &v, sizeof(h));
    return h;
}

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    unsigned v;
    __builtin_memcpy(&v, &h, sizeof(v));
    return v;
}

__device__ __forceinline__ Words pack_cell(F a, F b, float scale) {
    return Words{
        pack_half2(a[0] * scale, a[1] * scale),
        pack_half2(a[2] * scale, a[3] * scale),
        pack_half2(b[0] * scale, b[1] * scale),
        pack_half2(b[2] * scale, b[3] * scale)
    };
}

__device__ __forceinline__ float dot_cell(Words w, Words x, float acc) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
        acc = __builtin_amdgcn_fdot2(halves(w[k]), halves(x[k]), acc, false);
    return acc;
}

__device__ __forceinline__ float maxabs4(F v) {
    return fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
}

__device__ __forceinline__ float wave_max(float m) {
#pragma unroll
    for (int d = 32; d; d >>= 1) m = fmaxf(m, __shfl_xor(m, d, 64));
    return m;
}

// Per-token power-of-two activation scaling into [2^14, 2^15), avoiding FP16
// overflow and subnormal precision loss with exact exponent-only scaling.
__device__ __forceinline__ void activation_scale(float m, float& scale_x, float& inv_x) {
    const unsigned u = __float_as_uint(m);
    const unsigned e = u >> 23;
    if (m == 0.f) {
        scale_x = 0.f;
        inv_x = 0.f;
    } else if (e >= 255u) {
        scale_x = 1.f;
        inv_x = 1.f;
    } else {
        const int s = max(-126, min(126, 141 - int(e)));
        scale_x = __uint_as_float(unsigned(s + 127) << 23);
        inv_x = __uint_as_float(unsigned(127 - s) << 23);
    }
}

// DSA decode only. One complete 16-row tile per CTA, one independent row
// per half-wave. Keep two four-cell stripes in flight rather than assigning
// multiple long row chains to each lane. No stream workspace: early Q runs
// concurrently with the index front. The caller supplies the CTA's LDS.
template<int In>
__device__ __forceinline__ void vector_tile(Matrix m, const float* __restrict__ x,
        float* __restrict__ y, int base, Words* act, float* wmax) {
    static_assert(In == 3072 || In == 4096);
    constexpr int cells = In / 8, steps = cells / 32, stripe = 4;
    const int t = threadIdx.x, lane = t % 32, row = base + t / 32;
    const Words* w = m.weights + row * cells + lane;
    const auto* xf = reinterpret_cast<const F*>(x);
    F lo = {}, hi = {};
    if (t < cells) {
        lo = xf[2 * t];
        hi = xf[2 * t + 1];
    }
    const float inv_w = m.scales[row];
    Words current[stripe];
#pragma unroll
    for (int i = 0; i < stripe; ++i) current[i] = w[i * 32];
    __builtin_amdgcn_sched_barrier(0);
    float mx = wave_max(fmaxf(maxabs4(lo), maxabs4(hi)));
    if (!(t & 63)) wmax[t >> 6] = mx;
    __syncthreads();
    mx = wmax[t & 7];
#pragma unroll
    for (int d = 4; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 64));
    float scale_x, inv_x;
    activation_scale(mx, scale_x, inv_x);
    if (t < cells) act[t] = pack_cell(lo, hi, scale_x);
    __syncthreads();

    float z = 0.f;
#pragma unroll
    for (int j = 0; j < steps; j += stripe) {
        Words next[stripe];
        if (j + stripe < steps) {
#pragma unroll
            for (int i = 0; i < stripe; ++i) next[i] = w[(j + stripe + i) * 32];
        }
        // Scheduler fences only: no VMEM drain between prefetch and DOT2.
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < stripe; ++i)
            z = dot_cell(current[i], act[(j + i) * 32 + lane], z);
        if (j + stripe < steps) {
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < stripe; ++i) current[i] = next[i];
        }
    }
    // Same XOR butterfly. Only the low half of each group feeds lane 0.
    z += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(z), (16 << 10) | 31));
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x128, 15, 15, false));
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x104, 15, 15, false));
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x4e, 15, 15, false));
    z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0xb1, 15, 15, false));
    if (!lane) y[row] = (z * inv_w) * inv_x;
}

__global__ void __launch_bounds__(512)
vector_output(Matrix m, const float* x, float* y) {
    __shared__ Words act[512];
    __shared__ float wmax[8];
    vector_tile<4096>(m, x, y, blockIdx.x * 16, act, wmax);
}

// Fused 512-thread CTA (16 rows/CTA, in = 3072): matches q8i::fused geometry
// so Q8 and FP16 CTAs coexist in GDP and DSA single-token fused launches.
template<bool VectorQ = false>
__device__ __forceinline__ void low_register(Matrix m, const float* __restrict__ x,
                                           float* __restrict__ y, int count, int base) {
    constexpr int cells = 384, lanes = 32, steps = cells / lanes;
    __shared__ Words act[cells];
    __shared__ float wmax[8];
    if constexpr (VectorQ) {
        if (count == 4096) return vector_tile<3072>(m, x, y, base, act, wmax);
    }
    const int t = threadIdx.x, lane = t % lanes, row = base + t / lanes;
    const auto* xf = reinterpret_cast<const F*>(x);
    F lo = {}, hi = {};
    if (t < cells) {
        lo = xf[2 * t];
        hi = xf[2 * t + 1];
    }

    const float inv_w = row < count ? m.scales[row] : 0.f;
    float mx = t < cells ? fmaxf(maxabs4(lo), maxabs4(hi)) : 0.f;
    mx = wave_max(mx);
    if (!(t & 63)) wmax[t >> 6] = mx;
    __syncthreads();
    mx = wmax[t & 7];
#pragma unroll
    for (int d = 4; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 64));
    float scale_x, inv_x;
    activation_scale(mx, scale_x, inv_x);
    if (t < cells) act[t] = pack_cell(lo, hi, scale_x);
    __syncthreads();
    if (row >= count) return;
    float z = 0.f;
#pragma unroll 2
    for (int j = 0; j < steps; ++j)
        z = dot_cell(m.weights[row * cells + j * lanes + lane], act[j * lanes + lane], z);
#pragma unroll
    for (int d = 16; d; d >>= 1) z += __shfl_xor(z, d, 64);
    if (!lane) y[row] = (z * inv_w) * inv_x;
}

template<bool VectorQ = false>
__device__ __forceinline__ void fused_3072(Matrix m, const float* __restrict__ x,
                                           float* __restrict__ y, int count, int base) {
    constexpr int cells = 384, lanes = 32, steps = cells / lanes, P = 4;
    __shared__ Words act[cells];
    __shared__ float wmax[8];
    if constexpr (VectorQ) {
        if (count == 4096) return vector_tile<3072>(m, x, y, base, act, wmax);
    }
    const int t = threadIdx.x, lane = t % lanes, row = base + t / lanes;
    const auto* xf = reinterpret_cast<const F*>(x);
    F lo = {}, hi = {};
    if (t < cells) {
        lo = xf[2 * t];
        hi = xf[2 * t + 1];
    }
    Words pre[P];
    if (row < count) {
#pragma unroll
        for (int p = 0; p < P; ++p) pre[p] = m.weights[row * cells + p * lanes + lane];
    }
    const float inv_w = row < count ? m.scales[row] : 0.f;
    float mx = t < cells ? fmaxf(maxabs4(lo), maxabs4(hi)) : 0.f;
    mx = wave_max(mx);
    if (!(t & 63)) wmax[t >> 6] = mx;
    __syncthreads();
    mx = wmax[t & 7];
#pragma unroll
    for (int d = 4; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 64));
    float scale_x, inv_x;
    activation_scale(mx, scale_x, inv_x);
    if (t < cells) act[t] = pack_cell(lo, hi, scale_x);
    __syncthreads();
    if (row >= count) return;
    float z = 0.f;
#pragma unroll
    for (int j = 0; j < P; ++j) z = dot_cell(pre[j], act[j * lanes + lane], z);
#pragma unroll 4
    for (int j = P; j < steps; ++j)
        z = dot_cell(m.weights[row * cells + j * lanes + lane], act[j * lanes + lane], z);
#pragma unroll
    for (int d = 16; d; d >>= 1) z += __shfl_xor(z, d, 64);
    if (!lane) y[row] = (z * inv_w) * inv_x;
}

// Standalone single-token GEMV: overlaps initial P cells of HBM weights with
// activation scaling and LDS staging. Identical FP order to fused_3072 and batch.
template<int In, int W, int R, int P>
__device__ __forceinline__ void gemv_rows(int base, const Words* __restrict__ weights, const float* __restrict__ scales,
     const F* __restrict__ x, float* __restrict__ y, int out) {
    constexpr int cells = In / 8, lanes = 32, steps = cells / lanes;
    constexpr int threads = 64 * W, loads = (cells + threads - 1) / threads;
    constexpr int share = lanes / R;
    static_assert(In % 256 == 0 && P <= steps && W <= 8 && (W & (W - 1)) == 0 && lanes % R == 0);
    __shared__ Words act[cells];
    __shared__ float wmax[W];
    const int t = threadIdx.x, lane = t % lanes;
    const int base_row = (base * (2 * W) + t / lanes) * R;
    F lo[loads], hi[loads];
#pragma unroll
    for (int i = 0; i < loads; ++i) {
        const int c = t + i * threads;
        if (c < cells) { lo[i] = x[2 * c]; hi[i] = x[2 * c + 1]; }
    }
    Words pre[R][P > 0 ? P : 1];
    if constexpr (P > 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = base_row + r;
            if (row < out) {
#pragma unroll
                for (int p = 0; p < P; ++p) pre[r][p] = weights[size_t(row) * cells + p * lanes + lane];
            }
        }
    }
    const int slot = lane / share;
    const int out_row = base_row + slot;
    const float inv_w = out_row < out ? scales[out_row] : 0.f;
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < loads; ++i) {
        const int c = t + i * threads;
        if (c < cells) mx = fmaxf(mx, fmaxf(maxabs4(lo[i]), maxabs4(hi[i])));
    }
    mx = wave_max(mx);
    if (!(t & 63)) wmax[t >> 6] = mx;
    __syncthreads();
    mx = wmax[t & (W - 1)];
#pragma unroll
    for (int d = W / 2; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 64));
    float scale_x, inv_x;
    activation_scale(mx, scale_x, inv_x);
#pragma unroll
    for (int i = 0; i < loads; ++i) {
        const int c = t + i * threads;
        if (c < cells) act[c] = pack_cell(lo[i], hi[i], scale_x);
    }
    __syncthreads();
    if (base_row >= out) return;
    float acc[R] = {};
    if constexpr (P > 0) {
#pragma unroll
        for (int j = 0; j < P; ++j) {
            const Words v = act[j * lanes + lane];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = dot_cell(pre[r][j], v, acc[r]);
        }
    }
    if constexpr (P < steps) {
#pragma unroll 4
        for (int j = P; j < steps; ++j) {
            const Words v = act[j * lanes + lane];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = base_row + r;
                if (row < out) acc[r] = dot_cell(weights[size_t(row) * cells + j * lanes + lane], v, acc[r]);
            }
        }
    }
    const float z = q8i::scatter<lanes, R>(acc, lane);
    if (lane % share == 0 && out_row < out) y[out_row] = (z * inv_w) * inv_x;
}

template<int In, int W, int R, int P>
__global__ void __launch_bounds__(64 * W)
gemv(const Words* __restrict__ weights, const float* __restrict__ scales,
     const F* __restrict__ x, float* __restrict__ y, int out) {
    gemv_rows<In,W,R,P>(blockIdx.x,weights,scales,x,y,out);
}

// Per-token activation encoder into q8i::workspace(s): one 256-thread CTA per
// token, single global read of x for in <= 4096.
template<int MaxLoads>
__global__ void __launch_bounds__(256)
encode_tokens(const F* __restrict__ x, Words* __restrict__ act, float* __restrict__ inv_scales, int cells) {
    __shared__ float wmax[4];
    const int t = threadIdx.x, tok = blockIdx.x;
    const F* row = x + size_t(tok) * size_t(cells) * 2;
    Words* dst = act + size_t(tok) * size_t(cells);
    F lo[MaxLoads], hi[MaxLoads];
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < MaxLoads; ++i) {
        const int c = t + i * 256;
        if (c < cells) {
            lo[i] = row[2 * c];
            hi[i] = row[2 * c + 1];
            mx = fmaxf(mx, fmaxf(maxabs4(lo[i]), maxabs4(hi[i])));
        }
    }
    mx = wave_max(mx);
    if (!(t & 63)) wmax[t >> 6] = mx;
    __syncthreads();
    mx = wmax[t & 3];
#pragma unroll
    for (int d = 2; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 64));
    float scale_x, inv_x;
    activation_scale(mx, scale_x, inv_x);
#pragma unroll
    for (int i = 0; i < MaxLoads; ++i) {
        const int c = t + i * 256;
        if (c < cells) dst[c] = pack_cell(lo[i], hi[i], scale_x);
    }
    if (!t) inv_scales[tok] = inv_x;
}

// Tiled prefill/batch GEMM over pre-encoded FP16 activations.
// Each 32-lane half-wave holds R rows x T tokens, split into <=16-element
// register arrays so LLVM promotes every accumulator to VGPRs with zero scratch.
template<int R, int T, int W, bool Full>
__global__ void __launch_bounds__(64 * W)
batch_tiled(const Words* __restrict__ weights, const float* __restrict__ scales,
            const Words* __restrict__ act, const float* __restrict__ inv_x,
            float* __restrict__ y, int cells, int out, int n) {
    constexpr int lanes = 32, threads = 64 * W, H = T * lanes, U = R * T;
    constexpr int halves_n = U > 16 ? 2 : 1, Uh = U / halves_n, Th = T / halves_n;
    constexpr int share = lanes / Uh;
    static_assert(U <= lanes && lanes % Uh == 0 && (halves_n == 1 || T % 2 == 0));
    __shared__ Words xx[H];
    const int id = threadIdx.x, lane = id % lanes;
    const int base_row = (blockIdx.x * (2 * W) + id / lanes) * R;
    const int ft = blockIdx.y * T;
    const int steps = cells / lanes;
    float sum0[Uh] = {};
    float sum1[halves_n == 2 ? Uh : 1] = {};
    for (int j = 0; j < steps; ++j) {
        const int col = j * lanes + lane;
        Words u[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = base_row + r;
            u[r] = (Full || row < out) ? weights[size_t(row) * cells + col] : Words{};
        }
#pragma unroll
        for (int k = 0; k < (H + threads - 1) / threads; ++k) {
            const int i = id + k * threads;
            if (i < H) {
                const int tok = ft + i / lanes;
                const int src = (Full || tok < n) ? tok : ft;
                xx[i] = act[size_t(src) * cells + col];
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < Th; ++t) {
            const Words v = xx[t * lanes + lane];
#pragma unroll
            for (int r = 0; r < R; ++r)
                sum0[t * R + r] = dot_cell(u[r], v, sum0[t * R + r]);
            __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr (halves_n == 2) {
#pragma unroll
            for (int t = 0; t < Th; ++t) {
                const Words v = xx[(Th + t) * lanes + lane];
#pragma unroll
                for (int r = 0; r < R; ++r)
                    sum1[t * R + r] = dot_cell(u[r], v, sum1[t * R + r]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }
    const float z0 = q8i::scatter<lanes, Uh>(sum0, lane);
    if (lane % share == 0) {
        const int slot = lane / share;
        const int row = base_row + slot % R;
        const int tok = ft + slot / R;
        if (Full || (row < out && tok < n))
            y[size_t(tok) * out + row] = (z0 * scales[row]) * inv_x[tok];
    }
    if constexpr (halves_n == 2) {
        const float z1 = q8i::scatter<lanes, Uh>(sum1, lane);
        if (lane % share == 0) {
            const int slot = lane / share;
            const int row = base_row + slot % R;
            const int tok = ft + Th + slot / R;
            if (Full || (row < out && tok < n))
                y[size_t(tok) * out + row] = (z1 * scales[row]) * inv_x[tok];
        }
    }
}

// Full panels only. One activation cell per thread; ping-pong in LDS so
// the next publish barrier also retires readers of the preceding panel.
template<int R, int T>
__global__ void __launch_bounds__(32 * T)
batch_stream(const Words* __restrict__ weights, const float* __restrict__ scales,
             const Words* __restrict__ act, const float* __restrict__ inv_x,
             float* __restrict__ y, int cells, int out) {
    static_assert(R * T == 32 && T % 4 == 0);
    constexpr int H = 32 * T, Th = T / 2;
    __shared__ Words xx[2][H];
    const int id = threadIdx.x, lane = id % 32, group = id / 32;
    const int row = blockIdx.x * 32 + group * R, ft = blockIdx.y * T;
    const Words* a = act + size_t(ft + group) * cells + lane;
    const Words* w = weights + size_t(row) * cells + lane;
    Words x = a[0], u[R];
#pragma unroll
    for (int r = 0; r < R; ++r) u[r] = w[r * cells];
    float lo[16] = {}, hi[16] = {};
#pragma unroll 1
    for (int j = 0; j < cells; j += 32) {
        Words* panel = xx[(j >> 5) & 1];
        panel[id] = x;
        __syncthreads();
        Words nx{}, nu[R] = {};
        if (j + 32 < cells) {
            nx = a[j + 32];
#pragma unroll
            for (int r = 0; r < R; ++r) nu[r] = w[r * cells + j + 32];
        }
        __builtin_amdgcn_sched_barrier(0);
        // Stage a pair ahead: independent LDS reads can overlap the current
        // 16/32 DOT2s without keeping an entire activation panel in VGPRs.
        Words v0 = panel[lane], v1 = panel[lane + 32];
#pragma unroll
        for (int t = 0; t < T; t += 2) {
            Words p0{}, p1{};
            if (t + 2 < T) {
                p0 = panel[(t + 2) * 32 + lane];
                p1 = panel[(t + 3) * 32 + lane];
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int i = (t % Th) * R + r;
                if (t < Th) {
                    lo[i] = dot_cell(u[r], v0, lo[i]);
                    lo[i + R] = dot_cell(u[r], v1, lo[i + R]);
                } else {
                    hi[i] = dot_cell(u[r], v0, hi[i]);
                    hi[i + R] = dot_cell(u[r], v1, hi[i + R]);
                }
            }
            v0 = p0;
            v1 = p1;
        }
        __builtin_amdgcn_sched_barrier(0);
        x = nx;
#pragma unroll
        for (int r = 0; r < R; ++r) u[r] = nu[r];
    }
    const int dst = row + (lane / 2) % R, tok = ft + (lane / 2) / R;
    const float z0 = q8i::scatter<32, 16>(lo, lane);
    const float z1 = q8i::scatter<32, 16>(hi, lane);
    if (!(lane & 1)) {
        const float sw = scales[dst];
        y[size_t(tok) * out + dst] = (z0 * sw) * inv_x[tok];
        y[size_t(tok + Th) * out + dst] = (z1 * sw) * inv_x[tok + Th];
    }
}

struct Encoded {
    const Words* act;
    const float* inv_x;
    int cells;
    int n;
};

// Encode n <= tile_rows tokens (in <= 4096) once into the stream's q8i workspace.
// 256 * (4096 * 2 + 4) = 2.001 MiB <= q8i::workspace (3.375 MiB).
inline Encoded encode(const float* x, int in, int n, hipStream_t s) {
    if (in <= 0 || in > 4096 || (in % 256) != 0 || n <= 0 || n > tile_rows)
        throw std::runtime_error("unsupported precision::encode extent");
    const int cells = in / 8;
    auto* ws = q8i::workspace(s);
    auto* act = reinterpret_cast<Words*>(ws);
    auto* inv_x = reinterpret_cast<float*>(act + size_t(n) * size_t(cells));
    if (cells <= 256)
        encode_tokens<1><<<n, 256, 0, s>>>(reinterpret_cast<const F*>(x), act, inv_x, cells);
    else
        encode_tokens<2><<<n, 256, 0, s>>>(reinterpret_cast<const F*>(x), act, inv_x, cells);
    HIP_OK(hipGetLastError());
    return {act, inv_x, cells, n};
}

template<int R, int T, int W>
inline void launch_batch(Matrix m, const Encoded& e, float* y, int out, hipStream_t s) {
    constexpr int rows_per_cta = 2 * W * R;
    const dim3 grid((out + rows_per_cta - 1) / rows_per_cta, (e.n + T - 1) / T);
    if (out % rows_per_cta == 0 && e.n % T == 0)
        batch_tiled<R, T, W, true><<<grid, 64 * W, 0, s>>>(m.weights, m.scales, e.act, e.inv_x, y, e.cells, out, e.n);
    else
        batch_tiled<R, T, W, false><<<grid, 64 * W, 0, s>>>(m.weights, m.scales, e.act, e.inv_x, y, e.cells, out, e.n);
    HIP_OK(hipGetLastError());
}

inline void project_encoded(Matrix m, const Encoded& e, float* y, int out, hipStream_t s) {
    if (out <= 24) {
        launch_batch<2, 8, 2>(m, e, y, out, s);
    } else if (out < 256) {
        if (e.n >= 16) launch_batch<2, 16, 2>(m, e, y, out, s);
        else launch_batch<2, 8, 2>(m, e, y, out, s);
    } else if (e.n >= 32 && out >= 512) {
        static const int tile = [] {
            const char* value = std::getenv("NEMO_D17_TILE");
            return value ? std::atoi(value) : 0;
        }();
        if ((tile == 1 || tile == 2) && out % 32 == 0 && e.n % 16 == 0) {
            if (tile == 1)
                batch_stream<2, 16><<<dim3(out / 32, e.n / 16), 512, 0, s>>>(
                    m.weights, m.scales, e.act, e.inv_x, y, e.cells, out);
            else
                batch_stream<4, 8><<<dim3(out / 32, e.n / 8), 256, 0, s>>>(
                    m.weights, m.scales, e.act, e.inv_x, y, e.cells, out);
            HIP_OK(hipGetLastError());
            return;
        }
        launch_batch<2, 16, 8>(m, e, y, out, s);
    } else if (e.n >= 16) {
        launch_batch<2, 16, 4>(m, e, y, out, s);
    } else {
        launch_batch<2, 8, 4>(m, e, y, out, s);
    }
}

template<int In, int W, int R, int P>
inline void launch_gemv(Matrix m, const float* x, float* y, int out, hipStream_t s) {
    constexpr int rows_per_cta = 2 * W * R;
    gemv<In, W, R, P><<<(out + rows_per_cta - 1) / rows_per_cta, 64 * W, 0, s>>>(
        m.weights, m.scales, reinterpret_cast<const F*>(x), y, out);
    HIP_OK(hipGetLastError());
}

inline void project(Matrix m, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    if (n <= 0) return;
    if (n == 1) {
        const bool even = (out % 2) == 0;
        if (in == 768) {
            if (even && out >= 512) return launch_gemv<768, 4, 2, 3>(m, x, y, out, s);
            return launch_gemv<768, 4, 1, 3>(m, x, y, out, s);
        }
        if (in == 3072) {
            if (even && out >= 2048) return launch_gemv<3072, 4, 2, 3>(m, x, y, out, s);
            if (out >= 512) return launch_gemv<3072, 2, 1, 4>(m, x, y, out, s);
            return launch_gemv<3072, 4, 1, 4>(m, x, y, out, s);
        }
        if (in == 4096) {
            if (even && out >= 512) return launch_gemv<4096, 4, 2, 3>(m, x, y, out, s);
            return launch_gemv<4096, 4, 1, 4>(m, x, y, out, s);
        }
    }
    for (int at = 0; at < n; at += tile_rows) {
        const int chunk = std::min(tile_rows, n - at);
        const auto enc = encode(x + size_t(at) * size_t(in), in, chunk, s);
        project_encoded(m, enc, y + size_t(at) * size_t(out), out, s);
    }
}
} // namespace precision
