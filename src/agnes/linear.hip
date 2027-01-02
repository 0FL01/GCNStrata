#include "agnes.hpp"

namespace agnes {
namespace {
using I4 = int __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));

// Like Nemo q8i, but G64: one DPP row encodes one scale and 16 words.
// Keep the multiply separate from RNE, including when inlined into decode.
template<int Move>
__device__ __forceinline__ float move(float x) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), Move, 15, 15, false));
}
__device__ __forceinline__ void pack(F4 v, int* words, float* scales, int i) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = fmaxf(m, move<0xb1>(m));  // xor 1
    m = fmaxf(m, move<0x4e>(m));  // xor 2
    m = fmaxf(m, move<0x141>(m)); // mirror eight
    m = fmaxf(m, move<0x140>(m)); // mirror sixteen
    const float inv = m > 0.f ? 127.f / m : 0.f;
    unsigned q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float scaled = v[j] * inv;
        asm("" : "+v"(scaled));
        q[j] = __float_as_int(scaled + 12582912.f);
    }
    const unsigned lo = __builtin_amdgcn_perm(q[1], q[0], 0x0400u);
    const unsigned hi = __builtin_amdgcn_perm(q[3], q[2], 0x0400u);
    words[i] = __builtin_amdgcn_perm(hi, lo, 0x05040100u);
    if (!(i & 15)) scales[i / 16] = m / 127.f;
}

__global__ void encode(const F4* x, int* a, float* scales, int count) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) pack(x[i], a, scales, i);
}

__device__ __forceinline__ int dot(I4 w, I4 a, int z = 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) z = __builtin_amdgcn_sdot4(w[i], a[i], z, false);
    return z;
}

// Every path forms the *integer* G64 dot before scaling, then accumulates
// groups l, l+8, ... by FMA. Only the lane spacing of the XOR tree changes.
template<int Stride>
__device__ __forceinline__ float reduce(float v) {
#pragma unroll
    for (int d = 4; d; d >>= 1) v += __shfl_xor(v, d * Stride, 64);
    return v;
}

// Two outputs per wave. Adjacent quads fetch full, aligned cache lines.
// For short projections avoid an extra launch by encoding inside the CTA.
template<int T, bool Fused>
__global__ void __launch_bounds__(256) rows(const I4* __restrict__ w, const float* ws,
        const F4* x, const I4* a, const float* as, float* y, int groups, int out, int n) {
    extern __shared__ I4 lds[];
    const int id = threadIdx.x, first = blockIdx.y * T;
    if constexpr (Fused) {
        float* s = reinterpret_cast<float*>(lds + 4 * groups * T);
        for (int i = id; i < 16 * groups * T; i += 256) {
            const int j = first * groups * 16 + i;
            pack(j < n * groups * 16 ? x[j] : F4{}, reinterpret_cast<int*>(lds), s, i);
        }
        __syncthreads();
        a = lds;
        as = s;
    }
    const int row = blockIdx.x * 8 + id / 32;
    if (row >= out) return;
    const int lane = id % 32, part = lane % 4;
    float sum[T] = {};
    for (int g = lane / 4; g < groups; g += 8) {
        const int j = row * groups + g;
        const I4 u = w[4 * j + part];
        const float dw = ws[j];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int token = Fused ? t : (first + t < n ? first + t : first);
            const int k = token * groups + g;
            int z = dot(u, a[4 * k + part]);
            z += __builtin_amdgcn_mov_dpp(z, 0xb1, 15, 15, false);
            z += __builtin_amdgcn_mov_dpp(z, 0x4e, 15, 15, false);
            sum[t] = fmaf(float(z), dw * as[k], sum[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = reduce<4>(sum[t]);
        if (!lane && first + t < n) y[(first + t) * out + row] = v;
    }
}

// 32 outputs x 16 tokens, eight K stripes. Transpose cache-line quarters
// into four LDS planes: coalesced VMEM, contiguous stripes for ds_read_b128.
// A thread reuses each 16-byte fragment for four independent dots.
struct Tile {
    // Offset adjacent quarters by two I4s so quad stores use distinct banks.
    I4 data[4][(32 + 16) * 8 + 2];
    float scale[(32 + 16) * 8];
};

// Each stripe keeps two results. Preserve the decode XOR order 4,2,1.
template<int D>
__device__ __forceinline__ void scatter(float (&sum)[4][4], int l) {
#pragma unroll
    for (int k = 0; k < 2 * D; ++k) {
        const float lo = sum[k / 4][k % 4], hi = sum[(k + 2 * D) / 4][(k + 2 * D) % 4];
        const float send = l & D ? lo : hi;
        sum[k / 4][k % 4] = (l & D ? hi : lo) + __shfl_xor(send, D, 64);
    }
    if constexpr (D > 1) scatter<D / 2>(sum, l);
}

template<bool Full>
__global__ void __launch_bounds__(256) bulk(const I4* __restrict__ w, const float* ws,
        const I4* __restrict__ a, const float* as, float* y, int groups, int out, int n) {
    __shared__ Tile tile;
    const int id = threadIdx.x, l = id % 8, r = id / 8 % 8, t = id / 64;
    const int row = blockIdx.x * 32, token = blockIdx.y * 16;
    float sum[4][4] = {};
    for (int b = 0; b < groups; b += 8) {
        const int g = b + id / 4 % 8;
        const int p = id % 4;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int j = i * 8 + id / 32;
            const int src = i < 4 ? row + j : token + j - 32;
            const bool valid = Full || (g < groups && src < (i < 4 ? out : n));
            const int idx = valid ? src * groups + g : 0;
            tile.data[p][i * 64 + id / 4] = (i < 4 ? w : a)[4 * idx + p];
        }
        const int wg = b + l, wr = row + id / 8, at = token + id / 8;
        tile.scale[id] = Full || (wg < groups && wr < out) ? ws[wr * groups + wg] : 0.f;
        if (id < 128) tile.scale[256 + id] = Full || (wg < groups && at < n) ? as[at * groups + wg] : 0.f;
        __syncthreads();
        int z[4][4] = {};
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            I4 v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = tile.data[part][256 + (t + 4 * j) * 8 + l];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const I4 u = tile.data[part][(r + 8 * i) * 8 + l];
#pragma unroll
                for (int j = 0; j < 4; ++j) z[i][j] = dot(u, v[j], z[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float dw = tile.scale[(r + 8 * i) * 8 + l];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float da = tile.scale[256 + (t + 4 * j) * 8 + l];
                sum[i][j] = fmaf(float(z[i][j]), dw * da, sum[i][j]);
            }
        }
        __syncthreads();
    }
    scatter<4>(sum, l);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int o = row + r + 8 * (l / 2), q = token + t + 4 * (2 * (l % 2) + k);
        if (Full || (o < out && q < n)) y[q * out + o] = sum[0][k];
    }
}

// Raw BF16, not BF16-rounded inputs. A whole wave owns one output and
// visits the same pairs of K columns for every batch size.
template<int T>
__global__ void bf16(const unsigned* __restrict__ w, const float2* __restrict__ x,
                     float* y, int pairs, int out, int n) {
    const int row = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64;
    if (row >= out) return;
    const int first = blockIdx.y * T;
    float sum[T] = {};
#pragma unroll 4
    for (int k = lane; k < pairs; k += 64) {
        const unsigned u = w[row * pairs + k];
        const float lo = __uint_as_float(u << 16), hi = __uint_as_float(u & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int token = first + t < n ? first + t : first;
            const float2 a = x[token * pairs + k];
            sum[t] = fmaf(hi, a.y, fmaf(lo, a.x, sum[t]));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float z = sum[t];
#pragma unroll
        for (int d = 32; d; d >>= 1) z += __shfl_xor(z, d, 64);
        if (!lane && first + t < n) y[(first + t) * out + row] = z;
    }
}

template<int T>
void project(Run r, Mat w, const float* x, float* y) {
    const int groups = w.in / 64, count = groups * r.n;
    const auto codes = static_cast<const I4*>(w.data);
    const auto scales = reinterpret_cast<const float*>(codes + 4 * groups * w.out);
    const auto input = reinterpret_cast<const F4*>(x);
    const dim3 grid((w.out + 7) / 8, (r.n + T - 1) / T);
    if constexpr (T <= 4) {
        const int bytes = T * groups * 68;
        if (bytes <= 12288 && w.out <= 16384) {
            rows<T, true><<<grid, 256, bytes, r.stream>>>(codes, scales, input, nullptr, nullptr,
                                                         y, groups, w.out, r.n);
            return;
        }
    }
    I4* a = r.tmp.take<I4>(4 * count);
    float* as = r.tmp.take<float>(count);
    encode<<<(count + 15) / 16, 256, 0, r.stream>>>(input, reinterpret_cast<int*>(a), as, 16 * count);
    if constexpr (T == 16) {
        const dim3 tiles((w.out + 31) / 32, grid.y);
        if (!(groups % 8 || w.out % 32 || r.n % 16))
            bulk<true><<<tiles, 256, 0, r.stream>>>(codes, scales, a, as, y, groups, w.out, r.n);
        else
            bulk<false><<<tiles, 256, 0, r.stream>>>(codes, scales, a, as, y, groups, w.out, r.n);
    } else {
        rows<T, false><<<grid, 256, 0, r.stream>>>(codes, scales, nullptr, a, as, y, groups, w.out, r.n);
    }
}
} // namespace

void linear(Run r, Mat w, const float* x, float* y) {
    if (r.n < 1 || r.n > MAX_BATCH || w.in <= 0 || w.in % 64 || w.out <= 0)
        throw std::invalid_argument("invalid Agnes linear shape");
    if (w.bits == 16) {
        const auto weights = static_cast<const unsigned*>(w.data);
        const auto input = reinterpret_cast<const float2*>(x);
        const int blocks = (w.out + 3) / 4;
        if (r.n == 1 || w.out <= 32)
            bf16<1><<<dim3(blocks, r.n), 256, 0, r.stream>>>(weights, input, y, w.in / 2, w.out, r.n);
        else
            bf16<4><<<dim3(blocks, (r.n + 3) / 4), 256, 0, r.stream>>>(weights, input, y, w.in / 2, w.out, r.n);
    } else if (w.bits == 8) {
        if (r.n == 1) project<1>(r, w, x, y);
        else if (r.n == 2) project<2>(r, w, x, y);
        else if (r.n <= 4) project<4>(r, w, x, y);
        else if (r.n <= 8) project<8>(r, w, x, y);
        else project<16>(r, w, x, y);
    } else {
        throw std::invalid_argument("invalid Agnes linear weight type");
    }
}
} // namespace agnes
