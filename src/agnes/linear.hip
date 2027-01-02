#include "agnes.hpp"
#include <cstdlib>
#include <cstring>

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

template<int Threads>
__global__ void encode(const F4* x, int* a, float* scales, int count) {
    const int i = blockIdx.x * Threads + threadIdx.x;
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

// HC down: just 320 outputs, but 160 groups each. Use five waves per
// output rather than half a wave serially walking 20 rounds. Two lanes
// finish a G64 integer dot. Stage both FMA operands, NOT a rounded product.
template<int T>
__global__ void __launch_bounds__(320) hc_down(const I4* __restrict__ w, const float* ws,
        const I4* __restrict__ a, const float* as, float* y, int out) {
    // Pad by one stripe so adjacent tokens read different LDS banks.
    __shared__ float2 terms[T][168];
    const int id = threadIdx.x, row = blockIdx.x, g = id / 2;
    const int j = row * 640 + 4 * g + id % 2;
    const I4 lo = w[j], hi = w[j + 2]; // even/odd lanes cover quarters 0,2 / 1,3
    const float dw = ws[row * 160 + g];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int k = t * 640 + 4 * g + id % 2;
        int z = dot(hi, a[k + 2], dot(lo, a[k]));
        z += __builtin_amdgcn_mov_dpp(z, 0xb1, 15, 15, false);
        const float scale = dw * as[t * 160 + g];
        if (!(id & 1)) terms[t][g] = make_float2(float(z), scale);
    }
    __syncthreads();
    if (id < 8 * T) {
        const int token = id / 8, stripe = id % 8;
        float sum = 0.f;
#pragma unroll
        for (int b = 0; b < 160; b += 8) {
            const float2 v = terms[token][b + stripe];
            sum = fmaf(v.x, v.y, sum);
        }
        sum = reduce<1>(sum);
        if (!stripe) y[token * out + row] = sum;
    }
}

// One wave handles two rows per R plane. Reuse each activation fragment
// across planes; weights stay in their on-disk order. No CTA-local packing,
// barriers or token tails. Separate the last incomplete stripe for K=320/640.
template<int T, int R, bool Tail>
__global__ void __launch_bounds__(128) short_rows(const I4* __restrict__ w, const float* ws,
        const I4* __restrict__ a, const float* as, float* y, int groups, int out) {
    const int lane = threadIdx.x % 32, row = blockIdx.x * (4 * R) + threadIdx.x / 32;
    float sum[R][T] = {};
    for (int b = 0; b < groups; b += 8) {
        const int g = b + lane / 4;
        if (Tail && g >= groups) continue;
        I4 u[R];
        float dw[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int j = (row + 4 * i) * groups + g;
            u[i] = w[4 * j + lane % 4];
            dw[i] = ws[j];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int k = t * groups + g;
            const I4 v = a[4 * k + lane % 4];
            const float da = as[k];
#pragma unroll
            for (int i = 0; i < R; ++i) {
                int z = dot(u[i], v);
                z += __builtin_amdgcn_mov_dpp(z, 0xb1, 15, 15, false);
                z += __builtin_amdgcn_mov_dpp(z, 0x4e, 15, 15, false);
                sum[i][t] = fmaf(float(z), dw[i] * da, sum[i][t]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = sum[i][t];
            v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 31));
            v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (8 << 10) | 31));
            v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (4 << 10) | 31));
            if (!lane) y[t * out + row + 4 * i] = v;
        }
    }
}

template<int T>
void fast_project(Run r, Mat w, const float* x, float* y) {
    const int groups = w.in / 64, count = groups * T;
    const auto codes = static_cast<const I4*>(w.data);
    const auto scales = reinterpret_cast<const float*>(codes + 4 * groups * w.out);
    I4* a = r.tmp.take<I4>(4 * count);
    float* as = r.tmp.take<float>(count);
    // One wave per block distributes the small encode over more CUs.
    encode<64><<<(count + 3) / 4, 64, 0, r.stream>>>(reinterpret_cast<const F4*>(x),
                                                     reinterpret_cast<int*>(a), as, 16 * count);
    if (groups == 160 && w.out == 320)
        hc_down<T><<<w.out, 320, 0, r.stream>>>(codes, scales, a, as, y, w.out);
    else if (groups % 8)
        short_rows<T, 2, true><<<w.out / 8, 128, 0, r.stream>>>(codes, scales, a, as, y, groups, w.out);
    else if (w.out >= 4096)
        short_rows<T, 2, false><<<w.out / 8, 128, 0, r.stream>>>(codes, scales, a, as, y, groups, w.out);
    else
        short_rows<T, 1, false><<<w.out / 4, 128, 0, r.stream>>>(codes, scales, a, as, y, groups, w.out);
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
    encode<256><<<(count + 15) / 16, 256, 0, r.stream>>>(input, reinterpret_cast<int*>(a), as, 16 * count);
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
// Same encode as pack(), with a quad rather than 16 lanes per G64.
__device__ __forceinline__ float resident_encode(const F4* x, I4& a) {
    F4 v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = x[i];
    float m = fabsf(v[0][0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[i][j]));
    }
    m = fmaxf(m, move<0xb1>(m));
    m = fmaxf(m, move<0x4e>(m));
    const float inv = m > 0.f ? 127.f / m : 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float scaled = v[i][j] * inv;
            asm("" : "+v"(scaled)); // never contract the multiply into RNE
            q[j] = __float_as_int(scaled + 12582912.f);
        }
        const unsigned lo = __builtin_amdgcn_perm(q[1], q[0], 0x0400u);
        const unsigned hi = __builtin_amdgcn_perm(q[3], q[2], 0x0400u);
        a[i] = __builtin_amdgcn_perm(hi, lo, 0x05040100u);
    }
    return m / 127.f;
}

// One volley: N independent weight fragments and scales, no use in between.
template<int N>
__device__ __forceinline__ void resident_fetch(const I4* w, const float* ws, int j, int step,
                                           int part, I4* u, float* dw) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        u[i] = w[4 * (j + i * step) + part];
        dw[i] = ws[j + i * step];
    }
}

// Complete integer G64 dot, replicated over the quad.
__device__ __forceinline__ int resident_dot(I4 u, I4 a) {
    int z = dot(u, a);
    z += __builtin_amdgcn_mov_dpp(z, 0xb1, 15, 15, false);
    z += __builtin_amdgcn_mov_dpp(z, 0x4e, 15, 15, false);
    return z;
}

// Wide K: a wave owns 16 G64 columns (1 KB of each weight row). The integer
// dots may finish in any order; the float chains run after the only barrier.
template<int Waves, int Rows, int U>
__global__ void __launch_bounds__(64 * Waves) resident_columns(const I4* __restrict__ w,
        const float* __restrict__ ws, const F4* __restrict__ x, float* y) {
    static_assert(Rows % U == 0 && 8 * Rows <= 64 * Waves, "invalid column tile");
    constexpr int Groups = 16 * Waves;
    // One stripe of padding puts adjacent rows in opposite LDS bank halves.
    __shared__ float2 terms[Rows][Groups + 8];
    const int id = threadIdx.x, g = id / 4, part = id % 4;
    const int first = blockIdx.x * Rows;
    I4 u[U], a;
    float dw[U];
    resident_fetch<U>(w, ws, first * Groups + g, Groups, part, u, dw);
    const float da = resident_encode(x + 16 * g + 4 * part, a);
#pragma unroll
    for (int r = 0; r < Rows; r += U) {
        if (r) resident_fetch<U>(w, ws, (first + r) * Groups + g, Groups, part, u, dw);
        int z[U];
#pragma unroll
        for (int i = 0; i < U; ++i) z[i] = resident_dot(u[i], a);
        if (!part) {
#pragma unroll
            for (int i = 0; i < U; ++i) terms[r + i][g] = make_float2(float(z[i]), dw[i] * da);
        }
    }
    __syncthreads();
    if (id < 8 * Rows) {
        const int r = id / 8, l = id % 8;
        float sum = 0.f;
#pragma unroll
        for (int b = 0; b < Groups; b += 8) {
            const float2 v = terms[r][b + l];
            sum = fmaf(v.x, v.y, sum);
        }
        sum = reduce<1>(sum);
        if (!l) y[first + r] = sum;
    }
}

// Narrow K: 32 lanes hold the entire quantized vector, five VGPRs per eight
// G64. Each step handles eight adjacent rows per plane across the four waves,
// so one CTA streams a contiguous weight range over all HBM channels.
template<int Groups, int U>
__global__ void __launch_bounds__(256) resident_rows(const I4* __restrict__ w,
        const float* __restrict__ ws, const F4* __restrict__ x, float* y, int out, int span) {
    constexpr int Rounds = (Groups + 7) / 8;
    const int id = threadIdx.x, lane = id % 32, part = lane % 4, half = id / 32;
    const int begin = blockIdx.x * span, end = begin + span < out ? begin + span : out;
    int col[Rounds];
    bool live[Rounds];
    I4 u[Rounds][U], a[Rounds];
    float dw[Rounds][U], da[Rounds];
#pragma unroll
    for (int b = 0; b < Rounds; ++b) {
        const int g = 8 * b + lane / 4;
        live[b] = Groups % 8 == 0 || g < Groups;
        col[b] = live[b] ? g : 0; // idle quads repeat a valid line, then discard it
        resident_fetch<U>(w, ws, (begin + half) * Groups + col[b], 8 * Groups, part, u[b], dw[b]);
    }
#pragma unroll
    for (int b = 0; b < Rounds; ++b) da[b] = resident_encode(x + 16 * col[b] + 4 * part, a[b]);
    for (int first = begin; first < end; first += 8 * U) {
        const int row = first + half;
        if (first != begin) {
#pragma unroll
            for (int b = 0; b < Rounds; ++b)
                resident_fetch<U>(w, ws, row * Groups + col[b], 8 * Groups, part, u[b], dw[b]);
        }
        float sum[U];
#pragma unroll
        for (int i = 0; i < U; ++i) {
            float v = 0.f;
#pragma unroll
            for (int b = 0; b < Rounds; ++b) {
                const float next = fmaf(float(resident_dot(u[b][i], a[b])), dw[b][i] * da[b], v);
                v = live[b] ? next : v;
            }
            asm("" : "+v"(v)); // a one-term chain must not contract into the tree
            v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 31));
            v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (8 << 10) | 31));
            v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (4 << 10) | 31));
            sum[i] = v;
        }
        if (!lane) {
#pragma unroll
            for (int i = 0; i < U; ++i) y[row + 8 * i] = sum[i];
        }
    }
}

// Requires r.n==1 and W8 codes. Uses no scratch; x and y must not overlap.
void resident_one(Run r, Mat w, const float* x, float* y) {
    const int groups = w.in / 64;
    const auto codes = static_cast<const I4*>(w.data);
    const auto scales = reinterpret_cast<const float*>(codes + 4 * groups * w.out);
    const auto input = reinterpret_cast<const F4*>(x);
    if (groups == 160 && w.out == 320)
        resident_columns<10, 5, 5><<<w.out / 5, 640, 0, r.stream>>>(codes, scales, input, y);
    else if (groups == 96 && w.out == 2560)
        resident_columns<6, 16, 8><<<w.out / 16, 384, 0, r.stream>>>(codes, scales, input, y);
    else if (groups == 5 && w.out == 10240)
        resident_rows<5, 8><<<w.out / 64, 256, 0, r.stream>>>(codes, scales, input, y, w.out, 64);
    else if (groups == 10 && w.out == 2560)
        resident_rows<10, 4><<<w.out / 32, 256, 0, r.stream>>>(codes, scales, input, y, w.out, 32);
    else if (groups == 40 && w.out >= 65536 && w.out % 8 == 0)
        resident_rows<40, 1><<<(w.out + 255) / 256, 256, 0, r.stream>>>(codes, scales, input, y, w.out, 256);
    else
        project<1>(r, w, x, y);
}

// A single H-vector feeds 3-4 disjoint products. Keep unrelated BF16
// rows in the same grid: their launch overhead exceeds their HBM time.
struct Span {
    const void* w;
    float* y;
    int offset,count,bits;
};
template<int Lanes>
__global__ void __launch_bounds__(128) cluster(Span a,Span b,Span c,Span d,const float2* x,
                                              const I4* activ,const float* scales) {
    constexpr int Groups=H/64, Parts=Lanes/8;
    const int block=blockIdx.x, t=threadIdx.x;
    const Span p=block>=d.offset?d:block>=c.offset?c:block>=b.offset?b:a;
    int local=block-p.offset;
    if(p.bits==16) {
        const int row=local*2+t/64;
        if(row>=p.count) return;
        float dot=0;
        const unsigned* w=static_cast<const unsigned*>(p.w)+row*(H/2);
#pragma unroll
        for(int k=t%64;k<H/2;k+=64) {
            float2 v=x[k]; unsigned u=w[k];
            dot=fmaf(__uint_as_float(u<<16),v.x,dot);
            dot=fmaf(__uint_as_float(u&0xffff0000u),v.y,dot);
        }
#pragma unroll
        for(int s=32;s;s>>=1) dot+=__shfl_xor(dot,s,64);
        if(!(t&63)) p.y[row]=dot;
        return;
    }
    const auto* w=static_cast<const I4*>(p.w);
    const auto* ws=reinterpret_cast<const float*>(w+p.count*(H/16));
    const int lane=t%Lanes,row=local*(128/Lanes)+t/Lanes;
    float sum=0;
#pragma unroll
    for(int g=lane/Parts;g<Groups;g+=8) {
        int j=row*Groups+g, z=0;
#pragma unroll
        for(int i=lane%Parts;i<4;i+=Parts) z=dot(w[j*4+i],activ[g*4+i],z);
        if constexpr(Parts>=2) z+=__builtin_amdgcn_mov_dpp(z,0xb1,15,15,false);
        if constexpr(Parts==4) z+=__builtin_amdgcn_mov_dpp(z,0x4e,15,15,false);
        sum=fmaf(float(z),ws[j]*scales[g],sum);
    }
    float v=reduce<Parts>(sum);
    if(!lane) p.y[row]=v;
}
} // namespace

void fan(Run r,const float* x,std::initializer_list<Projection> targets) {
    auto* mode=std::getenv("AGNES_FAN");
    if(!mode || r.n!=1) {
        for(auto p:targets) linear(r,p.w,x,p.y);
        return;
    }
    const bool wide=*mode=='3';
    int count=0,t=0;
    Span parts[4]={};
    for(auto p:targets) {
        Mat w=p.w;
        if(w.in!=H || t>=4 || (w.bits!=16 && (w.bits!=8 || w.out%8)))
            throw std::invalid_argument("invalid Agnes projection set");
        parts[t++]={w.data,p.y,count,w.out,w.bits};
        count+=w.bits==16?(w.out+1)/2:w.out/(wide?4:8);
    }
    while(t<4) parts[t++].offset=count;
    auto* a=r.tmp.take<I4>(H/16);
    auto* scale=r.tmp.take(H/64);
    encode<64><<<H/256,64,0,r.stream>>>(reinterpret_cast<const F4*>(x),reinterpret_cast<int*>(a),scale,H/4);
    auto in=reinterpret_cast<const float2*>(x);
    if(wide) cluster<32><<<count,128,0,r.stream>>>(parts[0],parts[1],parts[2],parts[3],in,a,scale);
    else cluster<16><<<count,128,0,r.stream>>>(parts[0],parts[1],parts[2],parts[3],in,a,scale);
    check(hipGetLastError());
}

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
        if (r.n == 1 && std::getenv("AGNES_RESIDENT")) {
            resident_one(r,w,x,y);
            check(hipGetLastError());
            return;
        }
        static const bool fast = [] {
            const char* mode = std::getenv("AGNES_LINEAR");
            return mode && !std::strcmp(mode, "fast");
        }();
        if (fast && r.n <= 8 && !(w.out % 8)) {
            switch (r.n) {
                case 1: return fast_project<1>(r, w, x, y);
                case 2: return fast_project<2>(r, w, x, y);
                case 3: return fast_project<3>(r, w, x, y);
                case 4: return fast_project<4>(r, w, x, y);
                case 5: return fast_project<5>(r, w, x, y);
                case 6: return fast_project<6>(r, w, x, y);
                case 7: return fast_project<7>(r, w, x, y);
                case 8: return fast_project<8>(r, w, x, y);
            }
        }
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
