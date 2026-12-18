#pragma once

// Included inside namespace nemo. Mistral 5 Nano: NoPE MQA and an independent
// four-head indexer. Cache rows are contiguous, two binary16s per float slot by default.
namespace dsa_detail {
constexpr int dim = 256, heads = 16, idim = 128, ih = 4, top = 2048;
constexpr int tile = 32, stride = dim + 2;
#ifdef NEMO_DSA_FP32
using Element = float;
#else
using Element = _Float16;
#endif
using H4 = Element __attribute__((ext_vector_type(4)));
constexpr int pair_slots = 2 * sizeof(Element) / sizeof(float);
#ifndef NE_K8
#define NE_K8 0
#endif
#ifndef NE_V8
#define NE_V8 0
#endif
// Each compressed plane is 64 signed-byte words and eight FP32 scales.
// A pair of adjacent dot lanes owns a group: channels 8*g+[0,8) in
// each of the four 64-channel stripes. No padding in committed rows.
constexpr int words8 = dim/4, slots8 = words8 + dim/32;
constexpr int v_base = NE_K8 ? slots8 : dim/2 * pair_slots;
constexpr int kv_stride = v_base + (NE_V8 ? slots8 : dim/2 * pair_slots);
constexpr int index_stride = idim/2 * pair_slots;

__device__ __forceinline__ H4 load4(const float* p) {
    H4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ void pack(float* out, float a, float b) {
    const Element pair[2] = {Element(a), Element(b)};
    __builtin_memcpy(out, pair, sizeof(pair));
}

template<int width>
__device__ __forceinline__ float sum(float v) {
#pragma unroll
    for (int i = width / 2; i; i >>= 1) v += __shfl_xor(v, i, 64);
    return v;
}

#if NE_K8 || NE_V8
// One wave per projection. Q reuses its own FP32 scratch, with a second
// signed base-254 digit so only K has appreciable rounding error.
template<bool query>
__device__ __forceinline__ void pack8(const float* src, float* dst) {
    const int lane = threadIdx.x;
    float x[4], m = 0;
#pragma unroll
    for (int z = 0; z < 4; ++z) {
        x[z] = src[4*lane+z];
        m = fmaxf(m, fabsf(x[z]));
    }
    m = fmaxf(m, __shfl_xor(m, 1, 64));
    m = fmaxf(m, __shfl_xor(m, 16, 64));
    m = fmaxf(m, __shfl_xor(m, 32, 64));
    const float inv = m > 0 ? 127.f/m : 0.f;
    unsigned hi = 0, lo = 0;
#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const float a = x[z]*inv, h = nearbyintf(a);
        hi |= (unsigned(int(h)) & 255u) << (8*z);
        if constexpr (query) {
            const int l = int(nearbyintf((a-h)*254.f));
            lo |= (unsigned(l) & 255u) << (8*z);
        }
    }
    if constexpr (query) __syncthreads(); // all in-place reads complete
    __builtin_memcpy(dst+lane, &hi, sizeof(hi));
    if constexpr (query) __builtin_memcpy(dst+words8+lane, &lo, sizeof(lo));
    if (lane < 16 && !(lane & 1))
        dst[(query ? 2 : 1)*words8 + lane/2] = m / (query ? 127.f*254.f : 127.f);
}
#endif

// K and V are raw projections. Only the index key gets affine LayerNorm.
// Append-only MTP launches just the first five blocks, without Q.
constexpr int store_blocks = 5 + (NE_K8 ? heads : 0);
__global__ void store(const float* k, const float* v, const float* raw, const float* w, const float* b,
                      float* cache, float* index, float* q) {
    const int lane = threadIdx.x;
#if NE_K8
    if (blockIdx.x >= 5) {
        q += (blockIdx.y*heads + blockIdx.x-5)*dim;
        pack8<true>(q, q);
        return;
    }
#endif
    if (blockIdx.x < 4) {
        const bool value = blockIdx.x >= 2;
        const float* src = (value ? v : k) + blockIdx.y * dim;
        float* dst = cache + blockIdx.y * kv_stride + (value ? v_base : 0);
#if NE_K8 || NE_V8
        if (value ? NE_V8 : NE_K8) {
            if (!(blockIdx.x & 1)) pack8<false>(src, dst);
            return;
        }
#endif
        const int i = (blockIdx.x & 1)*64 + lane;
        pack(dst + i*pair_slots, src[2*i], src[2*i+1]);
        return;
    }
    const int i = 2 * lane;
    raw += blockIdx.y * idim;
    float a = raw[i], c = raw[i+1];
    const float mean = sum<64>(a + c) / idim;
    a -= mean;
    c -= mean;
    const float inv = rsqrtf(sum<64>(a*a + c*c) / idim + 1e-6f);
    pack(index + blockIdx.y * index_stride + lane * pair_slots, a * inv * w[i] + b[i], c * inv * w[i+1] + b[i+1]);
}

__device__ __forceinline__ float sum256(float x, float* shared) {
    const int t = threadIdx.x;
    x = sum<64>(x);
    if (!(t & 63)) shared[t >> 6] = x;
    __syncthreads();
    x = sum<4>(shared[t & 3]);
    __syncthreads();
    return x;
}

__global__ void norm_query(const float* x, const float* w, const float* b, float* out) {
    __shared__ float part[4];
    const int t = threadIdx.x;
    x += blockIdx.x * 3072;
    out += blockIdx.x * 3072;
    float total = 0;
    for (int i = t; i < 3072; i += 256) total += x[i];
    const float mean = sum256(total, part) / 3072;
    float var = 0;
    for (int i = t; i < 3072; i += 256) {
        const float d = x[i] - mean;
        var += d*d;
    }
    const float inv = rsqrtf(sum256(var, part) / 3072 + 1e-6f);
    for (int i = t; i < 3072; i += 256) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

// Eight keys per wave. Keep the four dot products independent until ReLU;
// the index weights themselves are signed. Turn scores into monotone uints.
__global__ __launch_bounds__(256) void score(const float* index, const float* q, const float* weights,
                      unsigned* keys, int n) {
    // Adjacent CTAs share the same 32 index keys across queries.
    q += blockIdx.x * ih * idim;
    weights += blockIdx.x * ih;
    keys += blockIdx.x * gridDim.y * 32;
    n += blockIdx.x;
    const int t = blockIdx.y * 256 + threadIdx.x, row = t / 8, lane = t & 7;
    float dot[ih] = {};
#pragma unroll
    for (int i = lane * 4; i < idim; i += 32) {
        const H4 k = row < n ? load4(index + row * index_stride + i/2 * pair_slots) : H4{};
#pragma unroll
        for (int h = 0; h < ih; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) dot[h] += q[h*idim + i+j] * float(k[j]);
        }
    }
    float s = 0;
#pragma unroll
    for (int h = 0; h < ih; ++h)
        s += fmaxf(sum<8>(dot[h]), 0.f) * (weights[h] * 0.04419417382415922f);
    if (!lane && row < n) {
        unsigned u = __float_as_uint(s);
        if ((u << 1) == 0) u = 0; // tie both signed zeros
        keys[row] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
    }
}

// gfx906: only the leader of each octet consumes the reduction. A row
// shift by four is XOR 4 for lanes 0..3 and 8..11 of each 16-lane row;
// the two quad permutations only mix those surviving lanes with each other.
__device__ __forceinline__ float sum_octet_leader(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
    return v;
}

// Fixed 2 x 32 wave microtile, including ragged workspace chunks. Duplicate
// the final valid query/key for padding, then predicate only the stores.
__global__ __launch_bounds__(64) void score_tiled(const float* __restrict__ index,
        const float* __restrict__ q, const float* __restrict__ weights,
        unsigned* __restrict__ keys, int first, int rows) {
    using Q4 = float __attribute__((ext_vector_type(4), aligned(4)));
    const int query = 2 * blockIdx.x, lane = threadIdx.x & 7;
    const int base = 32 * blockIdx.y + threadIdx.x / 8;
    const int last = first + (query+1 < rows ? query+1 : query) - 1;
    const int next = query+1 < rows ? ih*idim : 0;
    q += query*ih*idim;
    int offset[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = base + 8*r;
        offset[r] = (row < last ? row : last)*index_stride + lane*2*pair_slots;
    }
    float dot[2][4][ih] = {};
#pragma unroll 1
    for (int i = 0; i < idim; i += 32) {
        Q4 k[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const H4 v = load4(index + offset[r] + i/2*pair_slots);
#pragma unroll
            for (int j = 0; j < 4; ++j) k[r][j] = float(v[j]);
        }
#pragma unroll
        for (int a = 0; a < 2; ++a) {
#pragma unroll
            for (int h = 0; h < ih; ++h) {
                Q4 x;
                __builtin_memcpy(&x, q + a*next + h*idim + i + lane*4, sizeof(x));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) dot[a][r][h] += x[j] * k[r][j];
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        if (query+a >= rows) continue;
        float value[4] = {};
#pragma unroll
        for (int h = 0; h < ih; ++h) {
            const float scale = weights[(query+a)*ih+h] * 0.04419417382415922f;
#pragma unroll
            for (int r = 0; r < 4; ++r)
                value[r] += fmaxf(sum_octet_leader(dot[a][r][h]), 0.f) * scale;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = base + 8*r;
            if (!lane && row < first + query + a) {
                unsigned u = __float_as_uint(value[r]);
                if ((u << 1) == 0) u = 0;
                keys[(query+a)*gridDim.y*32 + row] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
            }
        }
    }
}


// Four most-significant-byte passes find the exact kth score. No inter-block
// ordering assumptions: each block owns a histogram, then one CTA selects.
// Stripe hot bytes over LDS banks, then reduce locally before choose.
template<int stripes>
__global__ void histogram(const unsigned* keys, int n, unsigned* hist,
                          const unsigned* state, int shift, int pitch) {
    keys += blockIdx.y * pitch;
    hist += blockIdx.y * gridDim.x * 256;
    state += blockIdx.y * 2;
    n += blockIdx.y;
    constexpr int step = stripes == 1 ? 256 : 257;
    __shared__ unsigned bins[step*stripes];
    const int t = threadIdx.x;
    const unsigned prefix = shift == 24 ? 0u : state[0];
    const unsigned mask = 0xffffff00u << shift;
#pragma unroll
    for (int j = 0; j < stripes; ++j) bins[j*step+t] = 0;
    __syncthreads();
    for (int i = blockIdx.x * 256 + t; i < n; i += gridDim.x * 256) {
        const unsigned k = keys[i];
        if ((k & mask) == prefix) atomicAdd(bins + (t % stripes)*step + ((k >> shift) & 255), 1u);
    }
    __syncthreads();
    unsigned total = 0;
#pragma unroll
    for (int j = 0; j < stripes; ++j) total += bins[j*step+t];
    hist[blockIdx.x * 256 + t] = total;
}

// Inclusive block scan. All 256 lanes participate, including empty chunks.
__device__ __forceinline__ unsigned scan(unsigned x, unsigned* tmp) {
    const int t = threadIdx.x, wave = t >> 6;
#pragma unroll
    for (int i = 1; i < 64; i *= 2) {
        const unsigned a = __shfl_up(x, i, 64);
        if ((t & 63) >= i) x += a;
    }
    if ((t & 63) == 63) tmp[wave] = x;
    __syncthreads();
    for (int i = 0; i < wave; ++i) x += tmp[i];
    __syncthreads();
    return x;
}

__global__ void choose(const unsigned* hist, int blocks, unsigned* state, int shift) {
    __shared__ unsigned tmp[4];
    hist += blockIdx.x * blocks * 256;
    state += blockIdx.x * 2;
    const int bin = 255 - threadIdx.x;
    unsigned count = 0;
    for (int b = 0; b < blocks; ++b) count += hist[256*b + bin];
    const unsigned rank = shift == 24 ? top : state[1];
    const unsigned end = scan(count, tmp);
    if (end - count < rank && rank <= end) {
        state[0] = (shift == 24 ? 0u : state[0]) | (unsigned(bin) << shift);
        state[1] = rank - (end - count);
    }
}

// Single long query: split the histogram rows over 16 wave64s. A lane
// owns four adjacent bins; the final wave scans groups in descending order
// and resolves the winning group locally. No cross-CTA synchronization.
__global__ __launch_bounds__(1024) void choose_single(const unsigned* hist, int blocks,
                                                       unsigned* state, int shift) {
    using Four = unsigned __attribute__((ext_vector_type(4)));
    __shared__ Four partial[16][64];
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int group = 63 - lane;
    Four counts = {};
#pragma unroll 4
    for (int b = wave; b < blocks; b += 16) {
        Four v;
        __builtin_memcpy(&v, hist + b*256 + group*4, sizeof(v));
        counts += v;
    }
    const unsigned rank = shift == 24 ? top : state[1];
    partial[wave][lane] = counts;
    __syncthreads();
    if (wave) return;
#pragma unroll
    for (int w = 1; w < 16; ++w) counts += partial[w][lane];
    const unsigned total = counts[0] + counts[1] + counts[2] + counts[3];
    unsigned end = total;
#pragma unroll
    for (int i = 1; i < 64; i *= 2) {
        const unsigned a = __shfl_up(end, i, 64);
        if (lane >= i) end += a;
    }
    unsigned before = end - total;
    if (before < rank && rank <= end) {
#pragma unroll
        for (int j = 3; j >= 0; --j) {
            if (rank <= before + counts[j]) {
                const unsigned bin = group*4 + j;
                state[0] = (shift == 24 ? 0u : state[0]) | (bin << shift);
                state[1] = rank - before;
                break;
            }
            before += counts[j];
        }
    }
}

// Compact the two sets separately, each in position order. state[1] is
// precisely the number of earliest threshold ties needed to complete top-k.
template<bool emit>
__global__ void compact(const unsigned* keys, int n, const unsigned* state,
                        unsigned* offsets, int* selected, int pitch) {
    keys += blockIdx.y * pitch;
    state += blockIdx.y * 2;
    offsets += blockIdx.y * 512;
    selected += blockIdx.y * top;
    n += blockIdx.y;
    const int lane = threadIdx.x, b = blockIdx.x;
    const int chunk = (n + 255) / 256;
    const unsigned cut = state[0];
    unsigned a = emit ? offsets[b] : 0, e = emit ? offsets[256+b] : 0;
    const unsigned long long lower = (1ull << lane) - 1;
    for (int base = b * chunk; base < (b+1) * chunk && base < n; base += 64) {
        const int i = base + lane;
        const bool valid = i < n && i < (b+1) * chunk;
        const unsigned k = valid ? keys[i] : 0;
        const auto gt = __ballot(valid && k > cut);
        const auto eq = __ballot(valid && k == cut);
        if (emit && valid && k >= cut) {
            const unsigned j = k > cut ? a + __popcll(gt & lower) : e + __popcll(eq & lower);
            if (j < top) selected[j] = i;
        }
        a += __popcll(gt);
        e += __popcll(eq);
    }
    if (!emit && !lane) {
        offsets[b] = a;
        offsets[256+b] = e;
    }
}

__global__ void prefix(unsigned* offsets, const unsigned* state) {
    __shared__ unsigned tmp[4];
    const int t = threadIdx.x;
    offsets += blockIdx.x * 512;
    state += blockIdx.x * 2;
    const unsigned a = offsets[t], e = offsets[256+t];
    offsets[t] = scan(a, tmp) - a;
    offsets[256+t] = top - state[1] + scan(e, tmp) - e;
}

// Same lane-local product and reduction for dense, sparse and grouped MQA.
template<int group>
__device__ __forceinline__ void qk(const float* q, const float* k, int d, float (&dot)[group]) {
#if NE_K8
    int hi[group] = {}, lo[group] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = d/4 + 16*j;
        int key;
        __builtin_memcpy(&key, k+i, sizeof(key));
#pragma unroll
        for (int h = 0; h < group; ++h) {
            int a, b;
            __builtin_memcpy(&a, q+h*dim+i, sizeof(a));
            __builtin_memcpy(&b, q+h*dim+words8+i, sizeof(b));
            hi[h] = __builtin_amdgcn_sdot4(key, a, hi[h], false);
            lo[h] = __builtin_amdgcn_sdot4(key, b, lo[h], false);
        }
    }
#pragma unroll
    for (int h = 0; h < group; ++h) {
        const float scale = k[words8+d/8] * q[h*dim+2*words8+d/8];
        dot[h] = float(254*hi[h] + lo[h]) * scale;
    }
#else
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = d + 64*j;
        const H4 key = load4(k + c/2*pair_slots);
#pragma unroll
        for (int z = 0; z < 4; ++z) {
#pragma unroll
            for (int h = 0; h < group; ++h) dot[h] += q[h*dim+c+z] * float(key[z]);
        }
    }
#endif
}

#if NE_V8
using V4 = signed char __attribute__((ext_vector_type(4)));
__device__ __forceinline__ V4 value4(const float* row, int c) {
    V4 v;
    __builtin_memcpy(&v, row+v_base+c/4, sizeof(v));
    return v;
}
#else
using V4 = H4;
__device__ __forceinline__ V4 value4(const float* row, int c) {
    return load4(row+v_base+c/2*pair_slots);
}
#endif

// Split each head into 32-key tiles. A wave handles four keys at a time,
// with 16 lanes covering all 256 channels. Emit unnormalized partials and
// (maximum, mass) so the second pass can combine them without overflow.
template<bool batched>
__global__ __launch_bounds__(64) void attend(const float* q, const float* cache, const int* selected,
                       int n, float* partial, float* out) {
    // Schedule all MQA heads together, and dense queries together per KV tile.
    const int h = batched ? blockIdx.x : blockIdx.y;
    const int row = batched ? (selected ? blockIdx.z : blockIdx.y) : 0;
    const int part = batched ? (selected ? blockIdx.y : blockIdx.z) : blockIdx.x;
    if (selected) selected += row * top;
    else n += row;
    if (part * tile >= n) return;
    const int tiles = (n + tile-1)/tile;
    q += row * heads * dim;
    out += row * heads * dim;
    partial += row * heads * (selected ? gridDim.y : gridDim.z) * stride;
    const int lane = threadIdx.x, d = (lane & 15) * 4;
    const int start = part * tile + (lane >> 4);
    float logits[tile/4], mx = -3.402823466e38f;
    int rows[tile/4];
#pragma unroll
    for (int r = 0; r < tile/4; ++r) {
        const int i = start + 4*r;
        rows[r] = i < n ? (selected ? selected[i] : i) : 0;
        float dot[1] = {};
        qk<1>(q+h*dim, cache+rows[r]*kv_stride, d, dot);
        const float score = sum<16>(dot[0]);
        logits[r] = i < n ? score * 0.0625f : -3.402823466e38f;
        mx = fmaxf(mx, logits[r]);
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16, 64));
    mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
    float acc[16] = {}, mass = 0;
#pragma unroll
    for (int r = 0; r < tile/4; ++r) {
        float p = start + 4*r < n ? expf(logits[r] - mx) : 0.f;
        mass += p;
        const float* kv = cache + rows[r]*kv_stride;
#if NE_V8
        p *= kv[v_base+words8+d/8];
#endif
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const V4 v = value4(kv, d+64*j);
#pragma unroll
            for (int z = 0; z < 4; ++z) acc[4*j+z] += p * float(v[z]);
        }
    }
    mass += __shfl_xor(mass, 16, 64);
    mass += __shfl_xor(mass, 32, 64);
    float* dst = partial + (h * tiles + part) * stride;
    if (!lane && tiles > 1) {
        dst[dim] = mx;
        dst[dim+1] = mass;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        float a = acc[i];
        a += __shfl_xor(a, 16, 64);
        a += __shfl_xor(a, 32, 64);
        if (lane < 16) {
            const int c = d + 64*(i/4) + (i & 3);
            if (tiles == 1) out[h*dim+c] = a / mass;
            else dst[c] = a;
        }
    }
}

__global__ void merge(const float* partial, int max_tiles, float* out, int count) {
    const int tiles = count == top ? top/tile : (count + blockIdx.y + tile-1)/tile;
    if (tiles <= 1) return; // attend wrote this row directly
    partial += blockIdx.y * heads * max_tiles * stride;
    out += blockIdx.y * heads * dim;
    __shared__ float scale[64], denom;
    const int t = threadIdx.x, h = blockIdx.x;
    partial += h * tiles * stride;
    if (t < 64) {
        float m = t < tiles ? partial[t*stride+dim] : -3.402823466e38f;
        float mx = m;
#pragma unroll
        for (int i = 32; i; i >>= 1) mx = fmaxf(mx, __shfl_xor(mx, i, 64));
        const float p = expf(m - mx);
        scale[t] = p;
        const float mass = sum<64>(t < tiles ? p * partial[t*stride+dim+1] : 0.f);
        if (!t) denom = mass;
    }
    __syncthreads();
    float a = 0;
    for (int i = 0; i < tiles; ++i) a += scale[i] * partial[i*stride+t];
    out[h*dim+t] = a / denom;
}

#include "dsa_mqa.hpp"
#include "dsa_projection.hpp"

const bool tiled_score = std::getenv("NEMO_DSA_TILE") != nullptr;
const bool striped_radix = std::getenv("NEMO_DSA_RADIX") != nullptr;
} // namespace dsa_detail

struct DSA {
    const void *wq, *wk, *wv, *wo, *wiq, *wik, *wiw;
    const float *qn, *qb, *kn, *kb;
    float *q, *kv, *o, *qin, *iq, *ik, *iw, *cache, *index, *partial;
    unsigned *keys, *hist, *state;
    int* selected;
    float* work;
    static constexpr int work_slots = 32000000;

    explicit DSA(Layer& l) {
        using namespace dsa_detail;
        wq = l.get("attn_q.weight");
        wk = l.get("attn_k.weight");
        wv = l.get("attn_v.weight");
        wo = l.get("attn_output.weight");
        wiq = l.get("idx_wq_b.weight");
        wik = l.get("idx_wk.weight");
        wiw = l.get("idx_weights.weight");
        qn = static_cast<const float*>(l.get("idx_q_norm.weight"));
        qb = static_cast<const float*>(l.get("idx_q_norm.bias"));
        kn = static_cast<const float*>(l.get("idx_k_norm.weight"));
        kb = static_cast<const float*>(l.get("idx_k_norm.bias"));
        q = l.alloc(heads*dim);
        kv = l.alloc(2*dim);
        o = l.alloc(heads*dim);
        qin = l.alloc(3072);
        iq = l.alloc(ih*idim);
        ik = l.alloc(idim);
        iw = l.alloc(ih);
        cache = l.cache(kv_stride);
        index = l.cache(index_stride);
        partial = l.alloc(heads * (top/tile) * stride);
        keys = reinterpret_cast<unsigned*>(l.alloc(l.ctx));
        hist = reinterpret_cast<unsigned*>(l.alloc(256*256));
        state = reinterpret_cast<unsigned*>(l.alloc(2));
        selected = reinterpret_cast<int*>(l.alloc(top));
        work = l.workspace(work_slots);
    }

    template<bool append_only>
    void project_cache(const float* x, int pos, hipStream_t s) {
        using namespace dsa_detail;
        const bool sparse = !append_only && pos >= top;
        if (fuse_projection) {
            if (sparse) norm_query<<<1,256,0,s>>>(x, qn, qb, qin);
            // Give the small MTP cache-only grid a full wave per row.
            constexpr int rows = append_only ? 1 : 2;
            const int count = append_only ? cache_rows : dense_rows + (sparse ? ih*idim + ih : 0);
            project<append_only, rows><<<(count+4*rows-1)/(4*rows),256,0,s>>>(
                wk, wv, wik, wq, wiq, wiw, x, qin, kv, ik, q, iq, iw);
        } else {
            if (!append_only) q8(wq, x, q, width, heads*dim, s);
            q8(wk, x, kv, width, dim, s);
            q8(wv, x, kv+dim, width, dim, s);
            q8(wik, x, ik, width, idim, s);
        }
        constexpr int blocks = append_only ? 5 : store_blocks;
        store<<<blocks,64,0,s>>>(kv, kv+dim, ik, kn, kb, cache + pos*kv_stride,
                                 index + pos*index_stride, q);
        if (sparse && !fuse_projection) {
            norm_query<<<1,256,0,s>>>(x, qn, qb, qin);
            q8(wiq, qin, iq, width, ih*idim, s);
            q8(wiw, x, iw, width, ih, s);
        }
    }

    void append(const float* x, int pos, hipStream_t s) {
        project_cache<true>(x, pos, s);
    }

    void run(const float* x, float* y, int pos, hipStream_t s) {
        using namespace dsa_detail;
        project_cache<false>(x, pos, s);
        const int n = pos + 1;
        if (n > top) select_rows(index, iq, iw, keys, hist, state, selected, n, 1, s);
        const int count = n > top ? top : n;
        const int tiles = (count + tile-1)/tile;
        attend<false><<<dim3(tiles,heads),64,0,s>>>(q, cache, n > top ? selected : nullptr, count, partial, o);
        if (tiles > 1) merge<<<heads,256,0,s>>>(partial, tiles, o, count);
        q8(wo, o, y, heads*dim, 3072, s);
    }

    // One radix/compaction launch sequence for the entire sparse suffix.
    // Each row has its own causal length, threshold and position-stable ties.
    static void select_rows(const float* index, const float* iq, const float* iw,
                            unsigned* keys, unsigned* hist, unsigned* state, int* selected,
                            int first, int rows, hipStream_t s,
                            bool tiled = dsa_detail::tiled_score, bool striped = dsa_detail::striped_radix) {
        using namespace dsa_detail;
        const int last = first + rows - 1;
        const int pitch = (last+31)/32 * 32;
        if (tiled && rows > 1)
            score_tiled<<<dim3((rows+1)/2,pitch/32),64,0,s>>>(index, iq, iw, keys, first, rows);
        else
            score<<<dim3(rows,pitch/32),256,0,s>>>(index, iq, iw, keys, first);
        // Batched rows supply parallelism; fewer blocks cut histogram traffic
        // and the serial sum in choose. Keep the existing scratch upper bound.
        const bool hot = striped && rows > 1 && last >= 65536;
        const int blocks = hot ? 64 : (last >= 65536 ? 256 : (last+255)/256);
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (hot) histogram<8><<<dim3(blocks,rows),256,0,s>>>(keys, first, hist, state, shift, pitch);
            else histogram<1><<<dim3(blocks,rows),256,0,s>>>(keys, first, hist, state, shift, pitch);
            if (rows == 1 && last >= 32768)
                choose_single<<<1,1024,0,s>>>(hist, blocks, state, shift);
            else
                choose<<<rows,256,0,s>>>(hist, blocks, state, shift);
        }
        // Histogram storage is dead and has >=512 words per sparse row.
        const dim3 grid(256,rows);
        compact<false><<<grid,64,0,s>>>(keys, first, state, hist, selected, pitch);
        prefix<<<rows,256,0,s>>>(hist, state);
        compact<true><<<grid,64,0,s>>>(keys, first, state, hist, selected, pitch);
    }

    // Split only partials when possible: at 8-16K all 128 rows can share
    // a selection pass even though their attention partials exceed 32M.
    static void attend_rows(const float* q, const float* cache, const int* ids, float* out,
                            int first, int rows, float* parts, int available, hipStream_t s,
                            int group = dsa_detail::mqa_heads) {
        using namespace dsa_detail;
        const int longest = ids ? top : first+rows-1;
        const int cap = available / (heads * ((longest+tile-1)/tile) * stride);
        if (cap<1) throw std::runtime_error("insufficient DSA workspace");
        for (int r = 0; r < rows; r += cap) {
            const int size = rows-r < cap ? rows-r : cap;
            const int count = ids ? top : first+r;
            const int tiles = ((ids ? top : count+size-1)+tile-1)/tile;
            const float* query = q + r*heads*dim;
            const int* selected = ids ? ids+r*top : nullptr;
            float* dst = out + r*heads*dim;
            if (selected && group == 2)
                attend_mqa<2><<<dim3(heads/2,tiles,size),64,0,s>>>(query, cache, selected, parts);
            else if (selected && group == 4)
                attend_mqa<4><<<dim3(heads/4,tiles,size),64,0,s>>>(query, cache, selected, parts);
            else {
                const dim3 grid = ids ? dim3(heads,tiles,size) : dim3(heads,size,tiles);
                attend<true><<<grid,64,0,s>>>(query, cache, selected, count, parts, dst);
            }
            if (tiles > 1) merge<<<dim3(heads,size),256,0,s>>>(parts, tiles, dst, count);
        }
    }

    void batch(const float* x, float* y, int pos, int n, hipStream_t s) {
        using namespace dsa_detail;
        if (!n) return;
        if (n == 1) return run(x, y, pos, s);
        float* bq = work;
        float* bo = bq + n*heads*dim;
        float* bk = bo + n*heads*dim;
        float* bv = bk + n*dim;
        float* bik = bv + n*dim;
        float* bin = bik + n*idim;
        float* biq = bin + n*3072;
        float* biw = biq + n*ih*idim;
        float* scratch = biw + n*ih;
        q8_batch(wq, x, bq, 3072, heads*dim, n, s);
        q8_batch(wk, x, bk, 3072, dim, n, s);
        q8_batch(wv, x, bv, 3072, dim, n, s);
        q8_batch(wik, x, bik, 3072, idim, n, s);
        store<<<dim3(store_blocks,n),64,0,s>>>(bk, bv, bik, kn, kb, cache + pos*kv_stride,
                                               index + pos*index_stride, bq);

        const int dense = pos >= top ? 0 : (pos+n <= top ? n : top-pos);
        const int available = work_slots - int(scratch-work);
        if (dense) attend_rows(bq, cache, nullptr, bo, pos+1, dense, scratch, available, s);
        if (dense < n) {
            const float* suffix = x + dense*3072;
            norm_query<<<n-dense,256,0,s>>>(suffix, qn, qb, bin);
            q8_batch(wiq, bin, biq, 3072, ih*idim, n-dense, s);
            q8_batch(wiw, suffix, biw, 3072, ih, n-dense, s);

            // Only selected positions survive selection. Reuse scores, histograms
            // and threshold storage for attention partials on the same stream.
            const int last = pos+n;
            const int pitch = (last+31)/32 * 32;
            const int bins = last >= 65536 ? 65536 : (last+255)/256 * 256;
            const int cap = available / (top + pitch + bins + 2);
            if (cap<1) throw std::runtime_error("insufficient DSA workspace");
            for (int r = dense; r < n; r += cap) {
                const int rows = n-r < cap ? n-r : cap;
                int* ids = reinterpret_cast<int*>(scratch);
                float* parts = scratch + rows*top;
                auto* scores = reinterpret_cast<unsigned*>(parts);
                auto* bins_out = scores + rows*pitch;
                select_rows(index, biq + (r-dense)*ih*idim, biw + (r-dense)*ih,
                            scores, bins_out, bins_out + rows*bins, ids, pos+r+1, rows, s);
                attend_rows(bq + r*heads*dim, cache, ids, bo + r*heads*dim,
                            pos+r+1, rows, parts, available - rows*top, s);
            }
        }
        q8_batch(wo, bo, y, heads*dim, 3072, n, s);
    }
};
