#pragma once

// Included inside nemo::gdp_detail (after q8i.hpp and gdp.hpp constants).
//
// Embedded-scale 8-row panel layout for all six GDP input Q8_0 matrices
// (Q:3072, K:9216, V:4608, decay:24, beta:72, gate:1536 -> 18528 rows, in=3072).
//
// Motivation on Vega20 / gfx906:
// - Stock gdp_detail::project reads 6 separate allocations x 3 distant planes
//   (lo, hi, ushort scales separated by 4.5..27 MiB) with 1024 B intra-wave
//   gaps between half-waves, 1159 redundant 12 KiB activation quantizations,
//   an 8-wave barrier before any weight load, and padding CTAs on decay/beta.
// - Packing all 6 matrices into 2316 contiguous 8-row tiles (zero padding,
//   exact same 60,475,392 bytes as GGUF Q8_0) embeds each slab's fp16 scales
//   as a 512 B U2 header right before its eight 1024 B lo/hi weight vectors:
//     * 100% coalesced wave64 loads (512 B dwordx2 scales, 1024 B dwordx4 codes),
//     * sequential single-stream HBM traversal with wave-uniform SGPR slab base,
//     * 1-step-ahead pipelining across rows and across slabs p=0->1->2,
//     * pre-encoded q8i::ActQ8 (3,456 B) produced once in wide_norm/update_norm,
//     * bitwise identical G32 per-32 digits, ascending k=l,l+32,l+64 fmaf, and
//       32-lane XOR (16,8,4,2,1) reduction tree for single-token and any batch n.

constexpr int panel_k = width / 32; // 96
constexpr int panel_rows = channels + heads + steps * heads + nv; // 18528
constexpr int panel_tiles = panel_rows / 8; // 2316
static_assert(panel_k == 96);
static_assert(nq % 8 == 0 && nk % 8 == 0 && (steps * nv) % 8 == 0 &&
              heads % 8 == 0 && (steps * heads) % 8 == 0 && nv % 8 == 0);
static_assert(panel_rows == 18528 && panel_rows % 32 == 0 &&
              panel_tiles == 2316 && panel_tiles % 4 == 0 && panel_tiles % 2 == 0);

using PanelU2 = unsigned __attribute__((ext_vector_type(2)));
using PanelF4 = float __attribute__((ext_vector_type(4)));
static_assert(sizeof(PanelU2) == 8 && alignof(PanelU2) == 8 && sizeof(PanelU2) == 4 * sizeof(__half));
static_assert(sizeof(PanelF4) == 16 && alignof(PanelF4) == 16);

struct alignas(64) PanelSlab {
    PanelU2 dw[64];       // 512 B: lane -> 4 fp16 scales (r=0..3 for half-wave lane>>5)
    q8i::I w[4][2][64];   // 8192 B: [r][0=lo, 1=hi][lane]
};
static_assert(sizeof(PanelSlab) == 8704);

struct alignas(64) PanelTile {
    PanelSlab slab[3];    // p = 0, 1, 2 (k = l, l+32, l+64)
};
static_assert(sizeof(PanelTile) == 26112);
static_assert(size_t(panel_tiles) * sizeof(PanelTile) == size_t(panel_rows) * panel_k * 34);

// Pack one row-major GGUF Q8_0 matrix (rows x 3072, 34 B/block) into PanelTiles.
inline void pack_q8_matrix(const void* raw, size_t bytes, int rows, PanelTile* dst) {
    if (rows <= 0 || rows % 8 || bytes != size_t(rows) * panel_k * 34)
        throw std::runtime_error("invalid GDP Q8 matrix extent for panel");
    const auto* src = static_cast<const unsigned char*>(raw);
    const int tiles = rows / 8;
    for (int t = 0; t < tiles; ++t) {
        const int row_base = t * 8;
        for (int p = 0; p < 3; ++p) {
            PanelSlab& slab = dst[t].slab[p];
            const int k_base = p * 32;
            for (int half = 0; half < 2; ++half) {
                for (int l = 0; l < 32; ++l) {
                    const int lane = half * 32 + l;
                    const int k = k_base + l;
                    unsigned char d_bytes[8];
                    for (int r = 0; r < 4; ++r) {
                        const int row = row_base + half * 4 + r;
                        const unsigned char* blk = src + (size_t(row) * panel_k + k) * 34;
                        std::memcpy(d_bytes + 2 * r, blk, 2);
                        std::memcpy(&slab.w[r][0][lane], blk + 2, 16);
                        std::memcpy(&slab.w[r][1][lane], blk + 18, 16);
                    }
                    std::memcpy(&slab.dw[lane], d_bytes, 8);
                }
            }
        }
    }
}

// Pack all 6 raw GGUF Q8_0 GDP input matrices into one contiguous 2316-tile panel.
inline std::vector<PanelTile> pack_gdp_panel(const std::array<const void*, 6>& raws,
                                             const std::array<size_t, 6>& bytes) {
    constexpr std::array<int, 6> rows = {nq, nk, steps * nv, heads, steps * heads, nv};
    std::vector<PanelTile> out(panel_tiles);
    int tile_off = 0;
    for (int m = 0; m < 6; ++m) {
        pack_q8_matrix(raws[m], bytes[m], rows[m], out.data() + tile_off);
        tile_off += rows[m] / 8;
    }
    if (tile_off != panel_tiles) throw std::runtime_error("GDP panel tile count mismatch");
    return out;
}

template<bool NT>
__device__ __forceinline__ q8i::I panel_load_w(const q8i::I* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}

template<bool NT>
__device__ __forceinline__ PanelU2 panel_load_d(const PanelU2* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}

__device__ __forceinline__ float panel_lo_half(unsigned u) {
    const unsigned short s = static_cast<unsigned short>(u & 0xffffu);
    __half h;
    __builtin_memcpy(&h, &s, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ float panel_hi_half(unsigned u) {
    const unsigned short s = static_cast<unsigned short>(u >> 16);
    __half h;
    __builtin_memcpy(&h, &s, sizeof(h));
    return __half2float(h);
}

// Exact 32-lane XOR (16, 8, 4, 2, 1) reduction at lane 0 of each 32-lane half-wave.
// Outer loop over reduction distance hides swizzle/DPP latency across 4 rows.
__device__ __forceinline__ void reduce32_x4(float (&z)[4]) {
#if defined(__gfx906__)
#pragma unroll
    for (int r = 0; r < 4; ++r)
        z[r] += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(z[r]), (16 << 10) | 31));
#pragma unroll
    for (int r = 0; r < 4; ++r)
        z[r] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z[r]), 0x128, 15, 15, false));
#pragma unroll
    for (int r = 0; r < 4; ++r)
        z[r] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z[r]), 0x104, 15, 15, false));
#pragma unroll
    for (int r = 0; r < 4; ++r)
        z[r] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z[r]), 0x4e, 15, 15, false));
#pragma unroll
    for (int r = 0; r < 4; ++r)
        z[r] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z[r]), 0xb1, 15, 15, false));
#else
#pragma unroll
    for (int d = 16; d; d >>= 1) {
#pragma unroll
        for (int r = 0; r < 4; ++r) z[r] += __shfl_xor(z[r], d, 64);
    }
#endif
}

// Standalone 1-CTA encoder into q8i::ActQ8 (fallback when GDP::run is called without fused norm).
__global__ void __launch_bounds__(256)
encode_act_q8(const q8i::F* __restrict__ x, q8i::ActQ8* __restrict__ act) {
    const int tid = threadIdx.x;
    auto* a0_u = reinterpret_cast<unsigned*>(act->a);
    auto* a1_u = reinterpret_cast<unsigned*>(act->a + panel_k);
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const int idx = tid + 256 * h;
        unsigned q;
        float sv;
        q8i::digits(x[idx], q, sv);
        const int blk = idx >> 3;
        const int word = idx & 7;
        if (word < 4) a0_u[blk * 4 + word] = q;
        else a1_u[blk * 4 + (word - 4)] = q;
        if (!word) act->sc[blk] = sv;
    }
}

// Pipelined 1-step-ahead tile dot product reading activation from 0-conflict LDS s_act.
// Keep p unrolled=1 so slabs p and p+1 do not overlap a0/a1/da live ranges (bounds VGPRs).
template<bool NT>
__device__ __forceinline__ void panel_tile_compute(
        const PanelTile* __restrict__ tile,
        const q8i::ActQ8& s_act,
        PanelU2 dw, q8i::I cur_lo, q8i::I cur_hi,
        int lane, float (&z)[4]) {
    using q8i::I;
    const int l = lane & 31;
    z[0] = z[1] = z[2] = z[3] = 0.f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k = l + 32 * p;
        const I a0 = s_act.a[k];
        const I a1 = s_act.a[panel_k + k];
        const float da = s_act.sc[k];
        const PanelSlab* __restrict__ sp = &tile->slab[p];

        I nxt_lo = panel_load_w<NT>(&sp->w[1][0][lane]);
        I nxt_hi = panel_load_w<NT>(&sp->w[1][1][lane]);
        __builtin_amdgcn_sched_barrier(0);
        z[0] = q8i::update(cur_lo, cur_hi, panel_lo_half(dw[0]), a0, a1, da, z[0]);

        cur_lo = panel_load_w<NT>(&sp->w[2][0][lane]);
        cur_hi = panel_load_w<NT>(&sp->w[2][1][lane]);
        __builtin_amdgcn_sched_barrier(0);
        z[1] = q8i::update(nxt_lo, nxt_hi, panel_hi_half(dw[0]), a0, a1, da, z[1]);

        nxt_lo = panel_load_w<NT>(&sp->w[3][0][lane]);
        nxt_hi = panel_load_w<NT>(&sp->w[3][1][lane]);
        __builtin_amdgcn_sched_barrier(0);
        z[2] = q8i::update(cur_lo, cur_hi, panel_lo_half(dw[1]), a0, a1, da, z[2]);

        const float d3 = panel_hi_half(dw[1]);
        if (p < 2) {
            const PanelSlab* __restrict__ sn = &tile->slab[p + 1];
            dw = panel_load_d<NT>(&sn->dw[lane]);
            cur_lo = panel_load_w<NT>(&sn->w[0][0][lane]);
            cur_hi = panel_load_w<NT>(&sn->w[0][1][lane]);
        }
        __builtin_amdgcn_sched_barrier(0);
        z[3] = q8i::update(nxt_lo, nxt_hi, d3, a0, a1, da, z[3]);
    }
    reduce32_x4(z);
}

// Primary single-token engine kernel: 579 CTAs x 256 threads (4 waves, 8 rows/wave).
// Overlaps the 1-load/thread ActQ8->LDS copy with slab 0 weight prefetch.
template<bool NT = false>
__global__ void __launch_bounds__(256)
project_panel_pre(const PanelTile* __restrict__ tiles,
                  const q8i::ActQ8* __restrict__ act,
                  float* __restrict__ out) {
    using q8i::I;
    __shared__ q8i::ActQ8 s_act;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int tile_idx = __builtin_amdgcn_readfirstlane(int(blockIdx.x) * 4 + (tid >> 6));
    const PanelTile* __restrict__ tile = tiles + tile_idx;

    I act_chunk = {};
    if (tid < 192) act_chunk = act->a[tid];
    else if (tid < 216) __builtin_memcpy(&act_chunk, act->sc + (tid - 192) * 4, 16);

    const PanelSlab* __restrict__ s0 = &tile->slab[0];
    PanelU2 dw = panel_load_d<NT>(&s0->dw[lane]);
    I cur_lo = panel_load_w<NT>(&s0->w[0][0][lane]);
    I cur_hi = panel_load_w<NT>(&s0->w[0][1][lane]);
    __builtin_amdgcn_sched_barrier(0);

    if (tid < 192) s_act.a[tid] = act_chunk;
    else if (tid < 216) __builtin_memcpy(s_act.sc + (tid - 192) * 4, &act_chunk, 16);
    __syncthreads();

    float z[4];
    panel_tile_compute<NT>(tile, s_act, dw, cur_lo, cur_hi, lane, z);
    if (!(lane & 31)) {
        const int base_row = tile_idx * 8 + (lane >> 5) * 4;
        *reinterpret_cast<PanelF4*>(out + base_row) = PanelF4{z[0], z[1], z[2], z[3]};
    }
}

// Focused probe ablation: direct L1 ActQ8 reads (0 LDS, 0 barrier) + NT weight loads.
template<bool NT = true>
__global__ void __launch_bounds__(256)
project_panel_pre_l1(const PanelTile* __restrict__ tiles,
                     const q8i::ActQ8* __restrict__ act,
                     float* __restrict__ out) {
    using q8i::I;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int l = lane & 31;
    const int tile_idx = __builtin_amdgcn_readfirstlane(int(blockIdx.x) * 4 + (tid >> 6));
    const PanelTile* __restrict__ tile = tiles + tile_idx;

    const PanelSlab* __restrict__ s0 = &tile->slab[0];
    PanelU2 dw = panel_load_d<NT>(&s0->dw[lane]);
    I cur_lo = panel_load_w<NT>(&s0->w[0][0][lane]);
    I cur_hi = panel_load_w<NT>(&s0->w[0][1][lane]);
    float z[4] = {};
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k = l + 32 * p;
        const I a0 = act->a[k];
        const I a1 = act->a[panel_k + k];
        const float da = act->sc[k];
        const PanelSlab* __restrict__ sp = &tile->slab[p];

        I nxt_lo = panel_load_w<NT>(&sp->w[1][0][lane]);
        I nxt_hi = panel_load_w<NT>(&sp->w[1][1][lane]);
        __builtin_amdgcn_sched_barrier(0);
        z[0] = q8i::update(cur_lo, cur_hi, panel_lo_half(dw[0]), a0, a1, da, z[0]);

        cur_lo = panel_load_w<NT>(&sp->w[2][0][lane]);
        cur_hi = panel_load_w<NT>(&sp->w[2][1][lane]);
        __builtin_amdgcn_sched_barrier(0);
        z[1] = q8i::update(nxt_lo, nxt_hi, panel_hi_half(dw[0]), a0, a1, da, z[1]);

        nxt_lo = panel_load_w<NT>(&sp->w[3][0][lane]);
        nxt_hi = panel_load_w<NT>(&sp->w[3][1][lane]);
        __builtin_amdgcn_sched_barrier(0);
        z[2] = q8i::update(cur_lo, cur_hi, panel_lo_half(dw[1]), a0, a1, da, z[2]);

        const float d3 = panel_hi_half(dw[1]);
        if (p < 2) {
            const PanelSlab* __restrict__ sn = &tile->slab[p + 1];
            dw = panel_load_d<NT>(&sn->dw[lane]);
            cur_lo = panel_load_w<NT>(&sn->w[0][0][lane]);
            cur_hi = panel_load_w<NT>(&sn->w[0][1][lane]);
        }
        __builtin_amdgcn_sched_barrier(0);
        z[3] = q8i::update(nxt_lo, nxt_hi, d3, a0, a1, da, z[3]);
    }
    reduce32_x4(z);
    if (!l) {
        const int base_row = tile_idx * 8 + (lane >> 5) * 4;
        *reinterpret_cast<PanelF4*>(out + base_row) = PanelF4{z[0], z[1], z[2], z[3]};
    }
}

// Focused probe ablation: PanelTile with in-kernel digits() (isolates layout vs norm fusion).
template<bool NT = false>
__global__ void __launch_bounds__(256)
project_panel_inline(const PanelTile* __restrict__ tiles,
                     const q8i::F* __restrict__ x,
                     float* __restrict__ out) {
    using q8i::I;
    using q8i::F;
    __shared__ q8i::ActQ8 s_act;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int tile_idx = __builtin_amdgcn_readfirstlane(int(blockIdx.x) * 4 + (tid >> 6));
    const PanelTile* __restrict__ tile = tiles + tile_idx;

    F xv[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) xv[h] = x[tid + 256 * h];
    const PanelSlab* __restrict__ s0 = &tile->slab[0];
    PanelU2 dw = panel_load_d<NT>(&s0->dw[lane]);
    I cur_lo = panel_load_w<NT>(&s0->w[0][0][lane]);
    I cur_hi = panel_load_w<NT>(&s0->w[0][1][lane]);
    __builtin_amdgcn_sched_barrier(0);

    auto* a0_u = reinterpret_cast<unsigned*>(s_act.a);
    auto* a1_u = reinterpret_cast<unsigned*>(s_act.a + panel_k);
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const int idx = tid + 256 * h;
        unsigned q;
        float sv;
        q8i::digits(xv[h], q, sv);
        const int blk = idx >> 3;
        const int word = idx & 7;
        if (word < 4) a0_u[blk * 4 + word] = q;
        else a1_u[blk * 4 + (word - 4)] = q;
        if (!word) s_act.sc[blk] = sv;
    }
    __syncthreads();

    float z[4];
    panel_tile_compute<NT>(tile, s_act, dw, cur_lo, cur_hi, lane, z);
    if (!(lane & 31)) {
        const int base_row = tile_idx * 8 + (lane >> 5) * 4;
        *reinterpret_cast<PanelF4*>(out + base_row) = PanelF4{z[0], z[1], z[2], z[3]};
    }
}

// Focused probe ablation: 2 tiles/wave (290 CTAs x 256 threads, 64 rows/CTA).
template<bool NT = false>
__global__ void __launch_bounds__(256)
project_panel_pre_w2(const PanelTile* __restrict__ tiles,
                     const q8i::ActQ8* __restrict__ act,
                     float* __restrict__ out) {
    using q8i::I;
    __shared__ q8i::ActQ8 s_act;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int t0 = __builtin_amdgcn_readfirstlane(int(blockIdx.x) * 8 + (tid >> 6));
    const int t1 = t0 + 4;

    I act_chunk = {};
    if (tid < 192) act_chunk = act->a[tid];
    else if (tid < 216) __builtin_memcpy(&act_chunk, act->sc + (tid - 192) * 4, 16);

    const PanelTile* __restrict__ tile0 = tiles + t0;
    const PanelSlab* __restrict__ s0 = &tile0->slab[0];
    PanelU2 dw = panel_load_d<NT>(&s0->dw[lane]);
    I cur_lo = panel_load_w<NT>(&s0->w[0][0][lane]);
    I cur_hi = panel_load_w<NT>(&s0->w[0][1][lane]);
    __builtin_amdgcn_sched_barrier(0);

    if (tid < 192) s_act.a[tid] = act_chunk;
    else if (tid < 216) __builtin_memcpy(s_act.sc + (tid - 192) * 4, &act_chunk, 16);
    __syncthreads();

    float z[4];
    panel_tile_compute<NT>(tile0, s_act, dw, cur_lo, cur_hi, lane, z);
    if (!(lane & 31)) *reinterpret_cast<PanelF4*>(out + t0 * 8 + (lane >> 5) * 4) = PanelF4{z[0], z[1], z[2], z[3]};

    if (t1 < panel_tiles) {
        const PanelTile* __restrict__ tile1 = tiles + t1;
        const PanelSlab* __restrict__ u0 = &tile1->slab[0];
        dw = panel_load_d<NT>(&u0->dw[lane]);
        cur_lo = panel_load_w<NT>(&u0->w[0][0][lane]);
        cur_hi = panel_load_w<NT>(&u0->w[0][1][lane]);
        panel_tile_compute<NT>(tile1, s_act, dw, cur_lo, cur_hi, lane, z);
        if (!(lane & 31)) *reinterpret_cast<PanelF4*>(out + t1 * 8 + (lane >> 5) * 4) = PanelF4{z[0], z[1], z[2], z[3]};
    }
}

inline void launch_panel_pre(const PanelTile* tiles, const q8i::ActQ8* act, float* out, hipStream_t s) {
    project_panel_pre<false><<<panel_tiles / 4, 256, 0, s>>>(tiles, act, out);
}

// Scatter one output element into GDP::batch's matrix-major output planes.
__device__ __forceinline__ void store_batch_row(
        int row, int t, int total_n, float val,
        float* __restrict__ raw, float* __restrict__ d,
        float* __restrict__ b, float* __restrict__ g) {
    if (row < nq) {
        raw[size_t(t) * nq + row] = val;
    } else if (row < nq + nk) {
        raw[size_t(total_n) * nq + size_t(t) * nk + (row - nq)] = val;
    } else if (row < channels) {
        raw[size_t(total_n) * (nq + nk) + size_t(t) * (steps * nv) + (row - nq - nk)] = val;
    } else if (row < channels + heads) {
        d[size_t(t) * heads + (row - channels)] = val;
    } else if (row < channels + heads + steps * heads) {
        b[size_t(t) * (steps * heads) + (row - channels - heads)] = val;
    } else {
        g[size_t(t) * nv + (row - channels - heads - steps * heads)] = val;
    }
}

// Unified multi-token kernel on PanelTile for T in {1, 2, 4, 8, 16}.
// 1 PanelTile (8 rows) per 256-thread CTA (1 row per 32-lane half-wave):
// keeps sum[T] <= 16 VGPRs + 1 weight pair (8 VGPRs) -> zero scratch spills
// across all T, exact G32 ascending k order and XOR (16, 8, 4, 2, 1) scatter.
template<int T, bool Full>
__global__ void __launch_bounds__(256)
batch_panel(const PanelTile* __restrict__ tiles, const q8i::I* __restrict__ a,
            float* __restrict__ raw, float* __restrict__ d,
            float* __restrict__ b, float* __restrict__ g,
            int token_offset, int chunk_n, int total_n) {
    using q8i::I;
    constexpr int G = 32, N = 256, H = T * G, step = G / T;
    static_assert(T == 1 || T == 2 || T == 4 || T == 8 || T == 16);
    __shared__ I xx[2][H];
    __shared__ float sc[H];
    const int tid = threadIdx.x;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int l = lane & 31;
    const int tile_idx = int(blockIdx.x);
    const int ft = int(blockIdx.y) * T;
    const int Z = chunk_n * panel_k;
    const float* a_sc = reinterpret_cast<const float*>(a + 2 * Z);
    const PanelTile* __restrict__ tile = tiles + tile_idx;

    float sum[T] = {};
#pragma unroll 1
    for (int p = 0; p < 3; ++p) {
        const PanelSlab* __restrict__ sp = &tile->slab[p];
        const unsigned dw_word = sp->dw[lane][w >> 1];
        const float dw = (w & 1) ? panel_hi_half(dw_word) : panel_lo_half(dw_word);
        const I u = sp->w[w][0][lane];
        const I v = sp->w[w][1][lane];
#pragma unroll
        for (int j = 0; j < (H + N - 1) / N; ++j) {
            const int i = tid + j * N;
            if (H >= N || i < H) {
                const int t = ft + (i >> 5);
                const int tok = (Full || t < chunk_n) ? t : ft;
                const int k = tok * panel_k + p * 32 + (i & 31);
                xx[0][i] = a[2 * k];
                xx[1][i] = a[2 * k + 1];
                sc[i] = a_sc[k];
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int i = t * G + l;
            sum[t] = q8i::update(u, v, dw, xx[0][i], xx[1][i], sc[i], sum[t]);
            if constexpr (T >= 4) {
                if (t + 1 < T) __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }
    const float val = q8i::scatter<G, T>(sum, l);
    const int t_local = ft + l / step;
    if (!(l % step) && (Full || t_local < chunk_n)) {
        const int row = tile_idx * 8 + (lane >> 5) * 4 + w;
        store_batch_row(row, token_offset + t_local, total_n, val, raw, d, b, g);
    }
}

// Unified multi-token GDP input projection on PanelTile for any n >= 1.
inline void launch_panel_batch(const PanelTile* tiles, const float* x,
                               float* raw, float* d, float* b, float* g,
                               int n, hipStream_t s) {
    if (n <= 0) return;
    unsigned* a = q8i::workspace(s);
    for (int off = 0; off < n; off += tile_rows) {
        const int m = std::min(tile_rows, n - off);
        q8i::encode<<<(m * panel_k + 15) / 16, 128, 0, s>>>(
            reinterpret_cast<const q8i::F*>(x + size_t(off) * width), a, m * panel_k);
        const auto* a_vec = reinterpret_cast<const q8i::I*>(a);
        if (m >= 9) {
            const dim3 grid(panel_tiles, (m + 15) / 16);
            if (m % 16 == 0)
                batch_panel<16, true><<<grid, 256, 0, s>>>(tiles, a_vec, raw, d, b, g, off, m, n);
            else
                batch_panel<16, false><<<grid, 256, 0, s>>>(tiles, a_vec, raw, d, b, g, off, m, n);
        } else if (m > 4) {
            batch_panel<8, false><<<dim3(panel_tiles, 1), 256, 0, s>>>(tiles, a_vec, raw, d, b, g, off, m, n);
        } else if (m > 2) {
            batch_panel<4, false><<<dim3(panel_tiles, 1), 256, 0, s>>>(tiles, a_vec, raw, d, b, g, off, m, n);
        } else if (m == 2) {
            batch_panel<2, true><<<dim3(panel_tiles, 1), 256, 0, s>>>(tiles, a_vec, raw, d, b, g, off, m, n);
        } else {
            batch_panel<1, true><<<dim3(panel_tiles, 1), 256, 0, s>>>(tiles, a_vec, raw, d, b, g, off, m, n);
        }
    }
}
