#pragma once

// Included inside nemo::moe_detail after mx_single. MI50 uses Up row
// deltas and Down masks. Both retain GGUF payload order. Stock keeps
// byte exponents; no dispatch repacks weights on the request path.
// raw == nullptr: 16-byte payloads, then one exponent byte per block.
// Down: then 64 bytes per wave; raw holds whole-wave escapes. Up: raw points to row pairs.
struct MxBank {
    const void* data = nullptr;
    const unsigned char* raw = nullptr;
    unsigned bias = 0;
    void *extra=nullptr;
    bool tiled = false;
    MxBank() = default;
    MxBank(const void* p) : data(p) {}
    MxBank(const void* p, const unsigned char* r, unsigned b, bool t = false)
        : data(p), raw(r), bias(b), tiled(t) {}
};

constexpr int bank_groups = bank_blocks / 64;
template<bool Up> constexpr size_t plane_bytes = 16*size_t(bank_blocks) +
    (Up ? size_t(bank_blocks/24)*8 : size_t(bank_groups)*16);
static_assert(sizeof(Words) == 16);
static_assert(mx_planes::Shape<true>::rows == hidden && mx_planes::Shape<true>::blocks == latent/32);
static_assert(mx_planes::Shape<false>::rows == latent && mx_planes::Shape<false>::blocks == hidden/32);

// Two groups {lo0, hi0, lo1, hi1}; a wave needs `steps` consecutive pairs.
using PlanePair = unsigned long long __attribute__((ext_vector_type(4)));
template<bool Up> struct WavePlanes { PlanePair pair[mx_planes::Shape<Up>::steps]; };

// Data that no kernel of this dispatch writes, at a wave-uniform address.
// The constant address space selects a scalar load.
template<class T> __device__ __forceinline__ T uniform_load(const T* p) {
    return *(const T __attribute__((address_space(4)))*)p;
}

template<bool Up>
__device__ __forceinline__ WavePlanes<Up> wave_planes(const Words* bank, int wave) {
    constexpr int steps = mx_planes::Shape<Up>::steps;
    const auto* p = reinterpret_cast<const PlanePair*>(bank + bank_blocks) + wave*steps;
    WavePlanes<Up> out;
#pragma unroll
    for (int i = 0; i < steps; ++i) out.pair[i] = uniform_load(p + i);
    return out;
}

// Each Up output row in H5 spans <=4 consecutive positive E8M0 values,
// including the very small outliers in early banks. Pack 24 two-bit deltas
// and the FP32 base exponent into two words. One wave consumes 16 rows;
// each group of eight lanes reads the same pair (128 unique bytes/wave).
template<> struct WavePlanes<true> { Words rows; };
template<>
__device__ __forceinline__ WavePlanes<true> wave_planes<true>(const Words* bank, int wave) {
    return {bank[bank_blocks + wave*8 + (threadIdx.x%64)/8]};
}

__global__ void pack_up_rows(const unsigned char* e, Words* pairs, unsigned* tally) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Words out{};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const auto* src = e + 24*(2*i+r);
        mx_planes::UpRow row{};
        if (!mx_planes::pack_row(src, row)) atomicAdd(tally+2,1u);
        out[2*r] = row.a; out[2*r+1] = row.b;
    }
    pairs[i] = out;
}

// (base + lo + 2*hi) << 23 in three VALU instructions, as many as the raw
// byte needs. Bit patterns of 2.0 and 4.0 differ by 1 << 23, those of 1.0 and
// 4.0 by 2 << 23: both selects use inline constants and the SGPR bias removes
// their sum of offsets, 0x7f800000.
__device__ __forceinline__ float plane_scale(unsigned long long lo, unsigned long long hi, unsigned bias) {
    unsigned a, b;
    asm("v_cndmask_b32_e64 %0, 2.0, 4.0, %1" : "=v"(a) : "s"(lo));
    asm("v_cndmask_b32_e64 %0, 1.0, 4.0, %1" : "=v"(b) : "s"(hi));
    return __uint_as_float(a + b + bias);
}
__device__ __forceinline__ float byte_scale(unsigned e) {
    return __uint_as_float(e ? e << 23 : 0x00400000u);
}

// A Down wave consumes four groups of 64 scales. Escape the whole wave,
// including marker collisions. Its four bytes per lane are one coalesced
// read, not four dependent scalar branches. Ordinary waves test one word.
using mx_planes::marker;
constexpr int down_waves = bank_blocks/256, pages = down_waves/256;
static_assert(down_waves == experts*mx_planes::Shape<false>::waves && pages*256==down_waves);
struct MaskStats { unsigned base=0, escapes=0; };

__global__ void pack_masks(const unsigned char* e, PlanePair* out, unsigned base) {
    const int lane = threadIdx.x % 64, w = blockIdx.x*4 + threadIdx.x/64;
    PlanePair masks[2];
    unsigned over = 0;
#pragma unroll
    for (int j=0; j<4; ++j) {
        unsigned v = unsigned(e[256*w+64*j+lane])-base;
        over |= v;
        masks[j/2][(j%2)*2] = __ballot(v&1);
        masks[j/2][(j%2)*2+1] = __ballot(v&2);
    }
    const bool escape = __ballot(over>3) || unsigned(masks[0][0])==marker;
    if (!lane) {
        if (escape) masks[0][0] = marker;
        out[2*w] = masks[0];
        out[2*w+1] = masks[1];
    }
}

// Deterministic escape slots in physical wave order. Only page counts
// travel through the host (768 words per Down bank, rather than 48 MiB).
__global__ void rank_masks(PlanePair* masks, unsigned* counts) {
    const int t=threadIdx.x, l=t%64, w=blockIdx.x*256+t;
    const bool escape = unsigned(masks[2*w][0])==marker;
    const auto bits = __ballot(escape);
    __shared__ unsigned n[4];
    if (!l) n[t/64]=__popcll(bits);
    __syncthreads();
    if (!t) counts[blockIdx.x]=n[0]+n[1]+n[2]+n[3];
    if (escape) {
        unsigned slot = __popcll(bits & ((1ull<<l)-1));
        for (int i=0;i<t/64;++i) slot+=n[i];
        masks[2*w][0] = marker | (static_cast<unsigned long long>(slot)<<32);
    }
}

__global__ void scatter_masks(const unsigned char* e, PlanePair* masks, const unsigned* offsets,
                              unsigned* raw) {
    const int lane = threadIdx.x%64, w=blockIdx.x*4+threadIdx.x/64;
    // Lane zero alone reads and rewrites this header. Broadcast to the wave.
    unsigned a=0, b=0;
    if (!lane) {
        const auto m=masks[2*w][0];
        a=unsigned(m); b=unsigned(m>>32);
    }
    if (__builtin_amdgcn_readfirstlane(a)!=marker) return;
    unsigned slot = offsets[w/256]+__builtin_amdgcn_readfirstlane(b);
    unsigned word=0;
#pragma unroll
    for (int j=0;j<4;++j) word|=unsigned(e[256*w+64*j+lane])<<(j*8);
    raw[slot*64+lane]=word;
    if (!lane) masks[2*w][0]=marker | (static_cast<unsigned long long>(slot)<<32);
}

template<bool Up>
__device__ __forceinline__ void wave_scales(const WavePlanes<Up>& planes, const unsigned char* raw, int k,
                                            unsigned bias, float (&scale)[mx_planes::Shape<Up>::steps][2]) {
    static_assert(!Up);
    const auto tag=planes.pair[0][0];
    if (__builtin_expect(unsigned(tag)==marker,0)) {
        const unsigned word=reinterpret_cast<const unsigned*>(raw)[unsigned(tag>>32)*64+k];
#pragma unroll
        for (int r=0;r<2;++r)
#pragma unroll
            for (int j=0;j<2;++j) scale[j][r]=byte_scale((word>>(16*r+8*j))&255u);
    } else {
#pragma unroll
        for (int r=0;r<2;++r)
#pragma unroll
            for (int j=0;j<2;++j)
                scale[j][r]=plane_scale(planes.pair[r][2*j],planes.pair[r][2*j+1],bias);
    }
}

template<>
__device__ __forceinline__ void wave_scales<true>(const WavePlanes<true>& p, const unsigned char*, int k,
                                                  unsigned, float (&scale)[3][2]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const unsigned a = p.rows[2*r], b = p.rows[2*r+1], base = b & 0x7f800000u;
        const unsigned lane = k%8;
        scale[0][r] = __uint_as_float(base + (((a >> (4*lane)) & 3u) << 23));
        scale[1][r] = __uint_as_float(base + (((a >> (4*lane+2)) & 3u) << 23));
        scale[2][r] = __uint_as_float(base + (((b >> (2*lane)) & 3u) << 23));
    }
}

// tally: code mismatches, blocks compared, scale mismatches, blocks compared.
// Staged GGUF bytes against the stored payload and the exponent copy.
__global__ void check_codes(const unsigned char* src, const Words* payload, const unsigned char* exponents,
                            unsigned* tally) {
    const int t = threadIdx.x, size = blockDim.x, i = blockIdx.x * size + t;
    Words a;
    __builtin_memcpy(&a, src+17*i+1, 16);
    const Words b = payload[i];
    if ((a[0]^b[0]) | (a[1]^b[1]) | (a[2]^b[2]) | (a[3]^b[3]) | unsigned(src[17*i]^exponents[i]))
        atomicAdd(tally, 1u);
    if (!t) atomicAdd(tally+1, unsigned(size));
}

// Every block scale through the loads, masks and lane geometry of the
// projection kernels. Distinct E8M0 codes have distinct scale bits.
template<bool Up>
__global__ void check_scales(const Words* bank, const unsigned char* raw, const unsigned char* exponents,
                             unsigned* tally, unsigned bias) {
    using S = mx_planes::Shape<Up>;
    const int k = threadIdx.x, wave = blockIdx.x;
    float scale[S::steps][2];
    wave_scales<Up>(wave_planes<Up>(bank, wave), raw, k, bias, scale);
    const int base = (wave*S::wave_rows + 2*(k/S::lanes))*S::blocks + k%S::lanes;
    unsigned bad = 0;
#pragma unroll
    for (int j = 0; j < S::steps; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            // 0 encodes 2^-127. 255 is reserved, even on the raw escape path.
            const unsigned e = exponents[base + j*S::lanes + r*S::blocks];
            bad += e == 255 || __float_as_uint(scale[j][r]) != __float_as_uint(byte_scale(e));
        }
    if (bad) atomicAdd(tally+2, bad);
    if (!k) atomicAdd(tally+3, unsigned(64*S::groups));
}

// Encode the exponents behind an already stored payload, upload and check.
// reserve(bytes) returns device memory which outlives the bank.
template<bool Up, class Reserve>
MxBank attach_planes(Words* words, const unsigned char* exponents, unsigned* tally,
                     MaskStats& image, Reserve reserve) {
    unsigned bias = 0;
    unsigned char* raw;
    if constexpr (Up) {
        static_assert(bank_blocks % (48*256) == 0);
        raw = reinterpret_cast<unsigned char*>(words + bank_blocks);
        pack_up_rows<<<bank_blocks/(48*256),256>>>(exponents, words + bank_blocks, tally);
        HIP_OK(hipGetLastError());
    } else {
        auto* masks = reinterpret_cast<PlanePair*>(words + bank_blocks);
        auto* counts = tally+4;
        pack_masks<<<down_waves/4,256>>>(exponents,masks,image.base);
        HIP_OK(hipGetLastError());
        rank_masks<<<pages,256>>>(masks,counts);
        HIP_OK(hipGetLastError());
        unsigned offsets[pages];
        HIP_OK(hipMemcpy(offsets,counts,sizeof(offsets),hipMemcpyDeviceToHost));
        for (auto& n:offsets) {
            if (n>256) throw std::runtime_error("invalid MX mask page");
            image.escapes+=std::exchange(n,image.escapes);
        }
        raw = static_cast<unsigned char*>(reserve(std::max<size_t>(image.escapes*256,64)));
        HIP_OK(hipMemcpy(counts,offsets,sizeof(offsets),hipMemcpyHostToDevice));
        scatter_masks<<<down_waves/4,256>>>(exponents,masks,counts,reinterpret_cast<unsigned*>(raw));
        HIP_OK(hipGetLastError());
        bias = mx_planes::scale_bias(image.base);
    }
    check_scales<Up><<<bank_groups/mx_planes::Shape<Up>::groups, 64>>>(words, raw, exponents, tally, bias);
    HIP_OK(hipGetLastError());
    return MxBank(words, raw, bias);
}

// GGUF rows are staged through the idle batch workspace, so the full 17-byte
// bank is never allocated. Throws unless the stored bank reproduces it.
template<bool Up>
MxBank load_planes(Layer& l, const char* name) {
    const auto key = l.prefix + name;
    if (l.model.bytes(key) != size_t(bank_blocks)*17) throw std::runtime_error("invalid MXFP4 bank size");
    constexpr int chunk = bank_blocks / 16;
    constexpr size_t used = size_t(bank_blocks) + 17*size_t(chunk);
    static_assert(bank_blocks % chunk == 0 && chunk % 256 == 0 && used % 4 == 0);
    static_assert(used/4 + 4 + pages <= scratch_words);
    auto* exponents = reinterpret_cast<unsigned char*>(l.workspace(used/4 + 4 + pages));
    auto* staged = exponents + bank_blocks;
    auto* tally = reinterpret_cast<unsigned*>(exponents + used);
    HIP_OK(hipMemset(tally, 0, 4*sizeof(unsigned)));
    size_t before=0, after=0, total;
    const bool report = std::getenv("NEMO_CHAIN_TIMES");
    if (report) HIP_OK(hipMemGetInfo(&before, &total));
    auto* words = static_cast<Words*>(l.reserve(plane_bytes<Up>));
    const auto* src = static_cast<const unsigned char*>(l.model.data(key));
    for (int i = 0; i < bank_blocks; i += chunk) {
        HIP_OK(hipMemcpy(staged, src + 17*size_t(i), 17*size_t(chunk), hipMemcpyHostToDevice));
        split_mx<<<chunk/256, 256>>>(staged, words+i, exponents+i);
        check_codes<<<chunk/256, 256>>>(staged, words+i, exponents+i, tally);
        HIP_OK(hipGetLastError());
    }
    MaskStats image{Up ? 0u : (l.prefix=="mtp." ? 120u : 119u)};
    const MxBank bank = attach_planes<Up>(words, exponents, tally, image, [&](size_t n) { return l.reserve(n); });
    unsigned sum[4];
    HIP_OK(hipMemcpy(sum, tally, sizeof(sum), hipMemcpyDeviceToHost));
    if (report) {
        HIP_OK(hipMemGetInfo(&after, &total));
        const size_t raw_bytes = Up ? 0 : std::max<size_t>(image.escapes*256, 64);
        std::ostringstream line;
        line << (Up ? "mx_row " : "mx_mask ") << key << " base=" << (Up ? 0 : image.base) << " groups=" << bank_groups
             << " raw=" << image.escapes*4 << " bytes=" << plane_bytes<Up> + raw_bytes
             << " saved=" << (int64_t(bank_blocks)*17 - int64_t(plane_bytes<Up> + raw_bytes))
             << " hbm_delta=" << before - after
             << " codes=" << sum[1] << " bad=" << sum[0] << " scales=" << sum[3] << " bad=" << sum[2] << '\n';
        std::cerr << line.str();
    }
    if (sum[0] || sum[2] || sum[1] != unsigned(bank_blocks) || sum[3] != unsigned(bank_blocks))
        throw std::runtime_error("MX plane roundtrip failed: " + key);
    return bank;
}

// mx_single::project_rows with plane exponents, for 1..63 tokens (grid.z).
// Same tiles, LDS staging, per-lane block order and reductions.
template<bool Up>
__global__ void project_planes(const Words* __restrict__ bank, const unsigned char* __restrict__ raw,
                               const int* __restrict__ ids, const Packed* __restrict__ packed,
                               float* __restrict__ y, unsigned bias) {
    constexpr int threads = mx_single::threads<Up>, tile = mx_single::tile<Up>;
    constexpr int rows = Up ? hidden : latent, blocks = (Up ? latent : hidden)/32;
    constexpr int lanes = Up ? 8 : 64, steps = blocks/lanes;
    using Panel = ActivationRow<blocks>;
    __shared__ Panel panel;
    const int t = threadIdx.x, k = blockIdx.z*picks + blockIdx.y;
    const int lane = t % lanes, row = blockIdx.x*tile + 2*(t / lanes);
    const int wave = blockIdx.x*(threads/64) + __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const auto& src = reinterpret_cast<const Panel*>(packed)[Up ? int(blockIdx.z) : k];

    // Input loads do not wait for the expert ID.
    Words first, second;
    float activation_scale;
    const int plane = t/blocks, col = t%blocks;
    if constexpr (Up) {
        static_assert(threads >= 4*blocks);
        if (t < 4*blocks) first = src.digit[plane][col];
    } else {
        static_assert(threads == 2*blocks);
        first = src.digit[plane][col];
        second = src.digit[plane+2][col];
    }
    if (t < blocks) activation_scale = src.scale[t];

    // The planes share the HBM latency of the payload; issue them first.
    const int expert = uniform_load(ids + k);
    const auto planes = wave_planes<Up>(bank, expert*mx_planes::Shape<Up>::waves + wave);
    const int base = (expert*rows + row)*blocks + lane;
    Words w[steps][2];
#pragma unroll
    for (int j = 0; j < steps; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) w[j][r] = bank[base + r*blocks + j*lanes];
    __builtin_amdgcn_sched_barrier(0);
    if (t < 4*blocks) panel.digit[plane][col] = first;
    if constexpr (!Up) panel.digit[plane+2][col] = second;
    if (t < blocks) panel.scale[t] = activation_scale;
    __builtin_amdgcn_sched_barrier(0);
    // The barrier drains scalar loads anyway (shared LDS/SMEM counter).
    // Resolve here so that an escape load overlaps it and the payload.
    float scale[steps][2];
    wave_scales<Up>(planes, raw, t % 64, bias, scale);
    __syncthreads();
    float v[2] = {};
#pragma unroll
    for (int j = 0; j < steps; ++j) {
        const int b = lane + j*lanes;
        Words digit[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) digit[p] = panel.digit[p][b];
        const float factor = panel.scale[b];
        int hi[2] = {}, lo[2] = {};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned a = mx_single::unpack(w[j][r][q&3] >> (q >= 4 ? 4 : 0));
                hi[r] = __builtin_amdgcn_sdot4(a, digit[q/4][q&3], hi[r], false);
                lo[r] = __builtin_amdgcn_sdot4(a, digit[2+q/4][q&3], lo[r], false);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float dot = float(hi[r]*254 + lo[r]) * factor;
            v[r] += scale[j][r] * (0.5f * dot);
        }
        if (j+1 < steps) __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) v[r] = mx_single::reduce<lanes>(v[r]);
    if (!lane) {
#pragma unroll
        for (int r = 0; r < 2; ++r) y[k*rows + row+r] = Up ? activate(v[r]) : v[r];
    }
}

template<bool Up>
void launch_planes(const MxBank& w, const int* ids, const Packed* p, float* y, int n, hipStream_t s) {
    constexpr int threads = mx_single::threads<Up>, tile = mx_single::tile<Up>;
    constexpr int tiles = (Up ? hidden : latent) / tile;
    project_planes<Up><<<dim3(tiles, picks, n), threads, 0, s>>>(
        static_cast<const Words*>(w.data), w.raw, ids, p, y, w.bias);
}

// D14: 128-row-tiled single-element Down layout (64B cache line per element across
// 64 wave64 lanes x 2 adjacent rows) with identical H5MX1 byte footprint and scales.
__global__ void pack_down_tiled(const unsigned char* src, unsigned char* payload,
                                unsigned char* exponents) {
    using D = mx_planes::DownTiled;
    const int b = blockIdx.x, rt = blockIdx.y, e = blockIdx.z, k = threadIdx.x;
    const int row0 = rt * D::tile_rows + 2 * k;
    const size_t idx0 = size_t(e * D::rows + row0) * D::blocks + b;
    const size_t idx1 = idx0 + D::blocks;
    const unsigned char* s0 = src + 17 * idx0;
    const unsigned char* s1 = src + 17 * idx1;
    exponents[idx0] = s0[0];
    exponents[idx1] = s1[0];
    unsigned char* dst = payload + D::byte_offset(e, rt, b, 0, k);
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        unsigned char lo_e, hi_e;
        mx_planes::pack_pair_bytes(s0[1 + m], s1[1 + m], lo_e, hi_e);
        dst[m * D::lanes] = lo_e;
        dst[(m + 16) * D::lanes] = hi_e;
    }
}

__global__ void check_codes_tiled(const unsigned char* src, const unsigned char* payload,
                                  const unsigned char* exponents, unsigned* tally) {
    using D = mx_planes::DownTiled;
    const int b = blockIdx.x, rt = blockIdx.y, e = blockIdx.z, k = threadIdx.x;
    const int row0 = rt * D::tile_rows + 2 * k;
    const size_t idx0 = size_t(e * D::rows + row0) * D::blocks + b;
    const size_t idx1 = idx0 + D::blocks;
    const unsigned char* s0 = src + 17 * idx0;
    const unsigned char* s1 = src + 17 * idx1;
    const unsigned char* dst = payload + D::byte_offset(e, rt, b, 0, k);
    unsigned diff0 = unsigned(s0[0] ^ exponents[idx0]);
    unsigned diff1 = unsigned(s1[0] ^ exponents[idx1]);
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        const unsigned lo_e = dst[m * D::lanes];
        const unsigned hi_e = dst[(m + 16) * D::lanes];
        const unsigned rec0 = (lo_e & 0x0fu) | ((hi_e & 0x0fu) << 4);
        const unsigned rec1 = (lo_e >> 4) | (hi_e & 0xf0u);
        diff0 |= unsigned(s0[1 + m]) ^ rec0;
        diff1 |= unsigned(s1[1 + m]) ^ rec1;
    }
    const unsigned bad = (diff0 != 0) + (diff1 != 0);
    if (bad) atomicAdd(tally, bad);
    if (!k) atomicAdd(tally + 1, unsigned(D::tile_rows));
}

__global__ void pack_masks_tiled(const unsigned char* e, PlanePair* out, unsigned base) {
    using D = mx_planes::DownTiled;
    const int lane = threadIdx.x % 64, w = blockIdx.x * 4 + threadIdx.x / 64;
    PlanePair masks[2];
    unsigned over = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned v = unsigned(e[D::scale_logical(w, j, lane)]) - base;
        over |= v;
        masks[j / 2][(j % 2) * 2] = __ballot(v & 1);
        masks[j / 2][(j % 2) * 2 + 1] = __ballot(v & 2);
    }
    const bool escape = __ballot(over > 3) || unsigned(masks[0][0]) == marker;
    if (!lane) {
        if (escape) masks[0][0] = marker;
        out[2 * w] = masks[0];
        out[2 * w + 1] = masks[1];
    }
}

__global__ void scatter_masks_tiled(const unsigned char* e, PlanePair* masks, const unsigned* offsets,
                                    unsigned* raw) {
    using D = mx_planes::DownTiled;
    const int lane = threadIdx.x % 64, w = blockIdx.x * 4 + threadIdx.x / 64;
    unsigned a = 0, b = 0;
    if (!lane) {
        const auto m = masks[2 * w][0];
        a = unsigned(m); b = unsigned(m >> 32);
    }
    if (__builtin_amdgcn_readfirstlane(a) != marker) return;
    const unsigned slot = offsets[w / 256] + __builtin_amdgcn_readfirstlane(b);
    unsigned word = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) word |= unsigned(e[D::scale_logical(w, j, lane)]) << (j * 8);
    raw[slot * 64 + lane] = word;
    if (!lane) masks[2 * w][0] = marker | (static_cast<unsigned long long>(slot) << 32);
}

__global__ void check_scales_tiled(const Words* bank, const unsigned char* raw, const unsigned char* exponents,
                                   unsigned* tally, unsigned bias) {
    using D = mx_planes::DownTiled;
    const int k = threadIdx.x, w = blockIdx.x;
    float scale[2][2];
    wave_scales<false>(wave_planes<false>(bank, w), raw, k, bias, scale);
    unsigned bad = 0;
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int side = 0; side < 2; ++side) {
            const unsigned e = exponents[D::scale_logical(w, 2 * r + side, k)];
            bad += e == 255 || __float_as_uint(scale[side][r]) != __float_as_uint(byte_scale(e));
        }
    if (bad) atomicAdd(tally + 2, bad);
    if (!k) atomicAdd(tally + 3, 256u);
}

template<class Reserve>
MxBank attach_down_tiled(Words* words, const unsigned char* exponents, unsigned* tally,
                         MaskStats& image, Reserve reserve) {
    auto* masks = reinterpret_cast<PlanePair*>(words + bank_blocks);
    auto* counts = tally + 4;
    pack_masks_tiled<<<down_waves / 4, 256>>>(exponents, masks, image.base);
    HIP_OK(hipGetLastError());
    rank_masks<<<pages, 256>>>(masks, counts);
    HIP_OK(hipGetLastError());
    unsigned offsets[pages];
    HIP_OK(hipMemcpy(offsets, counts, sizeof(offsets), hipMemcpyDeviceToHost));
    for (auto& n : offsets) {
        if (n > 256) throw std::runtime_error("invalid MX mask page");
        image.escapes += std::exchange(n, image.escapes);
    }
    auto* raw = static_cast<unsigned char*>(reserve(std::max<size_t>(image.escapes * 256, 64)));
    HIP_OK(hipMemcpy(counts, offsets, sizeof(offsets), hipMemcpyHostToDevice));
    scatter_masks_tiled<<<down_waves / 4, 256>>>(exponents, masks, counts, reinterpret_cast<unsigned*>(raw));
    HIP_OK(hipGetLastError());
    const unsigned bias = mx_planes::scale_bias(image.base);
    check_scales_tiled<<<down_waves, 64>>>(words, raw, exponents, tally, bias);
    HIP_OK(hipGetLastError());
    return MxBank(words, raw, bias, true);
}

MxBank load_down_tiled(Layer& l, const char* name) {
    using D = mx_planes::DownTiled;
    const auto key = l.prefix + name;
    if (l.model.bytes(key) != size_t(bank_blocks) * 17) throw std::runtime_error("invalid MXFP4 bank size");
    constexpr int chunk_experts = experts / 16;
    constexpr int chunk = chunk_experts * D::rows * D::blocks;
    constexpr size_t used = size_t(bank_blocks) + 17 * size_t(chunk);
    static_assert(experts % 16 == 0 && chunk == bank_blocks / 16 && used % 4 == 0);
    static_assert(used / 4 + 4 + pages <= scratch_words);
    auto* exponents = reinterpret_cast<unsigned char*>(l.workspace(used / 4 + 4 + pages));
    auto* staged = exponents + bank_blocks;
    auto* tally = reinterpret_cast<unsigned*>(exponents + used);
    HIP_OK(hipMemset(tally, 0, 4 * sizeof(unsigned)));
    size_t before = 0, after = 0, total;
    const bool report = std::getenv("NEMO_CHAIN_TIMES");
    if (report) HIP_OK(hipMemGetInfo(&before, &total));
    auto* words = static_cast<Words*>(l.reserve(plane_bytes<false>));
    auto* payload = reinterpret_cast<unsigned char*>(words);
    const auto* src = static_cast<const unsigned char*>(l.model.data(key));
    const dim3 grid(D::blocks, D::row_tiles, chunk_experts);
    for (int i = 0; i < bank_blocks; i += chunk) {
        HIP_OK(hipMemcpy(staged, src + 17 * size_t(i), 17 * size_t(chunk), hipMemcpyHostToDevice));
        pack_down_tiled<<<grid, 64>>>(staged, payload + 16 * size_t(i), exponents + i);
        check_codes_tiled<<<grid, 64>>>(staged, payload + 16 * size_t(i), exponents + i, tally);
        HIP_OK(hipGetLastError());
    }
    MaskStats image{l.prefix == "mtp." ? 120u : 119u};
    const MxBank bank = attach_down_tiled(words, exponents, tally, image, [&](size_t n) { return l.reserve(n); });
    unsigned sum[4];
    HIP_OK(hipMemcpy(sum, tally, sizeof(sum), hipMemcpyDeviceToHost));
    if (report) {
        HIP_OK(hipMemGetInfo(&after, &total));
        const size_t raw_bytes = std::max<size_t>(image.escapes * 256, 64);
        std::ostringstream line;
        line << "mx_tiled " << key << " base=" << image.base << " groups=" << bank_groups
             << " raw=" << image.escapes * 4 << " bytes=" << plane_bytes<false> + raw_bytes
             << " saved=" << (int64_t(bank_blocks) * 17 - int64_t(plane_bytes<false> + raw_bytes))
             << " hbm_delta=" << before - after
             << " codes=" << sum[1] << " bad=" << sum[0] << " scales=" << sum[3] << " bad=" << sum[2] << '\n';
        std::cerr << line.str();
    }
    if (sum[0] || sum[2] || sum[1] != unsigned(bank_blocks) || sum[3] != unsigned(bank_blocks))
        throw std::runtime_error("MX tiled Down roundtrip failed: " + key);
    auto out=bank; out.extra=l.reserve(1024*1024); return out;
}

__device__ __forceinline__ unsigned select_word(const Words& w, unsigned i) {
    const unsigned a = (i & 1u) ? w[1] : w[0];
    const unsigned b = (i & 1u) ? w[3] : w[2];
    return (i & 2u) ? b : a;
}

struct CompactAct {
    unsigned idx4[8][128];
    unsigned hi[8][128];
    unsigned lo[8][128];
    float scale[128];
    unsigned char count[128];
};

__device__ __forceinline__ void block_dot_sparse(
    const unsigned char* block_base, int cnt, const CompactAct& act, int b, int lane,
    int (&hi)[2], int (&lo)[2]) {
    hi[0] = hi[1] = lo[0] = lo[1] = 0;
    const int full = cnt >> 2;
#pragma unroll 1
    for (int g = 0; g < full; ++g) {
        const unsigned id = __builtin_amdgcn_readfirstlane(act.idx4[g][b]);
        const unsigned ah = __builtin_amdgcn_readfirstlane(act.hi[g][b]);
        const unsigned al = __builtin_amdgcn_readfirstlane(act.lo[g][b]);
        const unsigned b0 = (block_base + (((id)       & 31u) << 6))[lane];
        const unsigned b1 = (block_base + (((id >> 8)  & 31u) << 6))[lane];
        const unsigned b2 = (block_base + (((id >> 16) & 31u) << 6))[lane];
        const unsigned b3 = (block_base + (((id >> 24) & 31u) << 6))[lane];
        const unsigned w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const unsigned a0 = mx_single::unpack(w);
        const unsigned a1 = mx_single::unpack(w >> 4);
        hi[0] = __builtin_amdgcn_sdot4(a0, ah, hi[0], false);
        lo[0] = __builtin_amdgcn_sdot4(a0, al, lo[0], false);
        hi[1] = __builtin_amdgcn_sdot4(a1, ah, hi[1], false);
        lo[1] = __builtin_amdgcn_sdot4(a1, al, lo[1], false);
    }
    const int rem = cnt & 3;
    if (rem) {
        const unsigned id = __builtin_amdgcn_readfirstlane(act.idx4[full][b]);
        const unsigned ah = __builtin_amdgcn_readfirstlane(act.hi[full][b]);
        const unsigned al = __builtin_amdgcn_readfirstlane(act.lo[full][b]);
        const unsigned b0 = (block_base + ((id & 31u) << 6))[lane];
        unsigned b1 = 0, b2 = 0;
        if (rem >= 2) b1 = (block_base + (((id >> 8)  & 31u) << 6))[lane];
        if (rem >= 3) b2 = (block_base + (((id >> 16) & 31u) << 6))[lane];
        const unsigned w = b0 | (b1 << 8) | (b2 << 16);
        const unsigned a0 = mx_single::unpack(w);
        const unsigned a1 = mx_single::unpack(w >> 4);
        hi[0] = __builtin_amdgcn_sdot4(a0, ah, hi[0], false);
        lo[0] = __builtin_amdgcn_sdot4(a0, al, lo[0], false);
        hi[1] = __builtin_amdgcn_sdot4(a1, ah, hi[1], false);
        lo[1] = __builtin_amdgcn_sdot4(a1, al, lo[1], false);
    }
}

// Sparse decode / small-batch Down projection (1..63 tokens).
// Skips physical weight loads for every post-quant zero activation element while
// preserving exact int32 block sums and exact FP32 L0..L6 XOR reduction order.
template<int Waves>
__global__ void __launch_bounds__(Waves * 64)
project_down_tiled(const Words* __restrict__ bank, const unsigned char* __restrict__ raw,
                   const int* __restrict__ ids, const Packed* __restrict__ packed,
                   float* __restrict__ y, unsigned bias) {
    static_assert(Waves == 8 || Waves == 16);
    using D = mx_planes::DownTiled;
    constexpr int Steps = D::block_pairs / Waves;
    using Panel = ActivationRow<D::blocks>;
    __shared__ CompactAct act;
    __shared__ float partial[Waves][2][D::lanes];
    const int t = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(t >> 6);
    const int lane = t & 63;
    const int rt = blockIdx.x;
    const int k = blockIdx.z * picks + blockIdx.y;
    const auto& src = reinterpret_cast<const Panel*>(packed)[k];

    if (t < D::blocks) {
        const Words hi0 = src.digit[0][t], hi1 = src.digit[1][t];
        const Words lo0 = src.digit[2][t], lo1 = src.digit[3][t];
        const float sc = src.scale[t];
        unsigned nz = mx_planes::nz_mask4(hi0[0] | lo0[0])
                    | (mx_planes::nz_mask4(hi0[1] | lo0[1]) << 4)
                    | (mx_planes::nz_mask4(hi0[2] | lo0[2]) << 8)
                    | (mx_planes::nz_mask4(hi0[3] | lo0[3]) << 12)
                    | (mx_planes::nz_mask4(hi1[0] | lo1[0]) << 16)
                    | (mx_planes::nz_mask4(hi1[1] | lo1[1]) << 20)
                    | (mx_planes::nz_mask4(hi1[2] | lo1[2]) << 24)
                    | (mx_planes::nz_mask4(hi1[3] | lo1[3]) << 28);
        if (nz == 0xffffffffu) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                act.idx4[c][t]     = 0x03020100u + unsigned(c) * 0x04040404u;
                act.hi[c][t]       = hi0[c];
                act.lo[c][t]       = lo0[c];
                act.idx4[c + 4][t] = 0x13121110u + unsigned(c) * 0x04040404u;
                act.hi[c + 4][t]   = hi1[c];
                act.lo[c + 4][t]   = lo1[c];
            }
            act.count[t] = 32;
        } else {
            unsigned cnt = 0;
            while (nz) {
                unsigned id_w = 0, hi_w = 0, lo_w = 0;
#pragma unroll
                for (int lane4 = 0; lane4 < 4; ++lane4) {
                    if (!nz) break;
                    const unsigned e = static_cast<unsigned>(__builtin_ctz(nz));
                    nz &= nz - 1u;
                    const unsigned word = (e >> 2) & 3u, shift = (e & 3u) * 8u;
                    const unsigned hw = (e >= 16u) ? select_word(hi1, word) : select_word(hi0, word);
                    const unsigned lw = (e >= 16u) ? select_word(lo1, word) : select_word(lo0, word);
                    id_w |= e << (lane4 * 8);
                    hi_w |= ((hw >> shift) & 255u) << (lane4 * 8);
                    lo_w |= ((lw >> shift) & 255u) << (lane4 * 8);
                    ++cnt;
                }
                const unsigned slot = (cnt - 1u) >> 2;
                act.idx4[slot][t] = id_w;
                act.hi[slot][t] = hi_w;
                act.lo[slot][t] = lo_w;
            }
            act.count[t] = static_cast<unsigned char>(cnt);
        }
        act.scale[t] = sc;
    }
    const int expert = uniform_load(ids + k);
    const unsigned char* tile_base = reinterpret_cast<const unsigned char*>(bank)
                                   + D::byte_offset(expert, rt, 0, 0, 0);
    __syncthreads();

    float s0[2] = {}, s1[2] = {}, s2[2] = {};
#pragma unroll 1
    for (int step = 0; step < Steps; ++step) {
        const int l = wave + (Waves == 16 ? D::bitrev2_16(step) : D::bitrev3_8(step));
        const int cnt0 = __builtin_amdgcn_readfirstlane(int(act.count[l]));
        const int cnt1 = __builtin_amdgcn_readfirstlane(int(act.count[l + D::block_pairs]));
        float v[2] = {};
        if (cnt0 | cnt1) {
            const auto planes = wave_planes<false>(bank, D::scale_wave(expert, rt, l));
            int hi0[2] = {}, lo0[2] = {}, hi1[2] = {}, lo1[2] = {};
            if (cnt0) block_dot_sparse(tile_base + (size_t(l) << 11), cnt0, act, l, lane, hi0, lo0);
            if (cnt1) block_dot_sparse(tile_base + (size_t(l + D::block_pairs) << 11), cnt1, act,
                                       l + D::block_pairs, lane, hi1, lo1);
            float scale[2][2];
            wave_scales<false>(planes, raw, lane, bias, scale);
            if (cnt0) {
                const float f0 = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(act.scale[l])));
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float dot = float(hi0[r] * 254 + lo0[r]) * f0;
                    v[r] += scale[0][r] * (0.5f * dot);
                }
            }
            if (cnt1) {
                const float f1 = __uint_as_float(
                    __builtin_amdgcn_readfirstlane(__float_as_uint(act.scale[l + D::block_pairs])));
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float dot = float(hi1[r] * 254 + lo1[r]) * f1;
                    v[r] += scale[1][r] * (0.5f * dot);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (step == 0) s0[r] = v[r];
            else if (step == 1) s0[r] = s0[r] + v[r];
            else if (step == 2) s1[r] = v[r];
            else if (step == 3) s0[r] = s0[r] + (s1[r] + v[r]);
            else if (step == 4) s1[r] = v[r];
            else if (step == 5) s1[r] = s1[r] + v[r];
            else if (step == 6) s2[r] = v[r];
            else s0[r] = s0[r] + (s1[r] + (s2[r] + v[r]));
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) partial[wave][r][lane] = s0[r];
    __syncthreads();
    if (!wave) {
        float out[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (Waves == 16) {
                float l3[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) l3[i] = partial[i][r][lane] + partial[i + 8][r][lane];
                float l4[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) l4[i] = l3[i] + l3[i + 4];
                out[r] = (l4[0] + l4[2]) + (l4[1] + l4[3]);
            } else {
                float l4[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) l4[i] = partial[i][r][lane] + partial[i + 4][r][lane];
                out[r] = (l4[0] + l4[2]) + (l4[1] + l4[3]);
            }
        }
        reinterpret_cast<float2*>(y + k * latent + rt * D::tile_rows)[lane] = make_float2(out[0], out[1]);
    }
}

void launch_down_tiled(const MxBank& w, const int* ids, const Packed* p, float* y, int n, hipStream_t s) {
    using D = mx_planes::DownTiled;
    const dim3 grid(D::row_tiles, picks, n);
    if (n == 1) {
        project_down_tiled<16><<<grid, 16 * 64, 0, s>>>(
            static_cast<const Words*>(w.data), w.raw, ids, p, y, w.bias);
    } else {
        project_down_tiled<8><<<grid, 8 * 64, 0, s>>>(
            static_cast<const Words*>(w.data), w.raw, ids, p, y, w.bias);
    }
}
