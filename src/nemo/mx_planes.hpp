#pragma once

// Included inside nemo::moe_detail, after mx_single. Lab layout, off unless
// NEMO_D13_PLANES is set: 1 stores the Down exponents as GPU-packed wave masks,
// 2 also Up as row deltas, 3 Up only. NEMO_D13_STRIPE=1 (only with mode 2 or 3)
// additionally stripes Up payloads into 64x16B wave-contiguous segments.
// Payload codes and all arithmetic after the block scale are those
// of the raw layout. The raw kernels are not touched by this file.
inline int plane_mode() {
    static const int mode = [] {
        const char* p = std::getenv("NEMO_D13_PLANES");
        if (!p) return 0;
        const std::string_view v = p;
        if (v == "1") return 1;
        if (v == "2") return 2;
        if (v == "3") return 3;
        throw std::runtime_error("invalid NEMO_D13_PLANES");
    }();
    return mode;
}

inline bool stripe_mode() {
    static const bool enabled = [] {
        const char* p = std::getenv("NEMO_D13_STRIPE");
        if (!p) return false;
        if (std::string_view(p) != "1") throw std::runtime_error("invalid NEMO_D13_STRIPE");
        const int planes = plane_mode();
        if (planes != 2 && planes != 3) throw std::runtime_error("NEMO_D13_STRIPE requires NEMO_D13_PLANES=2 or 3");
        return true;
    }();
    return enabled;
}

inline std::atomic<unsigned>& stripe_banks() {
    static std::atomic<unsigned> n{0};
    return n;
}

// raw == nullptr: 16-byte payloads, then one exponent byte per block.
// Down: then 64 bytes per wave; raw holds whole-wave escapes. Up: raw points to row pairs.
struct MxBank {
    const void* data = nullptr;
    const unsigned char* raw = nullptr;
    unsigned bias = 0;
    bool striped = false;
    MxBank() = default;
    MxBank(const void* p) : data(p) {}
    MxBank(const void* p, const unsigned char* r, unsigned b, bool s = false)
        : data(p), raw(r), bias(b), striped(s) {}
};

constexpr int bank_groups = bank_blocks / 64;
template<bool Up> constexpr size_t plane_bytes = 16*size_t(bank_blocks) +
    (Up ? size_t(bank_blocks/24)*8 : size_t(bank_groups)*16);
static_assert(sizeof(Words) == 16 && sizeof(mx_planes::Group) == 16);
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
    return {(bank + bank_blocks + size_t(unsigned(wave) * 8u))[unsigned(threadIdx.x & 63) >> 3]};
}

__global__ void pack_up_rows(const unsigned char* e, Words* pairs, unsigned* tally) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Words out{};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const auto* src = e + 24*(2*i+r);
        unsigned low = 255, high = 0;
#pragma unroll
        for (int j = 0; j < 24; ++j) {
            low = min(low, unsigned(src[j]));
            high = max(high, unsigned(src[j]));
        }
        if (!low || high > 254 || high-low > 3) atomicAdd(tally+2,1u);
        unsigned a = 0, b = low << 23;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a |= ((src[j]-low) | ((src[j+8]-low)<<2)) << (4*j);
            b |= (src[j+16]-low) << (2*j);
        }
        out[2*r] = a; out[2*r+1] = b;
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
constexpr unsigned marker = 0x9e3779b9u;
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

__device__ __forceinline__ float up_scale(const WavePlanes<true>& p, int j, int r, unsigned lane) {
    const unsigned a = p.rows[2*r], b = p.rows[2*r+1], base = b & 0x7f800000u;
    const unsigned d = j == 0 ? ((a >> (4*lane)) & 3u)
                     : j == 1 ? ((a >> (4*lane + 2)) & 3u)
                              : ((b >> (2*lane)) & 3u);
    return __uint_as_float(base + (d << 23));
}

template<>
__device__ __forceinline__ void wave_scales<true>(const WavePlanes<true>& p, const unsigned char*, int k,
                                                  unsigned, float (&scale)[3][2]) {
    const unsigned lane = unsigned(k) & 7u;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        scale[0][r] = up_scale(p, 0, r, lane);
        scale[1][r] = up_scale(p, 1, r, lane);
        scale[2][r] = up_scale(p, 2, r, lane);
    }
}

// Split GGUF Up blocks directly into wave-striped payloads while keeping
// exponents in logical order. Self-contained on any multiple of 384 blocks.
__global__ void split_mx_stripe(const unsigned char* src, Words* payload, unsigned char* exponents) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int logical = mx_planes::up_logical_from_stripe(p);
    exponents[logical] = src[17*size_t(logical)];
    __builtin_memcpy(payload + p, src + 17*size_t(logical) + 1, 16);
}

// tally: code mismatches, blocks compared, scale mismatches, blocks compared.
// Staged GGUF bytes against the stored payload and the exponent copy.
template<bool Stripe = false>
__global__ void check_codes(const unsigned char* src, const Words* payload, const unsigned char* exponents,
                            unsigned* tally) {
    const int t = threadIdx.x, size = blockDim.x, i = blockIdx.x * size + t;
    Words a;
    __builtin_memcpy(&a, src + 17*size_t(i) + 1, 16);
    const Words b = payload[Stripe ? mx_planes::up_stripe_from_logical(i) : i];
    if ((a[0]^b[0]) | (a[1]^b[1]) | (a[2]^b[2]) | (a[3]^b[3]) | unsigned(src[17*size_t(i)]^exponents[i]))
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
        for (int r = 0; r < 2; ++r)
            bad += __float_as_uint(scale[j][r]) !=
                   __float_as_uint(byte_scale(exponents[base + j*S::lanes + r*S::blocks]));
    if (bad) atomicAdd(tally+2, bad);
    if (!k) atomicAdd(tally+3, unsigned(64*S::groups));
}

// Encode the exponents behind an already stored payload, upload and check.
// reserve(bytes) returns device memory which outlives the bank.
template<bool Up, class Reserve>
MxBank attach_planes(Words* words, const unsigned char* exponents, unsigned* tally,
                     MaskStats& image, Reserve reserve, bool stripe = false) {
    if (!Up && stripe) throw std::runtime_error("invalid MX Down stripe");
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
    return MxBank(words, raw, bias, Up && stripe);
}

// GGUF rows are staged through the idle batch workspace, so the full 17-byte
// bank is never allocated. Throws unless the stored bank reproduces it.
template<bool Up>
MxBank load_planes(Layer& l, const char* name, bool stripe = false) {
    if (!Up && stripe) throw std::runtime_error("invalid MX Down stripe");
    const auto key = l.prefix + name;
    if (l.model.bytes(key) != size_t(bank_blocks)*17) throw std::runtime_error("invalid MXFP4 bank size");
    constexpr int chunk = bank_blocks / 16;
    constexpr size_t used = size_t(bank_blocks) + 17*size_t(chunk);
    static_assert(bank_blocks % chunk == 0 && chunk % 256 == 0 && chunk % 384 == 0 && used % 4 == 0);
    static_assert(used/4 + 4 + pages <= scratch_words);
    auto* exponents = reinterpret_cast<unsigned char*>(l.workspace(used/4 + 4 + pages));
    auto* staged = exponents + bank_blocks;
    auto* tally = reinterpret_cast<unsigned*>(exponents + used);
    HIP_OK(hipMemset(tally, 0, 4*sizeof(unsigned)));
    size_t before, after, total;
    HIP_OK(hipMemGetInfo(&before, &total));
    auto* words = static_cast<Words*>(l.reserve(plane_bytes<Up>));
    const auto* src = static_cast<const unsigned char*>(l.model.data(key));
    for (int i = 0; i < bank_blocks; i += chunk) {
        HIP_OK(hipMemcpy(staged, src + 17*size_t(i), 17*size_t(chunk), hipMemcpyHostToDevice));
        if (Up && stripe) {
            split_mx_stripe<<<chunk/256, 256>>>(staged, words+i, exponents+i);
            check_codes<true><<<chunk/256, 256>>>(staged, words+i, exponents+i, tally);
        } else {
            split_mx<<<chunk/256, 256>>>(staged, words+i, exponents+i);
            check_codes<false><<<chunk/256, 256>>>(staged, words+i, exponents+i, tally);
        }
        HIP_OK(hipGetLastError());
    }
    MaskStats image{Up ? 0u : (l.prefix=="mtp." ? 120u : 119u)};
    const MxBank bank = attach_planes<Up>(words, exponents, tally, image, [&](size_t n) { return l.reserve(n); }, stripe);
    unsigned sum[4];
    HIP_OK(hipMemcpy(sum, tally, sizeof(sum), hipMemcpyDeviceToHost));
    HIP_OK(hipMemGetInfo(&after, &total));
    const size_t raw_bytes = Up ? 0 : std::max<size_t>(image.escapes*256, 64);
    std::ostringstream line;
    line << (Up ? "mx_row " : "mx_mask ") << key << " base=" << (Up ? 0 : image.base) << " groups=" << bank_groups
         << " raw=" << image.escapes*4 << " bytes=" << plane_bytes<Up> + raw_bytes
         << " saved=" << size_t(bank_blocks)*17 - plane_bytes<Up> - raw_bytes
         << " hbm_delta=" << before - after
         << " codes=" << sum[1] << " bad=" << sum[0] << " scales=" << sum[3] << " bad=" << sum[2] << '\n';
    std::cerr << line.str();
    if (sum[0] || sum[2] || sum[1] != unsigned(bank_blocks) || sum[3] != unsigned(bank_blocks))
        throw std::runtime_error("MX plane roundtrip failed: " + key);
    if constexpr (Up) if (stripe) stripe_banks().fetch_add(1u, std::memory_order_relaxed);
    return bank;
}

// mx_single::project_rows with plane exponents, for 1..63 tokens (grid.z).
// Same tiles, LDS staging, per-lane block order and reductions.
template<bool Up, bool Stripe = false>
__global__ void project_planes(const Words* __restrict__ bank, const unsigned char* __restrict__ raw,
                               const int* __restrict__ ids, const Packed* __restrict__ packed,
                               float* __restrict__ y, unsigned bias) {
    static_assert(!Stripe || Up);
    constexpr int threads = mx_single::threads<Up>, tile = mx_single::tile<Up>;
    constexpr int rows = Up ? hidden : latent, blocks = (Up ? latent : hidden)/32;
    constexpr int lanes = Up ? 8 : 64, steps = blocks/lanes;
    using Panel = ActivationRow<blocks>;
    __shared__ Panel panel;
    const int t = threadIdx.x, k = blockIdx.z*picks + blockIdx.y;
    const int lane = t % lanes;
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
    const int gwave = expert*mx_planes::Shape<Up>::waves + wave;
    const auto planes = wave_planes<Up>(bank, gwave);
    Words w[steps][2];
    if constexpr (Up && Stripe) {
        static_assert(mx_planes::up_stripe_word(1, 0, 0, 0) == 384 &&
                      mx_planes::up_stripe_word(0, 1, 0, 0) == 128 &&
                      mx_planes::up_stripe_word(0, 0, 1, 0) == 64);
        const Words* wbase = bank + size_t(unsigned(gwave) * 384u);
        const unsigned k64 = unsigned(t) & 63u;
#pragma unroll
        for (int j = 0; j < steps; ++j)
#pragma unroll
            for (int r = 0; r < 2; ++r) w[j][r] = (wbase + (2*j + r)*64)[k64];
    } else {
        const int row = blockIdx.x*tile + 2*(t / lanes);
        const int base = (expert*rows + row)*blocks + lane;
#pragma unroll
        for (int j = 0; j < steps; ++j)
#pragma unroll
            for (int r = 0; r < 2; ++r) w[j][r] = bank[base + r*blocks + j*lanes];
    }
    __builtin_amdgcn_sched_barrier(0);
    if (t < 4*blocks) panel.digit[plane][col] = first;
    if constexpr (!Up) panel.digit[plane+2][col] = second;
    if (t < blocks) panel.scale[t] = activation_scale;
    __builtin_amdgcn_sched_barrier(0);
    // The barrier drains scalar loads anyway (shared LDS/SMEM counter).
    // Resolve here so that an escape load overlaps it and the payload.
    [[maybe_unused]] float scale[steps][2];
    if constexpr (!(Up && Stripe)) wave_scales<Up>(planes, raw, t % 64, bias, scale);
    __syncthreads();
    float v[2] = {};
#pragma unroll
    for (int j = 0; j < steps; ++j) {
        const int b = lane + j*lanes;
        const float factor = panel.scale[b];
        int hi[2] = {}, lo[2] = {};
        if constexpr (Up && Stripe) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const Words dh = panel.digit[h][b], dl = panel.digit[2+h][b];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const unsigned a = mx_single::unpack(w[j][r][q] >> (h ? 4 : 0));
                        hi[r] = __builtin_amdgcn_sdot4(a, dh[q], hi[r], false);
                        lo[r] = __builtin_amdgcn_sdot4(a, dl[q], lo[r], false);
                    }
                }
            }
        } else {
            Words digit[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) digit[p] = panel.digit[p][b];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned a = mx_single::unpack(w[j][r][q&3] >> (q >= 4 ? 4 : 0));
                    hi[r] = __builtin_amdgcn_sdot4(a, digit[q/4][q&3], hi[r], false);
                    lo[r] = __builtin_amdgcn_sdot4(a, digit[2+q/4][q&3], lo[r], false);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float s;
            if constexpr (Up && Stripe) s = up_scale(planes, j, r, unsigned(lane));
            else s = scale[j][r];
            const float dot = float(hi[r]*254 + lo[r]) * factor;
            v[r] += s * (0.5f * dot);
        }
        if (j+1 < steps) __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) v[r] = mx_single::reduce<lanes>(v[r]);
    if (!lane) {
        const int row = blockIdx.x*tile + 2*(t / lanes);
#pragma unroll
        for (int r = 0; r < 2; ++r) y[k*rows + row+r] = Up ? activate(v[r]) : v[r];
    }
}

template<bool Up>
void launch_planes(const MxBank& w, const int* ids, const Packed* p, float* y, int n, hipStream_t s) {
    constexpr int threads = mx_single::threads<Up>, tile = mx_single::tile<Up>;
    constexpr int tiles = (Up ? hidden : latent) / tile;
    if constexpr (Up) {
        if (w.striped) {
            project_planes<true, true><<<dim3(tiles, picks, n), threads, 0, s>>>(
                static_cast<const Words*>(w.data), w.raw, ids, p, y, w.bias);
            return;
        }
    }
    project_planes<Up, false><<<dim3(tiles, picks, n), threads, 0, s>>>(
        static_cast<const Words*>(w.data), w.raw, ids, p, y, w.bias);
}
