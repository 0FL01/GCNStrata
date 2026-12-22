#pragma once

// Included inside nemo::moe_detail, after mx_single. Lab layout, off unless
// NEMO_D13_PLANES is set: 1 stores the Down exponents as mx_codec.hpp planes,
// 2 also Up as row deltas, 3 Up only. Payload codes and all arithmetic after the block scale are those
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

// raw == nullptr: 16-byte payloads, then one exponent byte per block.
// Down: then 16-byte groups; raw holds the escapes. Up: raw points to row pairs.
struct MxBank {
    const void* data = nullptr;
    const unsigned char* raw = nullptr;
    unsigned bias = 0;
    MxBank() = default;
    MxBank(const void* p) : data(p) {}
    MxBank(const void* p, const unsigned char* r, unsigned b) : data(p), raw(r), bias(b) {}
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
    return {bank[bank_blocks + wave*8 + (threadIdx.x%64)/8]};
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

// Block scales of the wave's two rows, k = lane in the wave. The escape test
// is scalar, with a single uniform branch for all groups of the wave.
template<bool Up>
__device__ __forceinline__ void wave_scales(const WavePlanes<Up>& planes, const unsigned char* raw, int k,
                                            unsigned bias, float (&scale)[mx_planes::Shape<Up>::steps][2]) {
    using S = mx_planes::Shape<Up>;
    unsigned open = ~0u;
#pragma unroll
    for (int j = 0; j < S::steps; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int s = S::slot(j, r);
            const unsigned long long lo = planes.pair[s/2][2*(s%2)], hi = planes.pair[s/2][2*(s%2)+1];
            scale[j][r] = plane_scale(lo, hi, bias);
            const unsigned miss = ~(unsigned(lo) & unsigned(hi)) & 0xffffu;
            open = miss < open ? miss : open;
        }
    if (__builtin_expect(!open, 0)) {
#pragma unroll
        for (int j = 0; j < S::steps; ++j)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int s = S::slot(j, r);
                const unsigned long long lo = planes.pair[s/2][2*(s%2)], hi = planes.pair[s/2][2*(s%2)+1];
                if (!(~(unsigned(lo) & unsigned(hi)) & 0xffffu))
                    scale[j][r] = byte_scale(raw[unsigned(hi >> 16)*64 + k]);
            }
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
                     mx_planes::Image& image, Reserve reserve) {
    unsigned bias = 0;
    unsigned char* raw;
    if constexpr (Up) {
        static_assert(bank_blocks % (48*256) == 0);
        raw = reinterpret_cast<unsigned char*>(words + bank_blocks);
        pack_up_rows<<<bank_blocks/(48*256),256>>>(exponents, words + bank_blocks, tally);
        HIP_OK(hipGetLastError());
    } else {
        std::vector<unsigned char> host(bank_blocks);
        HIP_OK(hipMemcpy(host.data(), exponents, host.size(), hipMemcpyDeviceToHost));
        image = mx_planes::encode<false>(host.data(), bank_groups);
        raw = static_cast<unsigned char*>(reserve(std::max<size_t>(image.raw.size(), 64)));
        HIP_OK(hipMemcpy(words + bank_blocks, image.groups.data(), image.groups.size()*16, hipMemcpyHostToDevice));
        if (!image.raw.empty()) HIP_OK(hipMemcpy(raw, image.raw.data(), image.raw.size(), hipMemcpyHostToDevice));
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
    static_assert(used/4 + 4 <= scratch_words);
    auto* exponents = reinterpret_cast<unsigned char*>(l.workspace(used/4 + 4));
    auto* staged = exponents + bank_blocks;
    auto* tally = reinterpret_cast<unsigned*>(exponents + used);
    HIP_OK(hipMemset(tally, 0, 4*sizeof(unsigned)));
    size_t before, after, total;
    HIP_OK(hipMemGetInfo(&before, &total));
    auto* words = static_cast<Words*>(l.reserve(plane_bytes<Up>));
    const auto* src = static_cast<const unsigned char*>(l.model.data(key));
    for (int i = 0; i < bank_blocks; i += chunk) {
        HIP_OK(hipMemcpy(staged, src + 17*size_t(i), 17*size_t(chunk), hipMemcpyHostToDevice));
        split_mx<<<chunk/256, 256>>>(staged, words+i, exponents+i);
        check_codes<<<chunk/256, 256>>>(staged, words+i, exponents+i, tally);
        HIP_OK(hipGetLastError());
    }
    mx_planes::Image image;
    const MxBank bank = attach_planes<Up>(words, exponents, tally, image, [&](size_t n) { return l.reserve(n); });
    unsigned sum[4];
    HIP_OK(hipMemcpy(sum, tally, sizeof(sum), hipMemcpyDeviceToHost));
    HIP_OK(hipMemGetInfo(&after, &total));
    const size_t raw_bytes = Up ? 0 : std::max<size_t>(image.raw.size(), 64);
    std::ostringstream line;
    line << (Up ? "mx_row " : "mx_planes ") << key << " base=" << (Up ? 0 : image.base) << " groups=" << bank_groups
         << " raw=" << image.raw.size()/64 << " bytes=" << plane_bytes<Up> + raw_bytes
         << " saved=" << size_t(bank_blocks)*17 - plane_bytes<Up> - raw_bytes
         << " hbm_delta=" << before - after
         << " codes=" << sum[1] << " bad=" << sum[0] << " scales=" << sum[3] << " bad=" << sum[2] << '\n';
    std::cerr << line.str();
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
