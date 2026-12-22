#pragma once

// Included inside nemo::moe_detail after mx_single. NEMO_D13_W64=1 stores the
// Down banks (target and MTP) as 16-byte codes followed by an H5W64 v1 image
// (w64_pack.hpp) instead of one E8M0 byte per block. Decoded scales and the
// projection arithmetic are bitwise those of the raw bank.
namespace w64 {
inline bool enabled() {
    static const bool on = [] {
        const char* p = std::getenv("NEMO_D13_W64");
        if (!p) return false;
        if (std::string_view(p) != "1") throw std::runtime_error("NEMO_D13_W64 must be 1 or unset");
        return true;
    }();
    return on;
}
inline unsigned base_for(const std::string& prefix) { return prefix == "mtp." ? 121 : 120; }

static_assert(w64_format::blocks == latent*(hidden/32) && bank_blocks == experts*w64_format::blocks);
constexpr size_t payload_bytes = size_t(16)*bank_blocks;

using Word64 = unsigned long long;
using Masks = Word64 __attribute__((ext_vector_type(4)));
// Constant address space + wave-uniform address = SMEM into SGPRs.
using ConstMasks = const Masks __attribute__((address_space(4)));
using ConstWord64 = const Word64 __attribute__((address_space(4)));
using ConstWord = const unsigned __attribute__((address_space(4)));

__device__ __forceinline__ const unsigned char* pool(const void* bank) {
    return static_cast<const unsigned char*>(bank) + payload_bytes;
}

// Bit `lane` of a wave mask held in an SGPR pair.
__device__ __forceinline__ unsigned lane_bit(Word64 mask) {
    unsigned bit;
    asm("v_cndmask_b32_e64 %0, 0, 1, %1" : "=v"(bit) : "s"(mask));
    return bit;
}

// Scales of four consecutive v1 waves: two Down rows of 128 blocks. The first
// wave is a multiple of four, so the tags are one aligned u64 and the masks
// one aligned 32-byte load. expert and wave must be wave-uniform.
struct Scales {
    static constexpr Word64 all_plain = w64_format::plain * 0x0001000100010001ull;
    Masks low;
    Word64 tags;
    unsigned start;
    unsigned code[4]; // this lane's tail byte; set only for modes 1..3

    __device__ __forceinline__ void heads(const unsigned char* image, int expert, int wave) {
        const unsigned char* h = image + expert*w64_format::head + 320*(wave >> 5);
        const int i = wave & 31;
        tags = *(ConstWord64*)(h + 2*i);
        low = *(ConstMasks*)(h + 64 + 8*i);
        start = *(ConstWord*)(image + w64_format::starts_at(experts) + 4*expert);
    }
    __device__ __forceinline__ bool simple() const { return tags == all_plain; }
    __device__ __forceinline__ unsigned tag(int g) const { return unsigned(tags >> (16*g)) & 0xffffu; }

    // Issue the tail reads. One coalesced byte load per wave whatever the
    // mode, so they stay in flight across a workgroup barrier.
    __device__ __forceinline__ void tails(const unsigned char* image, int lane) {
        if (simple()) return;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned t = tag(g), mode = t >> 14;
            if (!mode) continue;
            const unsigned char* p = image + w64_format::tails_at(experts) + size_t(8)*(start + (t & 16383u));
            code[g] = p[lane >> (3u >> (mode - 1))]; // 8, 32 or 64 bytes per wave
        }
    }

    __device__ __forceinline__ void resolve(int lane, unsigned base, float (&scale)[4]) const {
        if (simple()) {
#pragma unroll
            for (int g = 0; g < 4; ++g) scale[g] = __uint_as_float((base + lane_bit(low[g])) << 23);
            return;
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned t = tag(g), mode = t >> 14;
            unsigned e;
            if (mode < 2) {
                // A plain tag names lane 64 twice and never matches.
                const bool rare = mode ? (code[g] >> (lane & 7)) & 1u
                                       : unsigned(lane) == (t & 127u) || unsigned(lane) == (t >> 7);
                e = base - 1 + ((1 + lane_bit(low[g])) ^ (unsigned(rare) << 1));
            } else if (mode == 2) {
                e = base - 12 + ((code[g] >> (4*(lane & 1))) & 15u);
            } else e = code[g];
            scale[g] = __uint_as_float(e ? e << 23 : 0x00400000u);
        }
    }
};

// mx_single::project_rows<false> over a v1 bank, for any n below the grouped
// path: four waves share one activation panel, each wave projects two rows.
__global__ void __launch_bounds__(256)
down_rows(const Words* __restrict__ bank, const int* __restrict__ ids,
          const Packed* __restrict__ packed, float* __restrict__ y, unsigned base) {
    constexpr int rows = latent, blocks = hidden/32, lanes = 64, steps = blocks/lanes;
    constexpr int tile = mx_single::tile<false>;
    static_assert(mx_single::threads<false> == 256 && blocks == 128 && steps == 2 && tile == 8);
    using Panel = ActivationRow<blocks>;
    __shared__ Panel panel;
    const int t = threadIdx.x, lane = t % lanes, k = blockIdx.z*picks + blockIdx.y;
    const auto& src = reinterpret_cast<const Panel*>(packed)[k];

    // Inputs do not depend on the expert ID; request them first.
    const int plane = t/blocks, col = t%blocks;
    const Words first = src.digit[plane][col], second = src.digit[plane+2][col];
    float activation_scale;
    if (t < blocks) activation_scale = src.scale[t];

    const int expert = __builtin_amdgcn_readfirstlane(ids[k]);
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x)*tile + 2*(t/lanes));
    const unsigned char* image = pool(bank);
    Scales e;
    e.heads(image, expert, 2*row);
    const Words* weights = bank + (expert*rows + row)*blocks;
    Words w[steps][2];
#pragma unroll
    for (int j = 0; j < steps; ++j) {
#pragma unroll
        for (int r = 0; r < 2; ++r) w[j][r] = weights[lane + r*blocks + j*lanes];
    }
    __builtin_amdgcn_sched_barrier(0);
    // Stage the panel while the heads are in flight, then request the tails.
    panel.digit[plane][col] = first;
    panel.digit[plane+2][col] = second;
    if (t < blocks) panel.scale[t] = activation_scale;
    e.tails(image, lane);
    __syncthreads();
    float scale[4];
    e.resolve(lane, base, scale);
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
            v[r] += scale[2*r+j] * (0.5f * dot);
        }
        if (j+1 < steps) __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) v[r] = mx_single::reduce<lanes>(v[r]);
    if (!lane) {
#pragma unroll
        for (int r = 0; r < 2; ++r) y[k*rows + row+r] = v[r];
    }
}

void down(const void* bank, const int* ids, const Packed* packed, float* y, int n, unsigned base, hipStream_t s) {
    down_rows<<<dim3(latent/mx_single::tile<false>, picks, n), 256, 0, s>>>(
        static_cast<const Words*>(bank), ids, packed, y, base);
}

// Every block of the bank through the decoder above against the E8M0 bytes
// split from the GGUF upload. Scale bits are injective in the exponent.
__global__ void __launch_bounds__(256)
compare(const void* bank, const unsigned char* raw, unsigned base, unsigned* errors) {
    constexpr int groups = w64_format::waves/4;
    const int lane = threadIdx.x % 64;
    const int group = __builtin_amdgcn_readfirstlane(int(blockIdx.x)*4 + int(threadIdx.x)/64);
    Scales e;
    e.heads(pool(bank), group/groups, 4*(group%groups));
    e.tails(pool(bank), lane);
    float scale[4];
    e.resolve(lane, base, scale);
    unsigned bad = 0;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const unsigned v = raw[256*group + 64*g + lane];
        bad += __float_as_uint(scale[g]) != (v ? v << 23 : 0x00400000u);
    }
    if (bad) atomicAdd(errors, bad);
}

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

// Scratch: raw exponents for the comparison, then one staged GGUF chunk.
constexpr int chunk = bank_blocks/16;
constexpr size_t scratch_bytes = bank_blocks + size_t(w64_format::stride)*chunk + 2*sizeof(unsigned);
static_assert(chunk % 256 == 0 && scratch_bytes % 4 == 0);

// bank holds payload_bytes + im.bytes.size(). Throws unless all blocks match.
void install(const unsigned char* gguf, const w64_format::Image& im, unsigned base,
             unsigned char* bank, void* scratch) {
    auto* raw = static_cast<unsigned char*>(scratch);
    auto* staged = raw + bank_blocks;
    constexpr size_t bytes = size_t(w64_format::stride)*chunk;
    auto* errors = reinterpret_cast<unsigned*>(staged + bytes);
    HIP_OK(hipMemset(errors, 0, 2*sizeof(unsigned)));
    for (int i = 0; i < bank_blocks; i += chunk) {
        HIP_OK(hipMemcpy(staged, gguf + size_t(w64_format::stride)*i, bytes, hipMemcpyHostToDevice));
        split_mx<<<chunk/256, 256>>>(staged, reinterpret_cast<Words*>(bank)+i, raw+i);
        HIP_OK(hipGetLastError());
        check_codes<<<chunk/256, 256>>>(staged, reinterpret_cast<Words*>(bank)+i, raw+i, errors);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(nullptr)); // before the next chunk reuses staged
    }
    HIP_OK(hipMemcpy(bank + payload_bytes, im.bytes.data(), im.bytes.size(), hipMemcpyHostToDevice));
    compare<<<bank_blocks/1024, 256>>>(bank, raw, base, errors);
    HIP_OK(hipGetLastError());
    unsigned tally[2]{};
    HIP_OK(hipMemcpy(tally, errors, sizeof(tally), hipMemcpyDeviceToHost));
    if (tally[0] || tally[1] != bank_blocks) throw std::runtime_error("H5W64 code/scale validation failed");
}

inline std::string describe(const std::string& key, const w64_format::Image& im, unsigned base) {
    std::ostringstream o;
    o << "w64 " << key << " base=" << base << " raw=" << bank_blocks << " v1=" << im.v1
      << " device=" << im.bytes.size() << " waves plain/pair/bits/nibbles/bytes/raw=";
    for (int i = 0; i < w64_format::Classes; ++i) o << (i ? "/" : "") << im.count[i];
    o << " fast4=" << im.fast << '/' << bank_blocks/256 << " verified=" << bank_blocks;
    return o.str();
}

const void* load(Layer& l, const char* name, unsigned base) {
    const auto key = l.prefix + name;
    if (l.model.bytes(key) != size_t(bank_blocks)*w64_format::stride)
        throw std::runtime_error("invalid MXFP4 bank size");
    const auto begun = std::chrono::steady_clock::now();
    const auto* gguf = static_cast<const unsigned char*>(l.model.data(key));
    const auto im = w64_format::image(gguf, experts, base);
    auto* bank = static_cast<unsigned char*>(l.reserve(payload_bytes + im.bytes.size()));
    install(gguf, im, base, bank, l.workspace(scratch_bytes/4));
    static std::atomic<int> banks{0};
    static std::atomic<size_t> device{0};
    const int count = ++banks;
    const size_t total = device += im.bytes.size();
    std::ostringstream o;
    o << describe(key, im, base) << " seconds="
      << std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count()
      << " banks=" << count << " total_raw=" << size_t(bank_blocks)*count << " total_device=" << total << '\n';
    std::cerr << o.str();
    return bank;
}
} // namespace w64
