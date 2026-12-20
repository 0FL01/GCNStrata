#pragma once
// Inside q8i. Research ELF: pack GDP q/k/v only, never DSA or the gate.
constexpr int bits = 6;
constexpr int code_bytes = 4 * bits;
struct RawBlock { __half d; signed char q[32]; };
static_assert(sizeof(RawBlock) == 34);
inline std::vector<unsigned char> pack_gdp(const void* raw, size_t bytes) {
    const size_t S = bytes / 34;
    std::vector<unsigned char> dst(S * (code_bytes + 2));
    constexpr int levels = (1 << (bits - 1)) - 1;
    for (size_t j = 0; j < S; ++j) {
        RawBlock b;
        std::memcpy(&b, static_cast<const unsigned char*>(raw) + j * 34, 34);
        const float d = __half2float(b.d);
        float m = 0;
        for (auto v : b.q) m = std::max(m, std::fabs(d * v));
        const __half hs = __float2half(m > 0 ? m / levels : 1.f);
        const float s = __half2float(hs);
        std::memcpy(dst.data() + code_bytes * S + 2 * j, &hs, 2);
        unsigned char q[32];
        for (int i = 0; i < 32; ++i) {
            int v = s ? int(std::lrint(d * b.q[i] / s)) : 0;
            q[i] = std::clamp(v, -levels, levels) * (1 << (8 - bits));
        }
        // Four primary dwords + two secondary. Each group of three
        // bytes carries the fourth code in its spare low bit pairs.
        for (int i = 0; i < 8; ++i) {
            dst[16*j+i] = q[i] | ((q[i+24] >> 2) & 3);
            dst[16*j+i+8] = q[i+8] | ((q[i+24] >> 4) & 3);
            dst[16*S+8*j+i] = q[i+16] | (q[i+24] >> 6);
        }
    }
    return dst;
}

__device__ __forceinline__ void unpack(const I* w, int j, int S, I& lo, I& hi, float& dw) {
    using Pair = unsigned __attribute__((ext_vector_type(2)));
    const I a = w[j];
    const Pair b = reinterpret_cast<const Pair*>(w + S)[j];
    // Codes are signed bytes shifted left two; fold 1/4 into the FP32
    // weight scale (exact power of two, not rounded back to half).
    dw = __half2float(reinterpret_cast<const __half*>(w + S)[4*S+j]) * 0.25f;
    lo = a & int(0xfcfcfcfcu);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        hi[i] = b[i] & 0xfcfcfcfcu;
        hi[i+2] = ((a[i] & 0x03030303u) << 2) | ((a[i+2] & 0x03030303u) << 4) | ((b[i] & 0x03030303u) << 6);
    }
}
