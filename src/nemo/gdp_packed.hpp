#pragma once
// Inside q8i. Research ELF: pack GDP q/k/v only, never DSA or the gate.
constexpr int bits = 5;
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
        // A byte in plane i holds bits 7:4 of codes i and i+16.
        // Their remaining bit 3 goes into a separate dword per block.
        for (int i = 0; i < 16; ++i)
            dst[16*j+i] = (q[i] & 0xf0) | (q[i+16] >> 4);
        for (int i = 0; i < 32; ++i)
            dst[16*S+4*j+i%4] |= ((q[i] >> 3) & 1) << (i/4);
    }
    return dst;
}

__device__ __forceinline__ void unpack(const I* w, int j, int S, I& lo, I& hi, float& dw) {
    const I a = w[j];
    const unsigned b = reinterpret_cast<const unsigned*>(w + S)[j];
    dw = __half2float(reinterpret_cast<const __half*>(w + S)[2*S+j]) * 0.125f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = (a[i] & 0xf0f0f0f0u) | ((b << (3-i)) & 0x08080808u);
        hi[i] = ((unsigned(a[i]) << 4) & 0xf0f0f0f0u) | ((b >> (i+1)) & 0x08080808u);
    }
}
