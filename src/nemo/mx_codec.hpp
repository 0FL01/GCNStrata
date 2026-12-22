#pragma once
// H5MX1: physical scale geometry for the single-row and grouped projections.
// This is an in-memory layout. The source remains an ordinary MXFP4 GGUF.
#include <cstdint>

namespace nemo::mx_planes {
template<bool Up> struct Shape {
    static constexpr int rows = Up ? 4096 : 768, blocks = Up ? 24 : 128;
    // Lanes per output row; every lane owns two adjacent rows.
    static constexpr int lanes = Up ? 8 : 64, steps = blocks/lanes;
    static constexpr int groups = 2*steps, wave_rows = 2*(64/lanes), waves = rows/wave_rows;
    static_assert(groups*waves*64 == rows*blocks);

    // Group within its wave for block step j of row r (0 or 1) of the pair.
    static constexpr int slot(int j, int r) { return Up ? 2*j + r : 2*r + j; }
    // Bank index of lane k in group g. Holds across expert boundaries.
    static constexpr int logical(int g, int k) {
        return Up ? (g/6*16 + 2*(k/8) + g%2)*24 + (g%6/2)*8 + k%8 : g*64 + k;
    }
};

// Up: 24 blocks per output row. The first two 8-block stripes are
// interleaved as nibbles. The third shares a word with the FP32 base.
struct UpRow { unsigned a, b; };
static_assert(sizeof(UpRow)==8);
#ifdef __HIPCC__
__host__ __device__
#endif
inline bool pack_row(const unsigned char* src, UpRow& row) {
    unsigned low = 255, high = 0;
#pragma unroll
    for (int j = 0; j < 24; ++j) {
        if (src[j]<low) low = src[j];
        if (src[j]>high) high = src[j];
    }
    if (!low || high > 254 || high-low > 3) return false;
    row = {0, low << 23};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        row.a |= ((src[j]-low) | ((src[j+8]-low)<<2)) << (4*j);
        row.b |= (src[j+16]-low) << (2*j);
    }
    return true;
}

// Down: four consecutive groups of 64, two bit masks per group. The
// first mask's low word doubles as the whole-wave escape marker.
constexpr unsigned marker = 0x9e3779b9u;
constexpr unsigned scale_bias(unsigned base) { return (base << 23) - 0x7f800000u; }
} // namespace nemo::mx_planes
