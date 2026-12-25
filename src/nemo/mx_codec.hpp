#pragma once
// H5MX1: physical scale geometry for the single-row and grouped projections.
// This is an in-memory layout. The source remains an ordinary MXFP4 GGUF.
#include <cstddef>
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

// D14 Down tiled single-element layout: 128 rows per tile (64 lanes x 2 adjacent
// rows/lane), 1 byte per (elem, lane) = 64B cache line per element across 128 rows.
// Low nibble holds row 2*k, high nibble holds row 2*k+1.
// Scale waves pair blocks (l, l+64) across the same 128 rows (256 scales/wave),
// keeping the exact H5MX1 byte footprint and escape-table contract.
struct DownTiled {
    static constexpr int rows = 768, blocks = 128;
    static constexpr int lanes = 64, tile_rows = 2 * lanes, row_tiles = rows / tile_rows;
    static constexpr int elems = 32, block_pairs = blocks / 2;
    static constexpr int groups = 4, waves = row_tiles * block_pairs;
    static_assert(row_tiles * tile_rows == rows && block_pairs * 2 == blocks);
    static_assert(waves == Shape<false>::waves && groups * waves * lanes == rows * blocks);

    static constexpr size_t byte_offset(int expert, int rt, int b, int e, int k) {
        return (size_t((expert * row_tiles + rt) * blocks + b) * elems + e) * lanes + k;
    }
    static constexpr int scale_wave(int expert, int rt, int l) {
        return (expert * row_tiles + rt) * block_pairs + l;
    }
    // Logical block index for scale wave w, group j in 0..3 (r=j/2, side=j%2), lane k in 0..63.
    // Matches wave_scales<false>: pair[r][2*side..2*side+1] -> scale[side][r].
    static constexpr int scale_logical(int w, int j, int k) {
        const int expert = w / waves;
        const int rem = w % waves;
        const int rt = rem / block_pairs;
        const int l = rem % block_pairs;
        const int r = j >> 1;
        const int side = j & 1;
        const int row = rt * tile_rows + 2 * k + r;
        const int b = l + side * block_pairs;
        return (expert * rows + row) * blocks + b;
    }
    // Bit-reversed block-pair offsets preserving exact L0..L6 XOR reduction order.
    static constexpr int bitrev3_8(int step) {
        return ((step & 1) << 5) | ((step & 2) << 3) | ((step & 4) << 1);
    }
    static constexpr int bitrev2_16(int step) {
        return ((step & 1) << 5) | ((step & 2) << 3);
    }
};

// 4-bit mask: bit c is 1 iff byte c of v is nonzero.
#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
unsigned nz_mask4(unsigned v) {
    const unsigned b = (v | ((v & 0x7f7f7f7fu) + 0x7f7f7f7fu)) & 0x80808080u;
    return ((b >> 7) * 0x01020408u) >> 24;
}

// Transpose one GGUF payload byte from two adjacent rows (p0=row 2k, p1=row 2k+1)
// into two element-paired bytes: lo_elem (elem m) and hi_elem (elem m+16).
#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
void pack_pair_bytes(unsigned char p0, unsigned char p1,
                     unsigned char& lo_elem, unsigned char& hi_elem) {
    lo_elem = static_cast<unsigned char>((p0 & 0x0fu) | ((p1 & 0x0fu) << 4));
    hi_elem = static_cast<unsigned char>((p0 >> 4) | (p1 & 0xf0u));
}
} // namespace nemo::mx_planes
