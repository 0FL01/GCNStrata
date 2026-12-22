#pragma once
// Lossless two-plane layout of the MXFP4 block exponents (E8M0). No HIP here:
// shared by the loader, the projection kernels (constexpr layout) and tests.
//
// A group is the 64 exponents read by one wave with one instruction in the
// projection kernels. Its 16 bytes are two lane masks with
//     exponent[k] = base + lo[k] + 2*hi[k],   one base per bank.
// A group which does not fit, or whose first 16 lanes all equal base+3, is
// the marker (low 16 bits of both masks set); hi >> 16 then indexes 64-byte
// groups of raw exponents, in lane order.
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nemo::mx_planes {
struct Group { std::uint64_t lo, hi; };
static_assert(sizeof(Group) == 16);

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
    // logical(g + period, k) == logical(g, k) + period*64
    static constexpr int period = Up ? 6 : 1;
};

static_assert(Shape<true>::groups == 6 && Shape<true>::wave_rows == 16 &&
              Shape<true>::blocks == 24 && Shape<true>::lanes == 8);

// Wave-striped Up payload order: each wave (16 rows x 24 blocks = 384 blocks)
// stores 6 contiguous 64x16B segments, one per (j, r) load across the wave.
constexpr int up_stripe_word(int wave, int j, int r, int lane) {
    return (wave*6 + 2*j + r)*64 + lane;
}
constexpr int up_logical_from_stripe(int word) {
    return Shape<true>::logical(word / 64, word % 64);
}
constexpr int up_stripe_from_logical(int index) {
    const int wave = index / 384, local = index % 384;
    const int row = local / 24, col = local % 24;
    return up_stripe_word(wave, col / 8, row & 1, (row >> 1)*8 + col % 8);
}

// Every code of a base stays a finite E8M0 value; 0 and 255 are always raw.
constexpr int max_base = 251;
// See plane_scale in mx_planes.hpp: cancels the offsets of its two selects.
constexpr std::uint32_t scale_bias(int base) { return (std::uint32_t(base) << 23) - 0x7f800000u; }
constexpr bool escaped(Group g) { return (g.lo & g.hi & 0xffffu) == 0xffffu; }

struct Image {
    int base = 1;
    std::vector<Group> groups;
    std::vector<std::uint8_t> raw;
};

inline std::uint8_t decode(const Image& image, std::size_t g, int k) {
    const Group p = image.groups.at(g);
    if (escaped(p)) return image.raw.at(std::size_t(p.hi >> 16)*64 + k);
    return std::uint8_t(image.base + int((p.lo >> k) & 1) + 2*int((p.hi >> k) & 1));
}

// e holds count*64 exponents in GGUF block order.
template<bool Up>
Image encode(const std::uint8_t* e, std::size_t count) {
    constexpr int period = Shape<Up>::period;
    if (!count || count % period) throw std::runtime_error("invalid MX plane extent");
    std::array<std::array<int,64>,period> at{};
    for (int p = 0; p < period; ++p)
        for (int k = 0; k < 64; ++k) at[p][k] = Shape<Up>::logical(p, k);
    std::uint8_t v[64];
    auto gather = [&](std::size_t g) {
        const auto* src = e + g/period*period*64;
        const auto& index = at[g%period];
        for (int k = 0; k < 64; ++k) v[k] = src[index[k]];
    };

    // Difference array over bases: a group fits every base in [max-3, min].
    std::array<long,257> cover{};
    for (std::size_t g = 0; g < count; ++g) {
        gather(g);
        int lo = v[0], hi = v[0];
        for (int k = 1; k < 64; ++k) {
            lo = v[k] < lo ? v[k] : lo;
            hi = v[k] > hi ? v[k] : hi;
        }
        const int first = hi > 4 ? hi-3 : 1, last = lo < max_base ? lo : max_base;
        if (first > last) continue;
        ++cover[first]; --cover[last+1];
        // Marker collision, only possible at base == max-3.
        bool top = first == hi-3;
        for (int k = 0; k < 16; ++k) top = top && v[k] == hi;
        if (top) { --cover[first]; ++cover[first+1]; }
    }
    Image out;
    long fit = 0, best = -1;
    for (int b = 1; b <= max_base; ++b) {
        fit += cover[b];
        if (fit > best) { best = fit; out.base = b; }
    }

    out.groups.reserve(count);
    out.raw.reserve((count - std::size_t(best))*64);
    for (std::size_t g = 0; g < count; ++g) {
        gather(g);
        Group p{0, 0};
        unsigned over = 0;
        for (int k = 0; k < 64; ++k) {
            const unsigned x = unsigned(v[k]) - unsigned(out.base);
            over |= x;
            p.lo |= std::uint64_t(x & 1) << k;
            p.hi |= std::uint64_t((x >> 1) & 1) << k;
        }
        if (over > 3 || escaped(p)) {
            p = {0xffffu, 0xffffu | (std::uint64_t(out.raw.size()/64) << 16)};
            out.raw.insert(out.raw.end(), v, v+64);
        }
        out.groups.push_back(p);
    }
    if (out.raw.size() != (count - std::size_t(best))*64) throw std::runtime_error("MX plane escape count");
    return out;
}
} // namespace nemo::mx_planes
