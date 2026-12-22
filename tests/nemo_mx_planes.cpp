// CPU check of the exponent plane layout: kernel addresses, escapes, bases.
#include "../src/nemo/mx_codec.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
using namespace nemo::mx_planes;

// Addresses as written in the projection kernels: a wave owns pairs of rows,
// a lane reads block lane + j*lanes of rows row and row+1. Two experts.
template<bool Up> static void layout() {
    using S = Shape<Up>;
    constexpr int expert = S::rows*S::blocks;
    std::vector<int> seen(2*expert);
    for (int wave = 0; wave < 2*S::waves; ++wave)
        for (int k = 0; k < 64; ++k) {
            const int row = wave*S::wave_rows + 2*(k/S::lanes), lane = k%S::lanes;
            for (int j = 0; j < S::steps; ++j) for (int r = 0; r < 2; ++r) {
                const int index = (row+r)*S::blocks + lane + j*S::lanes;
                const int s = S::slot(j, r);
                assert(s >= 0 && s < S::groups && index < 2*expert);
                assert(S::logical(wave*S::groups + s, k) == index);
                ++seen[index];
            }
        }
    for (int n : seen) assert(n == 1);
}

// Up wave-striped payload bijection: physical (wave*6 + 2*j + r)*64 + lane
// <-> Shape<true>::logical(wave*6 + 2*j + r, lane), self-contained per wave/chunk.
static void up_stripe_bijection() {
    using S = Shape<true>;
    constexpr int wave_blocks = S::wave_rows * S::blocks;
    static_assert(wave_blocks == 384 && S::groups * 64 == wave_blocks);
    constexpr int expert = S::rows * S::blocks;
    constexpr int test_experts = 2, total = test_experts * expert;
    std::vector<int> seen_logical(total), seen_phys(total);
    for (int wave = 0; wave < test_experts * S::waves; ++wave)
        for (int j = 0; j < S::steps; ++j)
            for (int r = 0; r < 2; ++r) {
                const int g = wave * S::groups + S::slot(j, r);
                const int start = up_stripe_word(wave, j, r, 0);
                for (int lane = 0; lane < 64; ++lane) {
                    const int phys = up_stripe_word(wave, j, r, lane);
                    assert(phys == (wave*6 + 2*j + r)*64 + lane);
                    assert(phys == start + lane);
                    assert(phys >= wave*wave_blocks && phys < (wave + 1)*wave_blocks);
                    const int logical = up_logical_from_stripe(phys);
                    assert(logical == S::logical(g, lane));
                    const int row = wave*16 + 2*(lane / 8) + r, col = j*8 + lane % 8;
                    assert(logical == row*24 + col);
                    assert(logical >= wave*wave_blocks && logical < (wave + 1)*wave_blocks);
                    assert(up_stripe_from_logical(logical) == phys);
                    ++seen_logical[logical];
                    ++seen_phys[phys];
                }
            }
    for (int i = 0; i < total; ++i) {
        assert(seen_logical[i] == 1 && seen_phys[i] == 1);
        assert(up_logical_from_stripe(up_stripe_from_logical(i)) == i);
    }
    constexpr int bank_blocks = 512 * expert, chunk = bank_blocks / 16;
    static_assert(bank_blocks % chunk == 0 && chunk % wave_blocks == 0);
    for (int c = 0; c < 16; ++c) {
        const int base = c * chunk;
        for (int off : {0, 384, chunk - 384})
            for (int local = 0; local < wave_blocks; ++local) {
                const int p = base + off + local;
                const int l = up_logical_from_stripe(p);
                assert(l == base + off + up_logical_from_stripe(local));
                assert(up_stripe_from_logical(l) == p);
                assert(up_stripe_from_logical(p) == base + off + up_stripe_from_logical(local));
            }
    }
}

// Straight per-element encoder: independent of the packed one's base search.
template<bool Up> static size_t escapes(const std::vector<uint8_t>& e, size_t groups, int base) {
    size_t n = 0;
    for (size_t g = 0; g < groups; ++g) {
        bool out = false, top = true;
        for (int k = 0; k < 64; ++k) {
            const int x = int(e[Shape<Up>::logical(int(g), k)]) - base;
            out |= x < 0 || x > 3;
            if (k < 16) top &= x == 3;
        }
        n += out || top;
    }
    return n;
}

template<bool Up> static Image roundtrip(const std::vector<uint8_t>& e, bool search) {
    const size_t groups = e.size()/64;
    const Image image = encode<Up>(e.data(), groups);
    assert(image.groups.size() == groups && image.base >= 1 && image.base <= max_base);
    for (size_t g = 0; g < groups; ++g)
        for (int k = 0; k < 64; ++k) assert(decode(image, g, k) == e[Shape<Up>::logical(int(g), k)]);
    const size_t raw = image.raw.size()/64;
    assert(raw == escapes<Up>(e, groups, image.base));
    if (search) for (int b = 1; b <= max_base; ++b) assert(raw <= escapes<Up>(e, groups, b));
    return image;
}

template<bool Up> static void codec() {
    using S = Shape<Up>;
    std::mt19937 rng(Up ? 1207 : 906);
    for (int base : {1, 119, 120, 251}) for (int rate : {0, 1, 120, 1000}) {
        const int groups = 8*S::groups*S::period;
        std::vector<uint8_t> e(groups*64);
        for (auto& v : e) v = uint8_t(base + rng()%4);
        for (int g = 0; g < groups; ++g) {
            // Exact marker collision, and one lane short of it.
            if (g%16 == 3 || g%16 == 7) for (int k = 0; k < 16; ++k) e[S::logical(g, k)] = uint8_t(base+3);
            if (g%16 == 7) e[S::logical(g, 15)] = uint8_t(base+2);
            if (int(rng()%1000) < rate) {
                constexpr int odd[] = {0, 1, 118, 130, 254, 255};
                e[S::logical(g, int(rng()%64))] = uint8_t(odd[rng()%6]);
            }
        }
        const auto image = roundtrip<Up>(e, true);
        if (!rate) {
            assert(image.base == base && image.raw.size() == size_t(groups)/16*64);
            assert(escaped(image.groups[3]) && !escaped(image.groups[7]));
        }
    }
    const size_t bytes = 2*S::period*64;
    // Constant banks, including codes that no base represents.
    for (int v = 0; v < 256; ++v) {
        const auto image = roundtrip<Up>(std::vector<uint8_t>(bytes, uint8_t(v)), false);
        assert(image.raw.empty() == (v >= 1 && v <= 253));
    }
    std::vector<uint8_t> noise(bytes);
    for (auto& v : noise) v = uint8_t(rng());
    assert(roundtrip<Up>(noise, true).raw.size() == bytes);
}

int main() {
    layout<true>(); layout<false>();
    up_stripe_bijection();
    codec<true>(); codec<false>();
    // plane_scale: selects 2.0/4.0 by lo and 1.0/4.0 by hi, then adds bias.
    for (int base = 1; base <= max_base; ++base) for (int x = 0; x < 4; ++x) {
        const float a = x&1 ? 4.f : 2.f, b = x&2 ? 4.f : 1.f;
        uint32_t i, j;
        std::memcpy(&i, &a, 4); std::memcpy(&j, &b, 4);
        assert(i + j + scale_bias(base) == uint32_t(base+x) << 23);
    }
    std::puts("MX exponent planes: layout, Up stripe bijection, bases, collisions and roundtrip exact");
}
