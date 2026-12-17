#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace plane63_check {

inline void check(const std::vector<std::uint8_t>& raw, const std::vector<std::uint8_t>& packed,
                  int mode) {
    constexpr std::size_t tile = 4352, stride = 768 * tile;
    if (mode < 1 || mode > 3 || raw.empty() || raw.size() % stride || packed.size() != raw.size())
        throw std::runtime_error("plane63: invalid mode or expert bank size");

    // Round magnitudes to nearest, ties to even, then saturate the signed code.
    struct Code { int power, q4, q6, err4, gain; };
    constexpr auto table = [] {
        std::array<Code, 256> codes{};
        for (int i = 0; i < 256; ++i) {
            const int x = i < 128 ? i : i - 256;
            const auto quant = [x](int step) {
                const int a = x < 0 ? -x : x;
                int n = a / step;
                const int twice = 2 * (a % step);
                n += twice > step || (twice == step && (n & 1));
                return std::clamp((x < 0 ? -n : n) * step, -128, 128 - step);
            };
            const int q4 = quant(16), q6 = quant(4);
            const int e4 = (x - q4) * (x - q4), e6 = (x - q6) * (x - q6);
            codes[i] = {x * x, q4 & 255, q6 & 255, e4, e4 - e6};
        }
        return codes;
    }();

    struct Stats { double power{}, error{}; std::size_t mismatched{}; } stats[2]{};
    for (std::size_t off = 0; off < raw.size(); off += tile) {
        auto& s = stats[(off / tile) % 768 >= 512];
        const auto* out = packed.data() + off;
        for (int p = 0; p < 64; ++p) {
            for (int h = 0; h < 2; ++h) {
                const int b = (p / 4) * 8 + p % 4 + h * 4;
                const auto* block = raw.data() + off + 34 * b;
                const auto* scale = out + 3072 + 4 * p + 2 * h;
                bool bad = scale[0] != block[0] || scale[1] != block[1];
                // Only d² enters the norms; preserve the sign bit in the byte check above.
                const int bits = block[0] | (block[1] << 8), exp = (bits >> 10) & 31;
                if (exp == 31) throw std::runtime_error("plane63: nonfinite Q8_0 scale");
                const double d = std::ldexp((bits & 1023) + (exp ? 1024 : 0), exp ? exp - 25 : -24);
                int power = 0, error = 0;
                for (int r = 0; r < 4; ++r) {
                    const int t = 4 * p + r;
                    const auto* patch = out + 2048 + 4 * t;
                    for (int k = 0; k < 2; ++k) {
                        const int g = 2 * h + k;
                        const auto* core = out + 8 * t + 4 * k;
                        const auto* qs = block + 2 + 8 * r + 4 * k;
                        int best = -1, sparse = 0;
                        for (int i = 0; i < 4; ++i) {
                            const auto& c = table[qs[i]];
                            power += c.power;
                            error += c.err4;
                            const int nibble = (core[i] >> (4 * h)) & 15;
                            if (mode == 1) {
                                const int low = (patch[i] >> (2 * g)) & 3;
                                bad |= (16 * nibble + 4 * low) != c.q6;
                                error -= c.gain;
                            } else {
                                bad |= 16 * nibble != c.q4;
                                if (c.gain > best) {
                                    best = c.gain;
                                    sparse = c.q6 | i;
                                }
                            }
                        }
                        if (mode == 2) {
                            bad |= patch[g] != sparse;
                            error -= best;
                        }
                    }
                }
                s.mismatched += bad;
                s.power += d * d * power;
                s.error += d * d * error;
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        const auto& s = stats[i];
        std::printf("plane63 mode=%d %s rel_l2=%.9g mismatched=%zu (Q8_0 blocks)\n",
                    mode, i ? "Down" : "GU", s.power ? std::sqrt(s.error / s.power) : 0., s.mismatched);
    }
    if (stats[0].mismatched || stats[1].mismatched)
        throw std::runtime_error("plane63: packed bank mismatch");
}

} // namespace plane63_check
