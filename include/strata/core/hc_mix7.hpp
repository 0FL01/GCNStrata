#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::core {
// Convert in host staging only. Reject any rounding, Inf or NaN, including
// underflow to signed zero. A BF16 normal is (128 + fraction) * 2^(e-134).
inline bool hc_mix7_convert(uint16_t* words, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const unsigned w = words[i], e = (w >> 7) & 255, f = w & 127;
        if (!(w & 0x7fff)) continue; // both signed zeros already match
        if (e < 103 || e > 142) return false;
        unsigned mag;
        if (e >= 113) mag = ((e - 112) << 10) | (f << 3);
        else {
            // Subnormal: FP16 units of 2^-24, with seven extra bits for the exactness test.
            const unsigned scaled = (128 + f) << (e - 103);
            if (scaled & 127) return false;
            mag = scaled >> 7;
        }
        words[i] = uint16_t((w & 0x8000) | mag);
    }
    return true;
}
} // namespace strata::core
