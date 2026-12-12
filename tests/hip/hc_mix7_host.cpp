// CPU-only conversion test. Check even the BF16 patterns absent from the model.
#include "strata/core/hc_mix7.hpp"
#include <bit>
#include <cstdio>

int main() {
    unsigned exact = 0, sub = 0;
    for (unsigned w = 0; w < 65536; ++w) {
        const float x = std::bit_cast<float>(uint32_t(w << 16));
        const _Float16 h = static_cast<_Float16>(x);
        const bool ok = (w & 0x7f80) != 0x7f80 && std::bit_cast<uint32_t>(float(h)) == (w << 16);
        uint16_t data[] = {0x8000, 0x3f80, uint16_t(w)};
        if (strata::core::hc_mix7_convert(data, 3) != ok ||
            (ok && (data[0] != 0x8000 || data[1] != 0x3c00 || data[2] != std::bit_cast<uint16_t>(h)))) {
            std::fprintf(stderr, "FAIL hc_mix7 BF16=%04x\n", w);
            return 1;
        }
        exact += ok;
        sub += ok && (data[2] & 32767) && (data[2] & 32767) < 1024;
    }
    std::printf("PASS hc_mix7 patterns=65536 exact=%u subnormal=%u rejected=%u\n", exact, sub, 65536-exact);
}
