// CPU-only access to the repository's original Q4_K/Q5_K dequantizers.
#include "strata/artifact/dequant.hpp"
#include <cstddef>

extern "C" int strata_activation_proxy_dequant(int type, const uint8_t* src,
        size_t bytes, float* dst, size_t elements) {
    const size_t block = type == 12 ? 144 : type == 13 ? 176 : 0;
    if (!block || !src || !dst || !elements || elements % 256 ||
        bytes != elements / 256 * block) return 1;
    for (size_t i = 0; i < elements / 256; ++i) {
        if (type == 12) strata::dequantize_q4_K(src + i * block, dst + i * 256);
        else strata::dequantize_q5_K(src + i * block, dst + i * 256);
    }
    return 0;
}
