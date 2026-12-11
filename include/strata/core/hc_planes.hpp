#pragma once
#include "strata/core/weights.hpp"
#include "strata/kernels/fused_gr.hpp"
#include <vector>
#include <cstdlib>
#include <cstring>

namespace strata::core::hc_planes {
enum Mode { Off, A16, A8Down, Invalid };
inline Mode mode() {
    static const Mode m = [] {
        const char* v = std::getenv("STRATA_Q4_HC_PLANES");
        if (!v || !std::strcmp(v,"0")) return Off;
        if (!std::strcmp(v,"a16")) return A16;
        if (!std::strcmp(v,"a8down")) return A8Down;
        return Invalid;
    }();
    return m;
}
inline const char* identity(Mode m=mode()) {
    return m==A16 ? "hc_g32_wave64_a16_a16_v1" : "hc_g32_wave64_a8_a16_v1";
}
// Only after GGUF directory/span, type and exact shape validation. Do not
// publish even a partial image for a malformed G32 scale.
inline bool split_q8(const uint8_t* src, size_t blocks, std::vector<uint8_t>& out) {
    std::vector<uint8_t> image(blocks*34);
    for (size_t j=0; j<blocks; ++j) {
        if ((src[34*j+1]&0x7c)==0x7c) return false;
        std::memcpy(image.data()+32*j,src+34*j+2,32);
        std::memcpy(image.data()+32*blocks+2*j,src+34*j,2);
    }
    image.swap(out);
    return true;
}
// All rows contiguous, R_out == R. Scratch is rows * 8192 floats, private to
// the current stream/group. No fused Q8_1 claim: use the normal consumer.
enum class Site { Scalar, Verify, Prompt };
bool read(const kernels::FusedGrArgs& a, const WeightRef& down, const WeightRef& inject,
          const WeightRef& up, float* scratch, int rows, Site site, uint16_t* bf,
          uint16_t* fp16, void* stream, std::string& err);
} // namespace strata::core::hc_planes
