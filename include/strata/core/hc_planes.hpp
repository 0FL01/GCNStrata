#pragma once
#include "strata/core/weights.hpp"
#include "strata/kernels/fused_gr.hpp"
#include <vector>
#include <cstdlib>
#include <cstring>

namespace strata::core::hc_planes {
enum Mode { Off, DecodeA16, Invalid };
inline Mode parse(const char* v) {
    if (!v || !std::strcmp(v,"0")) return Off;
    return !std::strcmp(v,"decode-a16") ? DecodeA16 : Invalid;
}
inline Mode mode() {
    static const Mode m=parse(std::getenv("STRATA_Q4_HC_PLANES"));
    return m;
}
inline const char* identity() { return "hc_prompt_r6_hpa_decode_g32_wave64_a16_stripe_v3"; }

// Both activation planes and each Down/Inject row: [half][group][byte].
// Scales and Up keep their original group order.
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr int stripe(int i) {
    return (i/8192)*8192 + ((i>>4)&1)*4096 + ((i%8192)>>5)*16 + (i&15);
}
struct Group { int width, groups, count; };
constexpr Group next_group(int left) {
    const int width=left>=4 ? 4 : left;
    return {width,left/width,(left/width)*width};
}
// After GGUF directory/span and type validation. No partial publication.
inline bool split_q8(const uint8_t* src, int k, int rows, std::vector<uint8_t>& out) {
    if (!src || !(k==8192 ? (rows==256 || rows==4) : k==256 && rows==8192)) return false;
    const int blocks=k*rows/32;
    std::vector<uint8_t> image(blocks*34);
    for (int j=0; j<blocks; ++j) {
        if ((src[34*j+1]&0x7c)==0x7c) return false;
        if (k==8192) {
            for (int b : {0,16}) std::memcpy(image.data()+stripe(32*j+b),src+34*j+2+b,16);
        } else std::memcpy(image.data()+32*j,src+34*j+2,32);
        std::memcpy(image.data()+32*blocks+2*j,src+34*j,2);
    }
    image.swap(out);
    return true;
}
// All rows contiguous, R_out == R. Scratch is rows * 8192 floats, private to
// the current stream/group. No fused Q8_1 claim: use the normal consumer.
enum class Site { Scalar, Verify };
constexpr bool valid_rows(Site site, int rows) {
    return site == Site::Scalar ? rows == 1 : site == Site::Verify && rows >= 1 && rows <= 8;
}
inline bool prompt_profile(const char* hc, const char* hpa, int64_t chunk) {
    return hc && !std::strcmp(hc,"1") && hpa && !std::strcmp(hpa,"1") && (chunk==2560 || chunk==4096);
}
bool read(const kernels::FusedGrArgs& a, const WeightRef& down, const WeightRef& inject,
          const WeightRef& up, float* scratch, int rows, Site site,
          void* stream, std::string& err);
} // namespace strata::core::hc_planes
