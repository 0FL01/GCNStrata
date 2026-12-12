#include "gdn_split_wave.cuh"
#include "strata/kernels/gdn_r3.hpp"

void gdn_split_t2(bool front, int mode, const void* weights, const void* xq, float* y, cudaStream_t s) {
    const auto* w = static_cast<const int4*>(weights);
    const auto* d = reinterpret_cast<const half2*>(w + (front ? 12288 * 2048 : 2048 * 4096) / 16);
    const auto* x = static_cast<const Activation*>(xq);
    if (front) {
        if (mode == 3) gdn_split_wave<2048, 3, false, 1><<<1024, 256, 0, s>>>(w, d, x, y, front ? y + 16384 : nullptr);
        else if (mode == 2) gdn_split_wave<2048, 1, false, 2><<<3072, 256, 0, s>>>(w, d, x, y, front ? y + 16384 : nullptr);
        else strata::kernels::gdn_r3_t2(weights, xq, y, y + 16384, s);
    } else {
        if (mode == 3) gdn_split_wave<4096, 1, false, 1><<<512, 256, 0, s>>>(w, d, x, y, front ? y + 16384 : nullptr);
        else if (mode == 2) gdn_split_wave<4096, 1, true, 1><<<512, 256, 0, s>>>(w, d, x, y, front ? y + 16384 : nullptr);
        else gdn_split_wave<4096, 1, false, 4><<<512, 256, 0, s>>>(w, d, x, y, front ? y + 16384 : nullptr);
    }
}
