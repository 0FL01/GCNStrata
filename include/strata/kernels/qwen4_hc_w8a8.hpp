#pragma once
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/qwen4_hc_w8a8_quant.hpp"

namespace strata::kernels {
// w_down/up/inject refer to typed HC W8A8 planar code+FP32 scale banks. All
// other FusedGrArgs fields retain their FP32 contract. Optional q8_mixed is
// the original native Q8_1 consumer image, never HC's activation format.
bool qwen4_hc_w8a8_read_multi(const FusedGrArgs*,int rows,void* scratch,
                            std::size_t bytes,void* stream);
void qwen4_hc_w8a8_read_batch(const FusedGrArgs&,int rows,uint16_t* bf16_image,
                            uint16_t* fp16_image,void* scratch,std::size_t bytes,void* stream);
} // namespace strata::kernels
