#pragma once

#include "strata/kernels/iq_kernels.hpp"
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {

// Numerical profile: qwen4-q4k-affine-w4a8-v1. Only original Q4_K GU,
// Qwen4 N2048/FF512. Other original quantization IDs keep their own format.
enum class Qwen4AffineDot : uint32_t { Dot4 = 4, Dot8 = 8 };
constexpr int kQwen4AffineN = 2048;
constexpr int kQwen4AffineFf = 512;
constexpr int kQwen4AffineRows = 1024; // gate rows, then up rows
constexpr int kQwen4AffineGroups = 64;
constexpr size_t kQwen4AffineCodeOffset = 0;
constexpr size_t kQwen4AffineAOffset = 1048576;
constexpr size_t kQwen4AffineBOffset = 1310720;
constexpr size_t kQwen4AffineSumOffset = 1572864;
constexpr size_t kQwen4AffineGuBytes = 1703936;
constexpr size_t kQwen4AffineOriginalGuBytes = 1179648;
static_assert(kQwen4AffineGuBytes-kQwen4AffineOriginalGuBytes == 524288);

// One expert's GU bank, four SoA planes, all offsets divisible by256:
// uint32 codes[1024,64,4], float a[1024,64], float b[1024,64],
// int16 sum_c[1024,64]. Each word packs eight consecutive signed 4-bit values
// c=q-8 (low nibble is the earliest K position). a=d*scale,
// b=round(round(8*a)-round(dmin*min)); sum_c is the exact sum of32 c codes.
// This pure CPU packer reads original native GU bytes and writes only the new
// GU plane. The owner appends the unchanged original down bytes separately.
// Source and destination must not overlap. It requires the complete original
// blob/layout and an exact-size GU destination, and reports errors explicitly.
bool qwen4_affine_pack_gu_v1(const void* original_blob, size_t source_bytes,
                           const NativeExpertLayout& original,
                           void* packed_gu, size_t packed_bytes,
                           std::string& error);

// Runtime [packedGU | unchanged original down]. This validates original
// Q4_K GU/Q5_K down geometry and returns a layout for the explicit down-only
// entry below. It does NOT make the packed GU valid for legacy GU dispatch.
bool qwen4_affine_runtime_layout(const NativeExpertLayout& original,
                                NativeExpertLayout& runtime) noexcept;

// Activations are SoA: uint32 codes[capacity,64,8], float dx[capacity,64],
// int16 sum_x[capacity,64]. Exactly2432B/token, final allocation rounded to256.
// Dot4: eight words of signed bytes. Dot8: four high-plane words, then four
// low-plane words, x=16*h+l+8, h=floor(x/16), l=(x&15)-8. sum_x is exact integer
// sum of the signed A8 codes. dx is the original Q8_1 fp16 scale converted to
// FP32; the rounded native Q8_1 sum field is deliberately not used.
constexpr size_t qwen4_affine_activation_bytes(int capacity) noexcept {
    return capacity>0 && capacity<=65535
        ? (size_t(capacity)*2432+255)&~size_t(255) : 0;
}
struct Qwen4AffineActivationView {
    uint32_t* codes = nullptr;
    float* scale = nullptr;
    int16_t* sum = nullptr;
    int capacity = 0;
};
inline Qwen4AffineActivationView qwen4_affine_activation_view(void* buffer,int capacity) noexcept {
    if(!buffer||!qwen4_affine_activation_bytes(capacity))return {};
    auto* p=static_cast<uint8_t*>(buffer);
    return {reinterpret_cast<uint32_t*>(p),reinterpret_cast<float*>(p+size_t(capacity)*2048),
            reinterpret_cast<int16_t*>(p+size_t(capacity)*2304),capacity};
}

// Exactly the native finite Q8_1 quantization of each32-value input group,
// followed by the representation above. f32 fuses quantize+pack in one launch;
// q81 imports an existing native [rows,64] block_q8_1 image. Both produce the
// same prepared codes/scale/sum for the same finite input. rows<=capacity.
bool qwen4_affine_prepare_f32(const float* input, int rows, void* prepared,
                            int capacity, Qwen4AffineDot dot, void* stream);
bool qwen4_affine_prepare_q81(const void* native_q81, int rows, void* prepared,
                            int capacity, Qwen4AffineDot dot, void* stream);

// Separate planes: gate/up base pointers, row_stride512,column_stride1.
// Native MMQ prefill GU: gate=GU,up=GU+512,row_stride1024,column_stride1.
// Element-interleaved layout: gate=GU,up=GU+1,row_stride1024,column_stride2.
// Strides count floats. All written elements must be disjoint; input/bank and
// output cannot alias. GU output row is the grouped entry index, not ent_dst.
struct Qwen4AffineGuOutput {
    float* gate = nullptr;
    float* up = nullptr;
    int64_t row_stride = 512;
    int column_stride = 1;
};

// packed_group_ptr[g] addresses the runtime expert blob's packedGU base.
// Group plans are device-resident and use native [start[g],start[g+1]) entry
// order. ent_tok maps each grouped entry to an activation row; nullptr means
// expert-major activations already have row=entry (prefill). Caps are fixed
// launch bounds, 1..256 groups and 1..65535 entries. No host count readback.
// New deterministic math: exact dot(c,x); affine=fma(a,float(dot),
// round(b*sum_x)); term=round(dx*affine). Lane i adds group i and i+32,
// then a logical32-lane XOR reduction in order16,8,4,2,1. Dot4 and Dot8 must
// reproduce this same new target. Legacy FP32 intermediate bits are not a gate.
// prepared must be 16-byte aligned; the host entry rejects other pointers
// before any launch. Token/group strides preserve alignment of vector loads.
bool qwen4_affine_gu_grouped(const unsigned long long* packed_group_ptr,
                            const int32_t* group_start, const int32_t* n_groups,
                            const int32_t* ent_tok, int cap_groups, int cap_entries,
                            const void* prepared, int activation_capacity,
                            Qwen4AffineGuOutput output, Qwen4AffineDot dot,
                            void* stream);

// Component-only alternative: stage four grouped activation rows in 10 KiB
// of transposed LDS and share each row among eight output-row logical warps.
// Weights remain in registers across the complete group, as in the retained
// entry above. Arithmetic/order, plan/output layout and lifetime are unchanged.
// prepared must be 16-byte aligned; the host entry rejects other pointers.
// No engine dispatch selects this function until a separate full-model gate.
bool qwen4_affine_gu_grouped_tile4(const unsigned long long* packed_group_ptr,
                                  const int32_t* group_start, const int32_t* n_groups,
                                  const int32_t* ent_tok, int cap_groups, int cap_entries,
                                  const void* prepared, int activation_capacity,
                                  Qwen4AffineGuOutput output, Qwen4AffineDot dot,
                                  void* stream);

// Explicit phase APIs, no mutable global bench phase. SwiGLU reads the same
// strided GU output, visits only active contiguous grouped entries and writes
// native Q8_1 [cap_entries,512/32]. The native expression/finite quantizer are
// retained. Down reads the caller's validated runtime down_off; only original
// Q5_K down with N2048/FF512 is admitted. ent_dst is the original output slot.
bool qwen4_affine_swiglu_q81_grouped(Qwen4AffineGuOutput gu,
                                   const int32_t* group_start, const int32_t* n_groups,
                                   int cap_entries, void* hidden_q81, void* stream);
bool native_qwen4_down_grouped(const NativeExpertLayout& layout,
                              const unsigned long long* group_ptr,
                              const int32_t* group_start, const int32_t* n_groups,
                              const int32_t* ent_dst, int cap_groups,
                              const void* hidden_q81, float* parts, void* stream);

} // namespace strata::kernels
