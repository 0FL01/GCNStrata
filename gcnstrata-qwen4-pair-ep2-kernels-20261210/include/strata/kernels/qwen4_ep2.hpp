#pragma once

#include "strata/kernels/iq_kernels.hpp"
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// Permanent EP2 body seam, separate from the retained per-layer EP helpers.
// There is no environment dispatch here: the admitted owner calls these APIs.
constexpr int kQwen4Ep2Experts = 256;
constexpr int kQwen4Ep2Top = 8;
constexpr int kQwen4Ep2Width = 2048;
constexpr int kQwen4Ep2Ff = 512;
constexpr int kQwen4Ep2MaxEntries = 64;

// The existing verifier's native plan layout. cap_entries is in [8,64], a
// multiple of eight, and at least T*8. ptr2/start2 remain unused/empty.
struct Qwen4Ep2PlanView {
    int32_t* counts = nullptr;
    int32_t* start = nullptr;
    int32_t* dst = nullptr;
    int32_t* tok = nullptr;
    unsigned long long* ptr = nullptr;
    int32_t* start2 = nullptr;
};
constexpr bool qwen4_ep2_plan_capacity(int cap_entries) noexcept {
    return cap_entries >= 8 && cap_entries <= kQwen4Ep2MaxEntries && !(cap_entries % 8);
}
constexpr std::size_t qwen4_ep2_plan_ptr_offset(int cap_entries) noexcept {
    return (std::size_t(5 + 3 * cap_entries) + 1) & ~std::size_t(1);
}
constexpr std::size_t qwen4_ep2_plan_i32(int cap_entries) noexcept {
    return qwen4_ep2_plan_capacity(cap_entries)
        ? qwen4_ep2_plan_ptr_offset(cap_entries) + 5 * std::size_t(cap_entries) + 1 : 0;
}
inline Qwen4Ep2PlanView qwen4_ep2_plan_view(int32_t* plan, int cap_entries) noexcept {
    if (!plan || !qwen4_ep2_plan_capacity(cap_entries)) return {};
    const auto po = qwen4_ep2_plan_ptr_offset(cap_entries);
    return {plan, plan + 4, plan + 5 + cap_entries, plan + 5 + 2 * cap_entries,
            reinterpret_cast<unsigned long long*>(plan + po), plan + po + 4 * cap_entries};
}

// Device ids[T,8], pointer table[256], plan and sticky plan_error. Every owned
// expert (id&1 == parity) has a complete native blob address; foreign pointers
// are ignored. Groups retain first-seen expert order, entries ascending original
// token/top-k order; dst is always t*8+slot, tok is t. No host count readback.
// An invalid route (including a foreign invalid id) or missing owned pointer
// empties the entire plan and sets sticky bits 1/2. The caller must reject that
// window and explicitly reset plan_error before a new operation.
// false means invalid static arguments/scope and launches no work.
bool qwen4_ep2_plan(const int32_t* ids, int T, const unsigned long long* expert_ptr,
                   int parity, int32_t* plan, int cap_entries,
                   uint32_t* plan_error, void* stream);

// Native GU/SwiGLU/Q8_1/down with the filtered plan. Original mixed formats,
// full K and full output rows are retained; only owned canonical part rows are
// written. x_q8_1 is [T,2048/32] native blocks, parts is [T,8,2048].
// Scratch is native_expert_scratch_bytes(T*8,512), initialized to zero once on
// allocation: native separate SwiGLU also visits inactive capacity rows, but
// only active grouped rows may feed down. Inactive parts must never be read.
// plan_capacity may exceed T*8; its offsets still refer to the supplied layout.
bool qwen4_ep2_experts(const NativeExpertLayout& layout, int32_t* plan,
                      int plan_capacity, int T, const void* x_q8_1,
                      void* scratch, float* parts, void* stream);

// Explicit numerical target v1, NOT the exact original ordered top-8 target.
// parts[T,8,2048] is sparse by ownership, ids/weights[T,8] are canonical. For
// each feature: first owned raw part * weight rounds once, then fmaf in ascending
// local slot order. No owned slots emits +0. No ZADD, gating or shared term here.
// T is in [1,65535], so it may exceed eight for the corresponding prefill
// arithmetic. ids must contain valid router ids in [0,255]. All inputs and
// output are device-resident; output must be disjoint, stream nonnull.
bool qwen4_ep2_partial_reduce_v1(const float* parts, const int32_t* ids,
                               const float* weights, float* partial,
                               int T, int parity, void* stream);

// Exactly round(p0+p1), then round(sum+shared), in parity order 0 then 1.
// shared has already received the native shared gate. It may be null for a
// component oracle. For the exact control, instead gather every owned raw part
// into its canonical slot and call unchanged native_moe_combine_multi.
bool qwen4_ep2_partial_finish_v1(const float* parity0, const float* parity1,
                               const float* shared, float* output,
                               int T, void* stream);

} // namespace strata::kernels
