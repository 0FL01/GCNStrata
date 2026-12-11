#include "strata/kernels/qwen4_ep2.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels {
namespace {
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)

// The native resident_plan prefix algorithm, filtered before the group scan.
// One thread owns an original route. Both logical 32-lane warps participate,
// including inactive/foreign routes, so every group prefix remains defined.
__global__ void __launch_bounds__(64) plan_kernel(
        const int32_t* __restrict__ ids, int entries,
        const unsigned long long* __restrict__ expert_ptr, int parity,
        int32_t* __restrict__ plan, int capacity, volatile uint32_t* error) {
    __shared__ int32_t route[64], exclusive[64], warp_total[2];
    __shared__ uint32_t bad;
    const int tid = threadIdx.x;
    if (tid == 0) bad = 0;
    __syncthreads();
    int eid = -1;
    unsigned long long ptr = 0;
    bool owned = false;
    if (tid < entries) {
        eid = ids[tid];
        route[tid] = eid;
        if (eid < 0 || eid >= kQwen4Ep2Experts) atomicOr(&bad, 1u);
        else if ((eid & 1) == parity) {
            owned = true;
            ptr = expert_ptr[eid];
            if (!ptr) atomicOr(&bad, 2u);
        }
    }
    __syncthreads();
    int32_t* start = plan + 4;
    int32_t* dst = start + capacity + 1;
    int32_t* tok = dst + capacity;
    const int po = (6 + 3 * capacity) & ~1;
    auto* pointers = reinterpret_cast<unsigned long long*>(plan + po);
    int32_t* start2 = plan + po + 4 * capacity;
    if (bad) {
        if (tid == 0) {
            plan[0] = plan[1] = plan[2] = plan[3] = 0;
            start[0] = start2[0] = 0;
            *error = *error | bad;
            __threadfence_system();
        }
        return;
    }
    int first = tid, rank = 0, count = 0;
    if (owned) {
        for (int j = 0; j < entries; ++j) {
            if (route[j] != eid) continue;
            if (j < first) first = j;
            if (j < tid) ++rank;
            ++count;
        }
    }
    const bool is_first = owned && first == tid;
    const int packed = is_first ? ((count << 16) | 1) : 0;
    const int lane = tid & 31, warp = tid >> 5;
    int prefix = packed;
#pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        const int previous = __shfl_up_sync(0xffffffffu, prefix, delta, 32);
        if (lane >= delta) prefix += previous;
    }
    exclusive[tid] = prefix - packed;
    if (lane == 31) warp_total[warp] = prefix;
    __syncthreads();
    if (is_first) {
        const int before = exclusive[tid] + (warp ? warp_total[0] : 0);
        const int group = before & 0xffff;
        pointers[group] = ptr;
        start[group] = before >> 16;
    }
    if (owned) {
        const int before = exclusive[first] + (first >= 32 ? warp_total[0] : 0);
        const int row = (before >> 16) + rank;
        dst[row] = tid;
        tok[row] = tid / kQwen4Ep2Top;
    }
    if (tid == 0) {
        const int total = warp_total[0] + warp_total[1];
        const int groups = total & 0xffff, rows = total >> 16;
        start[groups] = rows;
        start2[0] = rows;
        plan[0] = groups;
        plan[1] = rows;
        plan[2] = plan[3] = 0;
    }
}

__global__ void partial_reduce_kernel(
        const float* __restrict__ parts, const int32_t* __restrict__ ids,
        const float* __restrict__ weights, float* __restrict__ partial, int parity) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kQwen4Ep2Width) return;
    const int route_base = t * kQwen4Ep2Top;
    const auto part_base = int64_t(route_base) * kQwen4Ep2Width + c;
    float sum = 0.0f;
    bool first = true;
#pragma unroll
    for (int slot = 0; slot < kQwen4Ep2Top; ++slot) {
        if ((ids[route_base + slot] & 1) != parity) continue;
        const float p = parts[part_base + int64_t(slot) * kQwen4Ep2Width];
        const float w = weights[route_base + slot];
        if (first) {
            sum = __fmul_rn(p, w);
            first = false;
        } else sum = __fmaf_rn(p, w, sum);
    }
    partial[int64_t(t) * kQwen4Ep2Width + c] = sum;
}

__global__ void partial_finish_kernel(
        const float* __restrict__ p0, const float* __restrict__ p1,
        const float* __restrict__ shared, float* __restrict__ output) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kQwen4Ep2Width) return;
    const auto i = int64_t(blockIdx.y) * kQwen4Ep2Width + c;
    float sum = __fadd_rn(p0[i], p1[i]);
    if (shared) sum = __fadd_rn(sum, shared[i]);
    output[i] = sum;
}

bool valid_layout(const NativeExpertLayout& L) {
    if (L.n_embd != kQwen4Ep2Width || L.n_ff != kQwen4Ep2Ff ||
        !native_expert_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff)) return false;
    const auto native = native_expert_layout(L.gu_type, L.d_type, L.n_embd, L.n_ff);
    return L.gu_row == native.gu_row && L.d_row == native.d_row &&
        L.up_off == native.up_off && L.down_off == native.down_off &&
        L.bytes == native.bytes && L.tail_off == native.tail_off;
}
bool tokens_ok(int T) { return T > 0 && T <= 65535; }
#endif
} // namespace

bool qwen4_ep2_plan(const int32_t* ids, int T, const unsigned long long* expert_ptr,
                   int parity, int32_t* plan, int cap_entries,
                   uint32_t* plan_error, void* stream) {
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    if (!ids || !expert_ptr || !plan || !plan_error || !stream || T < 1 || T > 8 ||
        parity < 0 || parity > 1 || !qwen4_ep2_plan_capacity(cap_entries) ||
        cap_entries < T * kQwen4Ep2Top || (reinterpret_cast<uintptr_t>(plan) & 7u)) return false;
    plan_kernel<<<1,64,0,static_cast<cudaStream_t>(stream)>>>(
        ids, T * kQwen4Ep2Top, expert_ptr, parity, plan, cap_entries, plan_error);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}

bool qwen4_ep2_experts(const NativeExpertLayout& layout, int32_t* plan,
                      int plan_capacity, int T, const void* x_q8_1,
                      void* scratch, float* parts, void* stream) {
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    if (!plan || !x_q8_1 || !scratch || !parts || !stream || T < 1 || T > 8 ||
        !qwen4_ep2_plan_capacity(plan_capacity) || plan_capacity < T * kQwen4Ep2Top ||
        (reinterpret_cast<uintptr_t>(plan) & 7u) || !valid_layout(layout)) return false;
    const auto p = qwen4_ep2_plan_view(plan, plan_capacity);
    const int entries = T * kQwen4Ep2Top;
    native_expert_grouped(layout, p.ptr, p.start, p.counts, p.dst, p.tok,
                         entries, entries, x_q8_1, scratch, parts, stream);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}

bool qwen4_ep2_partial_reduce_v1(const float* parts, const int32_t* ids,
                               const float* weights, float* partial,
                               int T, int parity, void* stream) {
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    if (!parts || !ids || !weights || !partial || !stream || !tokens_ok(T) ||
        parity < 0 || parity > 1 || parts == partial || weights == partial) return false;
    partial_reduce_kernel<<<dim3(kQwen4Ep2Width/256,unsigned(T)),256,0,static_cast<cudaStream_t>(stream)>>>(
        parts, ids, weights, partial, parity);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}

bool qwen4_ep2_partial_finish_v1(const float* parity0, const float* parity1,
                               const float* shared, float* output,
                               int T, void* stream) {
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    if (!parity0 || !parity1 || !output || !stream || !tokens_ok(T) ||
        output == parity0 || output == parity1 || output == shared) return false;
    partial_finish_kernel<<<dim3(kQwen4Ep2Width/256,unsigned(T)),256,0,static_cast<cudaStream_t>(stream)>>>(
        parity0, parity1, shared, output);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}

} // namespace strata::kernels
