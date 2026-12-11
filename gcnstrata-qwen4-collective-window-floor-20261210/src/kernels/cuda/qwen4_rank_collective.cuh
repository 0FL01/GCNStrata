#pragma once
#include "strata/kernels/qwen4_rank_partition.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels::qwen4_rank_collective {
// Transport only. Payload words, whole-Q8 block maps and per-phase inbox
// ownership are unchanged. Each invocation is exactly one block.
constexpr int Threads = 256, MaxLocalWords = 4096, MaxFullWords = 16384;
constexpr unsigned long long WaitNs = 5000000000ull;
struct Pointers { uint32_t* at[4]{}; };
enum class Kind : int { Columns, GdnQ81, LinearQ81 };
struct Layout { Kind kind; int rows, columns, rank; };
inline bool valid(Layout p) {
    if (p.rank < 0 || p.rank > 3 || p.rows < 1) return false;
    if (p.kind == Kind::Columns) return p.rows <= 8 && (p.columns == 256 || p.columns == 2048);
    if (p.kind == Kind::GdnQ81) return p.rows <= 8 && p.columns == 4096;
    return p.kind == Kind::LinearQ81 && p.columns == 512 && p.rows <= 64 && (p.rows <= 8 || p.rows % 8 == 0);
}
inline int full_words(Layout p) {
    return p.rows * (p.kind == Kind::Columns ? p.columns : p.kind == Kind::GdnQ81 ? 128 * 9 : 16 * 9);
}
inline int local_words(Layout p) { return full_words(p) / 4; }
inline bool aligned(const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 3u) == 0; }
inline bool complete(Pointers p) { for (auto v : p.at) if (!aligned(v)) return false; return true; }

#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
__device__ __forceinline__ void error(uint32_t* control, uint32_t code) {
    *(volatile uint32_t*)(control + 2) = code; __threadfence_system();
}
__device__ __forceinline__ int offset(Layout p, int i) {
    if (p.kind == Kind::Columns) {
        const int count = p.columns / 4;
        return (i / count) * p.columns + p.rank * count + i % count;
    }
    if (p.kind == Kind::LinearQ81) return (i / 36) * 144 + p.rank * 36 + i % 36;
    return (i / 288) * 1152 + Qwen4GdnPartition::q8_block(p.rank, (i % 288) / 9) * 9 + i % 9;
}
__global__ void publish_kernel(const uint32_t* input, Pointers target, Pointers flags,
                               uint32_t* control, Layout layout, int words) {
    __shared__ uint32_t epoch;
    __shared__ bool active;
    if (threadIdx.x == 0) {
        epoch = *(const volatile uint32_t*)control;
        active = epoch != 0 && !*(const volatile uint32_t*)(control + 1) &&
                 !*(const volatile uint32_t*)(control + 2);
        if (!epoch) error(control, 8);
        else if (*(const volatile uint32_t*)(control + 1)) error(control, 4);
    }
    __syncthreads();
    if (!active) return;
    for (int i = threadIdx.x; i < words; i += Threads) {
        const int at = offset(layout, i);
        const uint32_t value = input[layout.kind == Kind::Columns ? at : i];
        for (int peer = 0; peer < 4; ++peer) ((volatile uint32_t*)target.at[peer])[at] = value;
    }
    // Every writing thread commits its own stores before the CTA barrier.
    // A thread0-only fence cannot replace these per-writer system fences.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int peer = 0; peer < 4; ++peer) *(volatile uint32_t*)flags.at[peer] = epoch;
        __threadfence_system();
    }
}
__device__ __forceinline__ bool wait(Pointers flags, uint32_t* control, unsigned long long budget_ns) {
    const uint32_t epoch = *(const volatile uint32_t*)control;
    if (!epoch) { error(control, 8); return false; }
    const auto first = wall_clock64();
    for (;;) {
        if (*(const volatile uint32_t*)(control + 1)) { error(control, 4); return false; }
        if (*(const volatile uint32_t*)(control + 2)) return false;
        bool done = true;
        for (int peer = 0; peer < 4; ++peer) {
            const uint32_t seen = *(const volatile uint32_t*)flags.at[peer];
            if (seen > epoch) { error(control, 8); return false; }
            done = done && seen == epoch;
        }
        if (done) return true;
        // Same gfx906 wall-clock conversion and5s bound as the retained path.
        if ((wall_clock64() - first) * 40ull > budget_ns) { error(control, 1); return false; }
        __nanosleep(100);
    }
}
__global__ void receive_kernel(uint32_t* output, const volatile uint32_t* input, Pointers flags,
                               uint32_t* control, int words, unsigned long long budget_ns) {
    __shared__ bool ready;
    if (threadIdx.x == 0) ready = wait(flags, control, budget_ns);
    __syncthreads();
    if (!ready) return;
    // The acquired verdict is shared first; every consumer then fences before
    // loading uncached inbox words. Output is ordinary local cached memory.
    __threadfence_system();
    for (int i = threadIdx.x; i < words; i += Threads) output[i] = input[i];
}
#endif

inline bool publish(const uint32_t* input, Pointers target, Pointers flags,
                    uint32_t* control, Layout layout, cudaStream_t stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
    if (!valid(layout) || !aligned(input) || !complete(target) || !complete(flags) ||
        !aligned(control) || !stream || local_words(layout) > MaxLocalWords || full_words(layout) > MaxFullWords) return false;
    publish_kernel<<<1, Threads, 0, stream>>>(input, target, flags, control, layout, local_words(layout));
    return cudaGetLastError() == cudaSuccess;
#else
    (void)input;(void)target;(void)flags;(void)control;(void)layout;(void)stream;return false;
#endif
}
inline bool receive(uint32_t* output, const volatile uint32_t* input, Pointers flags,
                    uint32_t* control, int words, cudaStream_t stream, unsigned long long budget_ns = WaitNs) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
    if (!aligned(output) || !input || (reinterpret_cast<uintptr_t>(input) & 3u) || !complete(flags) ||
        !aligned(control) || !stream || words < 1 || words > MaxFullWords || budget_ns < 1 || budget_ns > WaitNs) return false;
    receive_kernel<<<1, Threads, 0, stream>>>(output, input, flags, control, words, budget_ns);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)output;(void)input;(void)flags;(void)control;(void)words;(void)stream;(void)budget_ns;return false;
#endif
}
} // namespace strata::kernels::qwen4_rank_collective
