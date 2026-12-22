#pragma once
// Included inside nemo, before gdp.hpp. Labs NEMO_GDP_CHAIN, NEMO_SHARED_CHAIN.
//
// Two dependent steps in one launch. As separate launches the second one starts
// only after the first has drained, and then waits for its own weights. Here
// its groups request their weights at once and wait for the first step's rows
// with the weights already on the way.
//
// Nothing here relies on the order in which the hardware starts groups: a group
// takes its job from a ticket after it has started. Whoever holds a second-step
// job therefore knows that running groups hold every first-step job, and those
// never wait.

inline int chain_value(const char* name, int most) {
    const char* p = std::getenv(name);
    const std::string v = p ? p : "0";
    if (v.size() != 1 || v[0] < '0' || v[0] > '0' + most) throw std::runtime_error(std::string("invalid ") + name);
    return v[0] - '0';
}

// Device words only grow, modulo 2^32, so nothing has to be reset. The host
// knows both values before each launch, because launches of one owner run in order.
constexpr int chain_done = 64, chain_parts = 128, chain_words = 192; // 256 bytes apart
struct Chain {
    bool on = true;                 // the probe switches arms on one loaded stage
    unsigned* words;                // [0] tickets, [chain_done] finished groups, [chain_parts..] per head
    unsigned tickets = 0, done = 0; // device values after every launch opened so far
    explicit Chain(Layer& l): words(reinterpret_cast<unsigned*>(l.alloc(chain_words))) {}
    // Returns the first ticket of a launch. Its first step ends at `done`.
    unsigned open(int jobs, int groups) {
        const unsigned first = tickets;
        tickets += jobs;
        done += groups;
        return first;
    }
};

__device__ __forceinline__ int chain_job(unsigned* words, unsigned first) {
    __shared__ int job;
    if (!threadIdx.x) job = int(atomicAdd(words, 1u) - first);
    __syncthreads();
    return __builtin_amdgcn_readfirstlane(job);
}

// Counts this group as finished, after its global stores.
__device__ __forceinline__ void chain_publish(unsigned* words) {
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) atomicAdd(words + chain_done, 1u);
}

// One wave polls. False after a second: that is a bug, not a slow card, and the
// caller stores NaN rather than hang the card or pass off a wrong row.
__device__ __forceinline__ bool chain_await(const unsigned* words, unsigned target) {
    __shared__ int ready;
    if (threadIdx.x < 64) {
        int ok = 1;
        const auto t0 = __builtin_amdgcn_s_memrealtime(); // 100 MHz
        while (__hip_atomic_load(words + chain_done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != target) {
            if (__builtin_amdgcn_s_memrealtime() - t0 > 100000000ull) { ok = 0; break; }
            __builtin_amdgcn_s_sleep(2);
        }
        if (!threadIdx.x) ready = ok;
    }
    __syncthreads();
    __threadfence(); // the rows were written by other groups of this launch
    return __builtin_amdgcn_readfirstlane(ready) != 0;
}

// q8i::prefetch for a 256-thread group and M output rows: same digits, same 32
// lanes per row, same ascending update and xor tree. Every weight is requested
// up front, and each half wave owns R adjacent rows. With Waits, x is read only
// after the launch's first step has finished.
template<int K, int M, int R, class Op, bool Waits>
__device__ __forceinline__ void chain_rows(const q8i::I* __restrict__ w, const q8i::F* x, float* y, int base,
                                           q8i::I* code, float* scale, const unsigned* words, unsigned target) {
    using q8i::I;
    using q8i::F;
    constexpr int P = (K + 31) / 32, H = (8 * K + 255) / 256, S = M * K;
    static_assert(M % (8 * R) == 0);
    const int t = threadIdx.x, l = t % 32, row = base + t / 32 * R;
    F v[H];
    I lo[R][P], hi[R][P];
    __half ds[R][P];
    if constexpr (!Waits) {
#pragma unroll
        for (int h = 0; h < H; ++h) { const int i = t + h * 256; if (i < 8 * K) v[h] = x[i]; }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const int j = (row + r) * K + l + p * 32;
            if (l + p * 32 < K) {
                lo[r][p] = w[j];
                hi[r][p] = w[S + j];
                ds[r][p] = reinterpret_cast<const __half*>(w + 2 * S)[j];
            }
        }
    }
    bool ok = true;
    if constexpr (Waits) {
        __builtin_amdgcn_sched_barrier(0);
        ok = chain_await(words, target);
    }
    // Encode the four activation vectors in pairs on the shared down path.
    // Live weights + four inputs + division temporaries cross the 64-VGPR cliff.
    constexpr int batch = Waits && H == 4 ? 2 : H;
#pragma unroll
    for (int h0 = 0; h0 < H; h0 += batch) {
        if constexpr (Waits) {
#pragma unroll
            for (int h = h0; h < h0 + batch; ++h) { const int i = t + h * 256; if (i < 8 * K) v[h] = x[i]; }
        }
#pragma unroll
        for (int h = h0; h < h0 + batch; ++h) {
            const int i = t + h * 256;
            if (i < 8 * K) {
                unsigned q;
                float m;
                q8i::digits(v[h], q, m);
                reinterpret_cast<unsigned*>(code)[i] = q;
                if (!(i % 8)) scale[i / 8] = m;
            }
        }
        if constexpr (batch < H) __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
    float z[R] = {};
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int k = l + 32 * p;
        if (k < K) {
            const I a0 = code[2 * k], a1 = code[2 * k + 1];
            const float da = scale[k];
#pragma unroll
            for (int r = 0; r < R; ++r) z[r] = q8i::update(lo[r][p], hi[r][p], __half2float(ds[r][p]), a0, a1, da, z[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int d = 16; d; d /= 2) z[r] += __shfl_xor(z[r], d, 64);
        if (!l) y[row + r] = ok ? Op::out(z[r]) : __builtin_nanf("");
    }
}

// NEMO_SHARED_CHAIN=1: the shared expert, 3072 -> 4096 -> 3072, one decode row.
constexpr int shared_hidden = 4096, shared_ups = shared_hidden / 8, shared_groups = shared_ups + width / 8;
template<class Op>
__global__ void __launch_bounds__(256)
up_down(const q8i::I* __restrict__ up, const q8i::I* __restrict__ down, const q8i::F* __restrict__ x,
        float* h, float* y, unsigned* words, unsigned first, unsigned target) {
    __shared__ q8i::I code[2 * (shared_hidden / 32)];
    __shared__ float scale[shared_hidden / 32];
    const int job = chain_job(words, first);
    if (job < shared_ups) {
        chain_rows<width / 32, shared_hidden, 1, Op, false>(up, x, h, job * 8, code, scale, words, target);
        chain_publish(words);
    } else {
        chain_rows<shared_hidden / 32, width, 1, q8i::Plain, true>(down, reinterpret_cast<const q8i::F*>(h), y,
                                                                   (job - shared_ups) * 8, code, scale, words, target);
    }
}
