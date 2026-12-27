#pragma once
// Included inside nemo after memory.hpp. A chain of dependent projections in
// ONE dispatch: consumers fetch their own weights while producers drain, then
// wait for a counter instead of an AQL barrier, a launch and a cold HBM read.
//
// Progress does not depend on the order in which the hardware starts groups.
// A group takes its role from a ticket, so when any consumer is running, all
// of its producers have already started (and never wait for a later ticket).
// Several chains may therefore share a GPU, also with ordinary kernels.
//
// Counters only ever grow. The host knows how many increments every accepted
// launch adds, so nothing is reset and the comparison tolerates wraparound.
// Launches of one object must stay in one FIFO stream, like its scratch.
inline constexpr char flow_env[] = "NEMO_D19_STREAM", flow_error[] = "invalid NEMO_D19_STREAM";

namespace flow {
constexpr int threads = 512, rows = 16; // eight wave64, a row per half-wave
constexpr int stride = 32;              // counters on separate cache lines

// Unset/0 stock, 1 both chains. For attribution only: 2 GDP chain, 3 GDP
// recurrence+output (projection separate), 4 shared expert.
inline int mode() {
    static const int value = [] {
        const char* p = std::getenv(flow_env);
        if (!p || !*p) return 0;
        const int v = *p - 48; // one ASCII digit
        if (p[1] || v < 0 || v > 4) throw std::runtime_error(flow_error);
        return v;
    }();
    return value;
}
inline bool recurrence() { return mode() >= 1 && mode() <= 3; }
inline bool projection() { return mode() == 1 || mode() == 2; }
inline bool expert() { return mode() == 1 || mode() == 4; }

// device: [ticket, first gate, second gate], zeroed once at construction.
struct Gates {
    static constexpr int words = 3 * stride;
    unsigned* device = nullptr;
    unsigned tickets = 0, first = 0, second = 0;
    explicit operator bool() const { return device; }
    // Only after the runtime accepted the launch: a rejected one must leave
    // host and device counts equal, or the next consumer would never wake.
    void accepted(unsigned groups, unsigned a, unsigned b) {
        HIP_OK(hipGetLastError());
        tickets += groups; first += a; second += b;
    }
};

__device__ __forceinline__ unsigned relaxed(const unsigned* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// All stores of this group become visible before its single increment.
__device__ __forceinline__ void publish(unsigned* gate) {
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) atomicAdd(gate, 1u);
}
// One polling lane; the other waves sleep in the barrier. The fence then
// drops L1 lines, so ordinary vector loads see the new stores. Gated
// pointers must never be __restrict__: that would permit an earlier load.
__device__ __forceinline__ void wait(const unsigned* gate, unsigned target) {
    if (!threadIdx.x) {
        // Bound a bad counter, including in the oracle. Never consume a
        // partial row or spin indefinitely on a failed experimental launch.
        for (int i=0; int(relaxed(gate) - target)<0; ++i) {
            if (i==1048576) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
}

template<int K> constexpr int loads = (8*K + threads - 1) / threads;
template<int K>
__device__ __forceinline__ void load(const q8i::F* x, q8i::F (&v)[loads<K>]) {
#pragma unroll
    for (int h = 0; h < loads<K>; ++h) {
        const int i = threadIdx.x + h*threads;
        v[h] = q8i::F{};
        if (i < 8*K) v[h] = x[i];
    }
}
template<int K>
__device__ __forceinline__ void encode(const q8i::F (&v)[loads<K>], q8i::I* codes, float* scales) {
#pragma unroll
    for (int h = 0; h < loads<K>; ++h) {
        const int i = threadIdx.x + h*threads;
        if (i < 8*K) {
            unsigned q; float s;
            q8i::byte_digits(v[h], q, s);
            reinterpret_cast<unsigned*>(codes)[i] = q;
            if (!(i % 8)) scales[i/8] = s;
        }
    }
}
// One output row per half-wave, in the canonical G32 block order.
template<int K> struct Panel {
    static constexpr int steps = (K + 31) / 32;
    q8i::I lo[steps], hi[steps];
    __half d[steps];
    __device__ __forceinline__ void fetch(const q8i::I* __restrict__ w, int out, int row, int lane) {
        const int S = out*K;
#pragma unroll
        for (int p = 0; p < steps; ++p) {
            const int k = lane + 32*p, j = row*K + k;
            if (k < K) { lo[p] = w[j]; hi[p] = w[S+j]; d[p] = reinterpret_cast<const __half*>(w + 2*S)[j]; }
        }
    }
    __device__ __forceinline__ float dot(const q8i::I* codes, const float* scales, int lane) const {
        float z = 0;
#pragma unroll
        for (int p = 0; p < steps; ++p) {
            const int k = lane + 32*p;
            if (k < K) z = q8i::update(lo[p], hi[p], __half2float(d[p]), codes[2*k], codes[2*k+1], scales[k], z);
        }
        return q8i::leader_sum<true>(z);
    }
};
} // namespace flow
