#pragma once
// Included inside nemo, after Residual. Lab NEMO_TAIL_NORM=1|2, one decode row.
//
// Stock: projection -> update_norm (one 256-thread CTA) -> next kernel. That
// norm moves about 100 KB, so its 8-10 us are the launch, one memory round trip
// and the drain, some 70 times per token on the critical path. Here the
// projection finishes the job: the lane that owns an output row also updates
// the three residual values of that row, and the last CTA normalizes.
//   1: GDP and DSA output projections.
//   2: the shared expert's down projection too. It then needs the routed row
//      before it starts, not after it ends.

inline int tail_level() {
    static const int level = [] {
        const char* p = std::getenv("NEMO_TAIL_NORM");
        const std::string v = p ? p : "0";
        if (v != "0" && v != "1" && v != "2") throw std::runtime_error("invalid NEMO_TAIL_NORM");
        return v[0] - '0';
    }();
    return level;
}

// update_norm's keep[3] and lw[3], evaluated once at load by the same functions.
__global__ void tail_coefficients(const float* write, const float* retain, float* out) {
    const int k = threadIdx.x;
    if (k < 3) {
        out[k] = fmaf(logistic(-retain[k]), -0.1f, 1.f);
        out[3 + k] = logistic(write[k]);
    }
}

// Written by other CTAs of the same launch: read past this CU's L1.
__device__ __forceinline__ float tail_read(const float* p) {
    return __uint_as_float(__hip_atomic_load(reinterpret_cast<const unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}

// q8i::prefetch<K,4,P> per output row, then update_norm<Dual,Route>: same
// per-element expressions, same 256-stride sums, wave tree and four partials.
// The projection output itself has no other reader and is not stored.
template<int K, int P, bool Dual, bool Route>
__global__ void __launch_bounds__(256)
project_norm(const q8i::I* __restrict__ w, const q8i::F* __restrict__ in, float* __restrict__ r,
             const float* __restrict__ routed, const float* __restrict__ coef,
             const float* __restrict__ read, const float* __restrict__ gain, float* __restrict__ x,
             const float* __restrict__ sc_read, const float* __restrict__ sc_gain,
             float* __restrict__ shortcut, unsigned* counter) {
    using q8i::I;
    using q8i::F;
    constexpr int parts = (K + 31) / 32, loads = (8 * K + 255) / 256, S = width * K;
    static_assert(P <= parts && width == 12 * 256);
    __shared__ I code[2 * K];
    __shared__ float scale[K], sums[4], sc_sums[4];
    __shared__ bool last;
    const int t = threadIdx.x, l = t % 32, row = blockIdx.x * 8 + t / 32;
    float keep[3], lw[3], rd[3], sd[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        keep[k] = coef[k];
        lw[k] = coef[3 + k];
        rd[k] = read[k];
        if constexpr (Dual) sd[k] = sc_read[k];
    }
    F v[loads];
    I lo[P + 1], hi[P + 1];
    __half ds[P + 1];
#pragma unroll
    for (int h = 0; h < loads; ++h) { const int i = t + h * 256; if (i < 8 * K) v[h] = in[i]; }
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int j = row * K + l + p * 32;
        if (l + p * 32 < K) { lo[p] = w[j]; hi[p] = w[S + j]; ds[p] = reinterpret_cast<const __half*>(w + 2 * S)[j]; }
    }
#pragma unroll
    for (int h = 0; h < loads; ++h) {
        const int i = t + h * 256;
        if (i < 8 * K) {
            unsigned q;
            float m;
            q8i::digits(v[h], q, m);
            reinterpret_cast<unsigned*>(code)[i] = q;
            if (!(i % 8)) scale[i / 8] = m;
        }
    }
    // The input registers are free now, and the barrier and the dot products
    // hide this round trip.
    float old[3], extra = 0;
    if (!l) {
#pragma unroll
        for (int k = 0; k < 3; ++k) old[k] = r[row + k * width];
        if constexpr (Route) extra = routed[row];
    }
    __syncthreads();
    float z = 0;
#pragma unroll
    for (int p = 0; p < parts; ++p) {
        const int k = l + 32 * p;
        if (k < K) {
            const int j = row * K + k;
            const I u = p < P ? lo[p] : w[j], b = p < P ? hi[p] : w[S + j];
            const float dw = __half2float(p < P ? ds[p] : reinterpret_cast<const __half*>(w + 2 * S)[j]);
            z = q8i::update(u, b, dw, code[2 * k], code[2 * k + 1], scale[k], z);
        }
    }
#pragma unroll
    for (int d = 16; d; d /= 2) z += __shfl_xor(z, d, 64);
    if (!l) {
        if constexpr (Route) z += extra;
        const float x0 = blend_with(old[0], z, keep[0], lw[0]);
        const float x1 = blend_with(old[1], z, keep[1], lw[1]);
        const float x2 = blend_with(old[2], z, keep[2], lw[2]);
        r[row] = x0; r[row + width] = x1; r[row + 2 * width] = x2;
        x[row] = rd[0]*x0+rd[1]*x1+rd[2]*x2;
        if constexpr (Dual) shortcut[row] = sd[0]*x0+sd[1]*x1+sd[2]*x2;
    }

    // Same publication order as route_raw: rows, fence, count, fence, read.
    __threadfence();
    __syncthreads();
    if (!t) last = atomicAdd(counter, 1u) == unsigned(width / 8 - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    float a[12], b[12], g[12], sg[12], ss = 0, sc = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + t;
        a[j] = tail_read(x + i);
        g[j] = gain[i];
        if constexpr (Dual) { b[j] = tail_read(shortcut + i); sg[j] = sc_gain[i]; }
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        ss += a[j]*a[j];
        if constexpr (Dual) sc += b[j]*b[j];
    }
    for (int d = 32; d; d >>= 1) {
        ss += __shfl_down(ss, d, 64);
        if constexpr (Dual) sc += __shfl_down(sc, d, 64);
    }
    if (!(t % 64)) {
        sums[t / 64] = ss;
        if constexpr (Dual) sc_sums[t / 64] = sc;
    }
    __syncthreads();
    const float inv = rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width + 1e-5f);
    float sc_inv = 0;
    if constexpr (Dual) sc_inv = rsqrtf((sc_sums[0]+sc_sums[1]+sc_sums[2]+sc_sums[3])/width + 1e-5f);
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + t;
        x[i] = a[j]*inv*g[j];
        if constexpr (Dual) shortcut[i] = b[j]*sc_inv*sg[j];
    }
    if (!t) *counter = 0;
}

// What a projection does after its last row: the update it used to leave
// pending, then the norm that used to consume it.
struct Tail {
    float* r = nullptr;
    const float *routed = nullptr, *coef = nullptr;
    const float *read = nullptr, *gain = nullptr;
    float* x = nullptr;
    const float *sc_read = nullptr, *sc_gain = nullptr; // set for an expert shortcut
    float* shortcut = nullptr;
    unsigned* counter = nullptr;

    template<int K, int P> void launch(const void* w, const float* in, hipStream_t s) const {
        auto k = shortcut ? (routed ? project_norm<K,P,true,true> : project_norm<K,P,true,false>)
                          : (routed ? project_norm<K,P,false,true> : project_norm<K,P,false,false>);
        k<<<width/8, 256, 0, s>>>(static_cast<const q8i::I*>(w), reinterpret_cast<const q8i::F*>(in),
                                  r, routed, coef, read, gain, x, sc_read, sc_gain, shortcut, counter);
        HIP_OK(hipGetLastError());
    }
};

// Exists only with the flag on, one per block that has a mixer.
struct TailNorm {
    int level = tail_level();                 // the probe switches arms on one loaded stage
    const float *mixer = nullptr, *ffn = nullptr; // coefficients of the two residual updates
    unsigned* counter;                        // finished CTAs, zero between launches
    TailNorm(Layer& l, const Residual& m, const Residual* f):
        mixer(coefficients(l, m)), ffn(f ? coefficients(l, *f) : nullptr),
        counter(reinterpret_cast<unsigned*>(l.alloc(1))) {}
    static const float* coefficients(Layer& l, const Residual& from) {
        float* out = l.alloc(6);
        tail_coefficients<<<1,64>>>(from.write, from.retain, out);
        HIP_OK(hipGetLastError());
        return out;
    }
    Tail update(float* r, const float* coef, const float* routed) const {
        Tail t;
        t.r = r;
        t.coef = coef;
        t.routed = routed;
        t.counter = counter;
        return t;
    }
};
