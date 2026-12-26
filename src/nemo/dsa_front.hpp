#pragma once
// Included inside nemo::dsa_detail. MI50 decode plan, one sparse decode row.
//
// Two chains of the mixer first meet at attention:
//     x -> index query -> scores -> top 2048        (latency bound)
//     x -> K, V, Q -> cache row                     (15 MB of weights)
// The stock path runs them one after the other on the stage stream. Here the
// second one goes to the stage's existing fork stream, ahead of the expert
// route, and three dependent launches of the first (norm_query, its share of
// project, the index part of store) become one.

struct Front {
    hipEvent_t cached{};       // K, V, Q and the cache row are ready
    unsigned* counter;         // finished index-key CTAs, zero between launches
    explicit Front(Layer& l): counter(reinterpret_cast<unsigned*>(l.alloc(1))) {
        HIP_OK(hipEventCreateWithFlags(&cached, hipEventDisableTiming | hipEventDisableSystemFence));
    }
    Front(const Front&) = delete;
    ~Front() { (void)hipEventDestroy(cached); }
};

// Written by other CTAs of the same launch: read past this CU's L1.
__device__ __forceinline__ float fresh(const float* p) {
    return __uint_as_float(__hip_atomic_load(reinterpret_cast<const unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}

constexpr int front_key = idim / q8i::fused_rows;            // CTAs of index K
constexpr int front_query = ih * idim / q8i::fused_rows;     // CTAs of index Q
constexpr int front_blocks = front_key + front_query + 1;    // and the four weights

// Per output row this is q8i::panel_rows<1,96,8>: same digits, same 32 lanes,
// same ascending update and xor tree. Index Q CTAs first normalize x as
// norm_query does (256-stride sums, wave tree, then four partials). The last
// index-K CTA normalizes and stores the row as the fifth CTA of store does.
__global__ void __launch_bounds__(512) index_front(
        const void* wik, const void* wiq, const void* wiw, const float* __restrict__ x,
        const float* __restrict__ qn, const float* __restrict__ qb,
        const float* __restrict__ kn, const float* __restrict__ kb,
        float* raw, float* iq, float* iw, float* index, unsigned* counter) {
    using q8i::I;
    using q8i::F;
    constexpr int K = 3072 / 32, inputs = 8 * K, parts = K / 32, threads = 32 * q8i::fused_rows;
    static_assert(threads == 512 && K % 32 == 0 && inputs <= 2 * threads);
    __shared__ I code[2 * K];
    __shared__ float scale[K], sums[4], squares[4];
    __shared__ bool last;
    const int t = threadIdx.x, lane = t % 32, block = blockIdx.x;
    const bool key = block < front_key, query = !key && block < front_key + front_query;
    const I* w = static_cast<const I*>(key ? wik : query ? wiq : wiw);
    float* y = key ? raw : query ? iq : iw;
    const int count = key ? idim : query ? ih * idim : ih, S = count * K;
    const int row = (key ? block : query ? block - front_key : 0) * q8i::fused_rows + t / 32;

    // One round trip: every global operand is requested before any is used.
    F v[2] = {}, gain[2] = {}, bias[2] = {};
    I lo[parts] = {}, hi[parts] = {};
    __half dw[parts];
    float s[12] = {};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = t + threads * h;
        if (i < inputs) {
            v[h] = reinterpret_cast<const F*>(x)[i];
            if (query) {
                gain[h] = reinterpret_cast<const F*>(qn)[i];
                bias[h] = reinterpret_cast<const F*>(qb)[i];
            }
        }
    }
    if (row < count) {
#pragma unroll
        for (int p = 0; p < parts; ++p) {
            const int j = row * K + lane + 32 * p;
            lo[p] = w[j];
            hi[p] = w[S + j];
            dw[p] = reinterpret_cast<const __half*>(w + 2 * S)[j];
        }
    }
    if (query && t < 256) {
#pragma unroll
        for (int j = 0; j < 12; ++j) s[j] = x[t + 256 * j];
    }
    __builtin_amdgcn_sched_barrier(0);

    if (query) {
        float total = 0;
        if (t < 256) {
#pragma unroll
            for (int j = 0; j < 12; ++j) total += s[j];
        }
        total = sum<64>(total);
        if (t < 256 && !(t & 63)) sums[t >> 6] = total;
        __syncthreads();
        const float mean = sum<4>(sums[t & 3]) / 3072;
        float var = 0;
        if (t < 256) {
#pragma unroll
            for (int j = 0; j < 12; ++j) {
                const float d = s[j] - mean;
                var = fmaf(d, d, var); // same rounding order as norm_query
            }
        }
        var = sum<64>(var);
        if (t < 256 && !(t & 63)) squares[t >> 6] = var;
        __syncthreads();
        const float inv = rsqrtf(sum<4>(squares[t & 3]) / 3072 + 1e-6f);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) v[h][j] = (v[h][j] - mean) * inv * gain[h][j] + bias[h][j];
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = t + threads * h;
        if (i < inputs) {
            unsigned q;
            float m;
            q8i::digits(v[h], q, m);
            reinterpret_cast<unsigned*>(code)[i] = q;
            if (!(i % 8)) scale[i / 8] = m;
        }
    }
    __syncthreads();
    float z = 0;
    if (row < count) {
#pragma unroll
        for (int p = 0; p < parts; ++p) {
            const int k = lane + 32 * p;
            z = q8i::update(lo[p], hi[p], __half2float(dw[p]), code[2 * k], code[2 * k + 1], scale[k], z);
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) z += __shfl_xor(z, d, 64);
    if (!lane && row < count) y[row] = z;
    if (!key) return;

    // Same publication order as route_raw: rows, fence, count, fence, read.
    __threadfence();
    __syncthreads();
    if (!t) last = atomicAdd(counter, 1u) == unsigned(front_key - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t < 64) {
        const int i = 2 * t;
        float a = fresh(raw + i), c = fresh(raw + i + 1);
        const float mean = sum<64>(a + c) / idim;
        a -= mean;
        c -= mean;
        const float inv = rsqrtf(sum<64>(a*a + c*c) / idim + 1e-6f);
        pack(index + t * pair_slots, a * inv * kn[i] + kb[i], c * inv * kn[i+1] + kb[i+1]);
    }
    if (!t) *counter = 0;
}

// Upgraded scaled-FP16 index_front: preserves the single-launch fusion of
// norm_query, index K/Q/weight projections, and last-CTA index-key store.
// Identical FP order to norm_query + precision::project + store.
__global__ void __launch_bounds__(512) index_front_fp16(
        precision::Matrix fik, precision::Matrix fiq, precision::Matrix fiw,
        const float* __restrict__ x,
        const float* __restrict__ qn, const float* __restrict__ qb,
        const float* __restrict__ kn, const float* __restrict__ kb,
        float* raw, float* iq, float* iw, float* index, unsigned* counter) {
    using precision::Words;
    using precision::F;
    constexpr int cells = 384, lanes = 32, steps = cells / lanes, P = 4;
    __shared__ Words act[cells];
    __shared__ float wmax[8], sums[4], squares[4];
    __shared__ bool last;
    const int t = threadIdx.x, lane = t % lanes, block = blockIdx.x;
    const bool key = block < front_key, query = !key && block < front_key + front_query;
    const precision::Matrix m = key ? fik : query ? fiq : fiw;
    float* y = key ? raw : query ? iq : iw;
    const int count = key ? idim : query ? ih * idim : ih;
    const int row = (key ? block : query ? block - front_key : 0) * q8i::fused_rows + t / lanes;

    const auto* xf = reinterpret_cast<const F*>(x);
    F lo = {}, hi = {}, glo = {}, ghi = {}, blo = {}, bhi = {};
    Words pre[P];
    float s[12] = {};
    if (t < cells) {
        lo = xf[2 * t];
        hi = xf[2 * t + 1];
        if (query) {
            glo = reinterpret_cast<const F*>(qn)[2 * t];
            ghi = reinterpret_cast<const F*>(qn)[2 * t + 1];
            blo = reinterpret_cast<const F*>(qb)[2 * t];
            bhi = reinterpret_cast<const F*>(qb)[2 * t + 1];
        }
    }
    if (row < count) {
#pragma unroll
        for (int p = 0; p < P; ++p) pre[p] = m.weights[row * cells + p * lanes + lane];
    }
    const float inv_w = row < count ? m.scales[row] : 0.f;
    if (query && t < 256) {
#pragma unroll
        for (int j = 0; j < 12; ++j) s[j] = x[t + 256 * j];
    }
    __builtin_amdgcn_sched_barrier(0);

    if (query) {
        float total = 0;
        if (t < 256) {
#pragma unroll
            for (int j = 0; j < 12; ++j) total += s[j];
        }
        total = sum<64>(total);
        if (t < 256 && !(t & 63)) sums[t >> 6] = total;
        __syncthreads();
        const float mean = sum<4>(sums[t & 3]) / 3072;
        float var = 0;
        if (t < 256) {
#pragma unroll
            for (int j = 0; j < 12; ++j) {
                const float d = s[j] - mean;
                var = fmaf(d, d, var); // same rounding order as norm_query
            }
        }
        var = sum<64>(var);
        if (t < 256 && !(t & 63)) squares[t >> 6] = var;
        __syncthreads();
        const float inv = rsqrtf(sum<4>(squares[t & 3]) / 3072 + 1e-6f);
        if (t < cells) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                lo[j] = (lo[j] - mean) * inv * glo[j] + blo[j];
                hi[j] = (hi[j] - mean) * inv * ghi[j] + bhi[j];
            }
        }
    }
    float mx = t < cells ? fmaxf(precision::maxabs4(lo), precision::maxabs4(hi)) : 0.f;
    mx = precision::wave_max(mx);
    if (!(t & 63)) wmax[t >> 6] = mx;
    __syncthreads();
    mx = wmax[t & 7];
#pragma unroll
    for (int d = 4; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 64));
    float scale_x, inv_x;
    precision::activation_scale(mx, scale_x, inv_x);
    if (t < cells) act[t] = precision::pack_cell(lo, hi, scale_x);
    __syncthreads();

    float z = 0.f;
    if (row < count) {
#pragma unroll
        for (int j = 0; j < P; ++j) z = precision::dot_cell(pre[j], act[j * lanes + lane], z);
#pragma unroll 4
        for (int j = P; j < steps; ++j)
            z = precision::dot_cell(m.weights[row * cells + j * lanes + lane], act[j * lanes + lane], z);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) z += __shfl_xor(z, d, 64);
    if (!lane && row < count) y[row] = (z * inv_w) * inv_x;
    if (!key) return;

    __threadfence();
    __syncthreads();
    if (!t) last = atomicAdd(counter, 1u) == unsigned(front_key - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t < 64) {
        const int i = 2 * t;
        float a = fresh(raw + i), c = fresh(raw + i + 1);
        const float mean = sum<64>(a + c) / idim;
        a -= mean;
        c -= mean;
        const float inv = rsqrtf(sum<64>(a*a + c*c) / idim + 1e-6f);
        pack(index + t * pair_slots, a * inv * kn[i] + kb[i], c * inv * kn[i+1] + kb[i+1]);
    }
    if (!t) *counter = 0;
}

// Partial within-indexer upgrade fallback: preserves single-launch fusion when
// only a subset of {wik, wiq, wiw} is upgraded to scaled FP16.
__global__ void __launch_bounds__(512) index_front_mixed(
        const void* wik, precision::Matrix fik,
        const void* wiq, precision::Matrix fiq,
        const void* wiw, precision::Matrix fiw,
        const float* __restrict__ x,
        const float* __restrict__ qn, const float* __restrict__ qb,
        const float* __restrict__ kn, const float* __restrict__ kb,
        float* raw, float* iq, float* iw, float* index, unsigned* counter) {
    using q8i::I;
    using q8i::F;
    using precision::Words;
    constexpr int K = 3072 / 32, inputs = 8 * K, parts = K / 32, threads = 512;
    constexpr int cells = 384, lanes = 32, steps = cells / lanes;
    __shared__ union {
        struct { I code[2 * K]; float scale[K]; } q;
        struct { Words act[cells]; float wmax[8]; } f;
    } lds;
    __shared__ float sums[4], squares[4];
    __shared__ bool last;
    const int t = threadIdx.x, lane = t % lanes, block = blockIdx.x;
    const bool key = block < front_key, query = !key && block < front_key + front_query;
    const precision::Matrix fm = key ? fik : query ? fiq : fiw;
    const I* wm = static_cast<const I*>(key ? wik : query ? wiq : wiw);
    float* y = key ? raw : query ? iq : iw;
    const int count = key ? idim : query ? ih * idim : ih;
    const int row = (key ? block : query ? block - front_key : 0) * q8i::fused_rows + t / lanes;

    float mean = 0.f, inv = 1.f;
    if (query) {
        float s[12] = {}, total = 0.f;
        if (t < 256) {
#pragma unroll
            for (int j = 0; j < 12; ++j) { s[j] = x[t + 256 * j]; total += s[j]; }
        }
        total = sum<64>(total);
        if (t < 256 && !(t & 63)) sums[t >> 6] = total;
        __syncthreads();
        mean = sum<4>(sums[t & 3]) / 3072;
        float var = 0.f;
        if (t < 256) {
#pragma unroll
            for (int j = 0; j < 12; ++j) {
                const float d = s[j] - mean;
                var = fmaf(d, d, var);
            }
        }
        var = sum<64>(var);
        if (t < 256 && !(t & 63)) squares[t >> 6] = var;
        __syncthreads();
        inv = rsqrtf(sum<4>(squares[t & 3]) / 3072 + 1e-6f);
    }

    if (fm) {
        const auto* xf = reinterpret_cast<const F*>(x);
        F lo = {}, hi = {};
        if (t < cells) {
            lo = xf[2 * t];
            hi = xf[2 * t + 1];
            if (query) {
                const F glo = reinterpret_cast<const F*>(qn)[2 * t];
                const F ghi = reinterpret_cast<const F*>(qn)[2 * t + 1];
                const F blo = reinterpret_cast<const F*>(qb)[2 * t];
                const F bhi = reinterpret_cast<const F*>(qb)[2 * t + 1];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lo[j] = (lo[j] - mean) * inv * glo[j] + blo[j];
                    hi[j] = (hi[j] - mean) * inv * ghi[j] + bhi[j];
                }
            }
        }
        float mx = t < cells ? fmaxf(precision::maxabs4(lo), precision::maxabs4(hi)) : 0.f;
        mx = precision::wave_max(mx);
        if (!(t & 63)) lds.f.wmax[t >> 6] = mx;
        __syncthreads();
        mx = lds.f.wmax[t & 7];
#pragma unroll
        for (int d = 4; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 64));
        float scale_x, inv_x;
        precision::activation_scale(mx, scale_x, inv_x);
        if (t < cells) lds.f.act[t] = precision::pack_cell(lo, hi, scale_x);
        __syncthreads();
        float z = 0.f;
        if (row < count) {
#pragma unroll 4
            for (int j = 0; j < steps; ++j)
                z = precision::dot_cell(fm.weights[row * cells + j * lanes + lane], lds.f.act[j * lanes + lane], z);
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) z += __shfl_xor(z, d, 64);
        if (!lane && row < count) y[row] = (z * fm.scales[row]) * inv_x;
    } else {
        const int S = count * K;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = t + threads * h;
            if (i < inputs) {
                F v = reinterpret_cast<const F*>(x)[i];
                if (query) {
                    const F g = reinterpret_cast<const F*>(qn)[i];
                    const F b = reinterpret_cast<const F*>(qb)[i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = (v[j] - mean) * inv * g[j] + b[j];
                }
                unsigned q;
                float m;
                q8i::digits(v, q, m);
                reinterpret_cast<unsigned*>(lds.q.code)[i] = q;
                if (!(i % 8)) lds.q.scale[i / 8] = m;
            }
        }
        __syncthreads();
        float z = 0.f;
        if (row < count) {
#pragma unroll
            for (int p = 0; p < parts; ++p) {
                const int k = lane + 32 * p;
                const int j = row * K + k;
                z = q8i::update(wm[j], wm[S + j], __half2float(reinterpret_cast<const __half*>(wm + 2 * S)[j]),
                                lds.q.code[2 * k], lds.q.code[2 * k + 1], lds.q.scale[k], z);
            }
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) z += __shfl_xor(z, d, 64);
        if (!lane && row < count) y[row] = z;
    }
    if (!key) return;

    __threadfence();
    __syncthreads();
    if (!t) last = atomicAdd(counter, 1u) == unsigned(front_key - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t < 64) {
        const int i = 2 * t;
        float a = fresh(raw + i), c = fresh(raw + i + 1);
        const float kmean = sum<64>(a + c) / idim;
        a -= kmean;
        c -= kmean;
        const float kinv = rsqrtf(sum<64>(a*a + c*c) / idim + 1e-6f);
        pack(index + t * pair_slots, a * kinv * kn[i] + kb[i], c * kinv * kn[i+1] + kb[i+1]);
    }
    if (!t) *counter = 0;
}
