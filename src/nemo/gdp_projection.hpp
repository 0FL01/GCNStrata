#pragma once

// Included inside nemo::gdp_detail. Only input projections share x; the
// output projection must wait for recurrence and gate normalization.
// Pad the two short matrices so a 16-row CTA never straddles matrices.
constexpr int decay_span = ((heads + 15) / 16) * 16;
constexpr int beta_span = ((steps * heads + 15) / 16) * 16;
constexpr int integer_rows = channels + decay_span + beta_span + nv;
static_assert(nq % 32 == 0 && nk % 32 == 0 && (steps * nv) % 32 == 0 && nv % 32 == 0);

// Every wave reads two physical rows. Pull the pre-encoded activation
// through LDS once per CTA, issuing the three independent weight reads
// per lane before the barrier. Padded rows must still help load LDS.
__device__ __forceinline__ void fed_rows(const void* weights, const float* __restrict__ x,
                                          float* y, int count, int base) {
    using q8i::I;
    constexpr int K=gdp_feed::groups;
    __shared__ I a[K], b[K];
    __shared__ float sc[K];
    const int tid=threadIdx.x, lane=tid%32, row=base+tid/32, span=count*K;
    const I* input=reinterpret_cast<const I*>(x);
    const I* w=static_cast<const I*>(weights);
    I lo[3], hi[3], low, high;
    float scale;
    __half dw[3];
    if (tid<K) {
        low=input[tid]; high=input[K+tid]; scale=x[8*K+tid];
    }
    if (row<count) {
#pragma unroll
        for (int p=0;p<3;++p) {
            const int j=row*K+lane+32*p;
            lo[p]=w[j]; hi[p]=w[span+j];
            dw[p]=reinterpret_cast<const __half*>(w+2*span)[j];
        }
    }
    if (tid<K) { a[tid]=low; b[tid]=high; sc[tid]=scale; }
    __syncthreads();
    if (row>=count) return;
    float z=0;
#pragma unroll
    for (int p=0;p<3;++p) {
        const int k=lane+32*p;
        z=q8i::update(lo[p],hi[p],__half2float(dw[p]),a[k],b[k],sc[k],z);
    }
    z=q8i::leader_sum<true>(z);
    if (!lane) y[row]=z;
}

template<bool Feed=false>
__global__ void project(const void* wq, const void* wk, const void* wv,
                        const void* wd, const void* wb, const void* wg,
                        const float* __restrict__ x,
                        float* qkv, float* decay, float* beta, float* gate) {
    int base = blockIdx.x * q8i::fused_rows;
    const void* w;
    float* y;
    int count;
    if (base < nq) {
        w = wq; y = qkv; count = nq;
    } else if (base < nq + nk) {
        w = wk; y = qkv + nq; count = nk; base -= nq;
    } else if (base < channels) {
        w = wv; y = qkv + nq + nk; count = steps * nv; base -= nq + nk;
    } else if (base < channels + decay_span) {
        w = wd; y = decay; count = heads; base -= channels;
    } else if (base < channels + decay_span + beta_span) {
        w = wb; y = beta; count = steps * heads; base -= channels + decay_span;
    } else {
        w = wg; y = gate; count = nv; base -= channels + decay_span + beta_span;
    }

    if constexpr (Feed) fed_rows(w,x,y,count,base);
    else q8i::fused<true>(w, x, y, count, base);
}
