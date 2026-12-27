#pragma once

// Included inside nemo::gdp_detail. Only input projections share x; the
// output projection must wait for recurrence and gate normalization.
// Pad the two short matrices so a 16-row CTA never straddles matrices.
constexpr int decay_span = ((heads + 15) / 16) * 16;
constexpr int beta_span = ((steps * heads + 15) / 16) * 16;
constexpr int integer_rows = channels + decay_span + beta_span + nv;
static_assert(nq % 32 == 0 && nk % 32 == 0 && (steps * nv) % 32 == 0 && nv % 32 == 0);

// One vector load per participating lane, including the scale tail. Split
// even/odd int4s in LDS so each dot operand uses stride four, not eight.
constexpr int wave_rows=8;
static_assert(heads%wave_rows==0 && token_words%wave_rows==0);
__device__ __forceinline__ void wave_dot(const void* weights, const float* x, float* y, int count, int base) {
    using q8i::I;
    constexpr int K=96;
    __shared__ I panel[2*K+K/4];
    int t=threadIdx.x, l=t%32, r=base+t/32;
    const auto* w=static_cast<const I*>(weights);
    const auto* d=reinterpret_cast<const __half*>(w+2*count*K);
    if (t<2*K+K/4) {
        int dst=t<2*K ? t/2+(t%2)*K : t;
        panel[dst]=reinterpret_cast<const I*>(x)[t];
    }
    __syncthreads();
    const auto* scale=reinterpret_cast<const float*>(panel+2*K);
    float z=0;
#pragma unroll
    for (int k=l; k<K; k+=32) {
        int i=r*K+k;
        z=q8i::update(w[i],w[i+count*K],__half2float(d[i]),panel[k],panel[k+K],scale[k],z);
    }
    z=q8i::leader_sum<true>(z);
    if (!l) y[r]=z;
}

template<bool Wave>
__global__ void project(const void* wq, const void* wk, const void* wv,
                        const void* wd, const void* wb, const void* wg,
                        const float* __restrict__ x,
                        float* qkv, float* decay, float* beta, float* gate) {
    constexpr int decay_rows=Wave ? heads : decay_span;
    constexpr int beta_rows=Wave ? steps*heads : beta_span;
    int base = blockIdx.x * (Wave ? wave_rows : q8i::fused_rows);
    const void* w;
    float* y;
    int count;
    if (base < nq) {
        w = wq; y = qkv; count = nq;
    } else if (base < nq + nk) {
        w = wk; y = qkv + nq; count = nk; base -= nq;
    } else if (base < channels) {
        w = wv; y = qkv + nq + nk; count = steps * nv; base -= nq + nk;
    } else if (base < channels + decay_rows) {
        w = wd; y = decay; count = heads; base -= channels;
    } else if (base < channels + decay_rows + beta_rows) {
        w = wb; y = beta; count = steps * heads; base -= channels + decay_rows;
    } else {
        w = wg; y = gate; count = nv; base -= channels + decay_rows + beta_rows;
    }

    if constexpr (Wave) wave_dot(w,x,y,count,base);
    else q8i::fused<true>(w, x, y, count, base);
}
