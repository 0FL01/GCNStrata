#pragma once

// Included inside nemo::gdp_detail. Only input projections share x; the
// output projection must wait for recurrence and gate normalization.
// Pad the two short matrices so a 16-row CTA never straddles matrices.
constexpr int decay_span = ((heads + 15) / 16) * 16;
constexpr int beta_span = ((steps * heads + 15) / 16) * 16;
constexpr int integer_rows = channels + decay_span + beta_span + nv;
static_assert(nq % 32 == 0 && nk % 32 == 0 && (steps * nv) % 32 == 0 && nv % 32 == 0);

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

    q8i::fused(w, x, y, count, base);
}

// Preserves the single fused input projection launch when decay and/or beta
// are upgraded to scaled FP16 while Q/K/V/gate remain Q8.
template<bool DecayFp16, bool BetaFp16>
__global__ void __launch_bounds__(512)
project_mixed(const void* wq, const void* wk, const void* wv,
              const void* wd, precision::Matrix fd,
              const void* wb, precision::Matrix fb,
              const void* wg, const float* __restrict__ x,
              float* qkv, float* decay, float* beta, float* gate) {
    int base = blockIdx.x * q8i::fused_rows;
    if constexpr (DecayFp16) {
        if (base >= channels && base < channels + decay_span) {
            precision::fused_3072(fd, x, decay, heads, base - channels);
            return;
        }
    }
    if constexpr (BetaFp16) {
        if (base >= channels + decay_span && base < channels + decay_span + beta_span) {
            precision::fused_3072(fb, x, beta, steps * heads, base - channels - decay_span);
            return;
        }
    }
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
    q8i::fused(w, x, y, count, base);
}

// Do not make the 18K-row input grid pay the register cost of two
// unrelated matrix formats. Keep a single contiguous qkv/gate launch.
template<bool Prefetch>
__global__ void __launch_bounds__(512) main_projection(
        const void* wq,const void* wk,const void* wv,const void* wg,
        const float* x,float* qkv,float* gate) {
    int base=blockIdx.x*16;
    const void* w;
    float* y;
    int count;
    if(base<nq) { w=wq;y=qkv;count=nq; }
    else if(base<nq+nk) { w=wk;y=qkv+nq;count=nk;base-=nq; }
    else if(base<channels) { w=wv;y=qkv+nq+nk;count=steps*nv;base-=nq+nk; }
    else { w=wg;y=gate;count=nv;base-=channels; }
    if constexpr(Prefetch) q8i::prefetched_3072(w,x,y,count,base);
    else q8i::fused(w,x,y,count,base);
}
__global__ void __launch_bounds__(512) rates(
        precision::Matrix d,precision::Matrix b,const float* x,float* decay,float* beta) {
    const int base=blockIdx.x*16;
    const bool first=base<decay_span;
    precision::fused_3072(first?d:b,x,first?decay:beta,first?heads:steps*heads,first?base:base-decay_span);
}
