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

    q8i::fused<true>(w, x, y, count, base);
}

// MID: two independent rows per half-wave. A 384-thread CTA packs the
// whole 3072-vector in two uniform rounds. Each lane then reads three
// G32 groups, not six, for its pair. The two rows never reduce together.
constexpr int mid_threads=384, mid_stride=mid_threads/32, mid_rows=2*mid_stride;
static_assert(nq%mid_rows==0 && nk%mid_rows==0 && (steps*nv)%mid_rows==0 &&
              heads%mid_rows==0 && (steps*heads)%mid_rows==0 && nv%mid_rows==0);
__global__ void __launch_bounds__(mid_threads)
project_mid(const void* wq,const void* wk,const void* wv,const void* wd,const void* wb,const void* wg,
            const float* __restrict__ x,float* __restrict__ raw) {
    using namespace q8i;
    constexpr int groups=96;
    static_assert(2*mid_threads==8*groups);
    __shared__ I codes[2*groups];
    __shared__ float scales[groups];
    const int t=threadIdx.x, lane=t%32;
#pragma unroll
    for (int j=0;j<2;++j) {
        const int i=t+j*mid_threads;
        unsigned q; float s;
        byte_digits(reinterpret_cast<const F*>(x)[i],q,s);
        reinterpret_cast<unsigned*>(codes)[i]=q;
        if (!(i%8)) scales[i/8]=s;
    }
    const int base=blockIdx.x*mid_rows;
    const void* src;
    int start, count;
    if (base<nq) { src=wq; start=0; count=nq; }
    else if (base<nq+nk) { src=wk; start=nq; count=nk; }
    else if (base<channels) { src=wv; start=nq+nk; count=steps*nv; }
    else if (base<channels+heads) { src=wd; start=channels; count=heads; }
    else if (base<channels+(1+steps)*heads) { src=wb; start=channels+heads; count=steps*heads; }
    else { src=wg; start=token_words-nv; count=nv; }
    const auto* w=static_cast<const I*>(src);
    const int size=count*groups, row=base+t/32;
    const auto* d=reinterpret_cast<const __half*>(w+2*size);
    __syncthreads();
    float a=0, b=0;
#pragma unroll
    for (int j=0;j<3;++j) {
        const int k=lane+32*j, l=(row-start)*groups+k, r=l+mid_stride*groups;
        const I lo=codes[2*k], hi=codes[2*k+1];
        const float scale=scales[k];
        a=q8i::update(w[l],w[size+l],__half2float(d[l]),lo,hi,scale,a);
        b=q8i::update(w[r],w[size+r],__half2float(d[r]),lo,hi,scale,b);
    }
    a=leader_sum<true>(a);
    b=leader_sum<true>(b);
    if (!lane) { raw[row]=a; raw[row+mid_stride]=b; }
}
