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

// D19. The logits of a GDP projection consume a single 3456-byte row
// 18528 times. Share that row through the read cache, not a second weight
// layout or a high-VGPR 8-row panel. Encode it just once per GPU pass.
__global__ void __launch_bounds__(256)
project_cached(const void* wq,const void* wk,const void* wv,const void* wd,const void* wb,const void* wg,
               const q8i::I* __restrict__ row,float* qkv,float* decay,float* beta,float* gate) {
    const int t=threadIdx.x, l=t%32;
    int r=blockIdx.x*8+t/32;
    const void* src;
    float* dest;
    int m;
    if (r<nq) { src=wq; dest=qkv; m=nq; }
    else if (r<nq+nk) { src=wk;dest=qkv+nq;m=nk;r-=nq; }
    else if (r<channels) { src=wv;dest=qkv+nq+nk;m=nv*steps;r-=nq+nk; }
    else if (r<channels+heads) { src=wd;dest=decay;m=heads;r-=channels; }
    else if (r<channels+heads+steps*heads) { src=wb;dest=beta;m=steps*heads;r-=channels+heads; }
    else { src=wg;dest=gate;m=nv;r-=channels+heads+steps*heads; }
    const auto* w=static_cast<const q8i::I*>(src);
    const auto* d=reinterpret_cast<const __half*>(w+2*m*96);
    auto* a=reinterpret_cast<const float*>(row+2*96);
    float z=0;
#pragma unroll
    for(int j=0;j<3;++j) {
        const int i=32*j+l,b=r*96+i;
        z=q8i::update(w[b],w[b+m*96],__half2float(d[b]),row[2*i],row[2*i+1],a[i],z);
    }
    for (int j=16;j;j>>=1) z+=__shfl_xor(z,j,64);
    if(!l) dest[r]=z;
}
