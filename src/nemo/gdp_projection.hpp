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
// Pipeline the small rate matrices alongside ONE canonical encoding of x.
__global__ void __launch_bounds__(512) rates_encode(
        precision::Matrix d,precision::Matrix b,const float* x,float* decay,float* beta,unsigned* codes) {
    constexpr int groups=(decay_span+beta_span)/16;
    if(blockIdx.x>=groups){
        int i=(blockIdx.x-groups)*512+threadIdx.x;
        if(i<768){
            unsigned h;float scale;
            q8i::digits(reinterpret_cast<const q8i::F*>(x)[i],h,scale);
            codes[i]=h;
            if(i%8==0) reinterpret_cast<float*>(codes+768)[i/8]=scale;
        }
        return;
    }
    const int base=blockIdx.x*16;
    const bool first=base<decay_span;
    precision::fused_3072(first?d:b,x,first?decay:beta,first?heads:steps*heads,first?base:base-decay_span);
}
template<int R>
__global__ void __launch_bounds__(256) coded_projection(
        const void* wq,const void* wk,const void* wv,const void* wg,
        const unsigned* codes,float* qkv,float* gate) {
    using q8i::I;
    int base=(blockIdx.x*8+threadIdx.x/32)*R;
    const void* w;
    float* y;
    int count;
    if(base<nq) { w=wq;y=qkv;count=nq; }
    else if(base<nq+nk) { w=wk;y=qkv+nq;count=nk;base-=nq; }
    else if(base<channels) { w=wv;y=qkv+nq+nk;count=steps*nv;base-=nq+nk; }
    else { w=wg;y=gate;count=nv;base-=channels; }
    int lane=threadIdx.x%32;
    auto* a=reinterpret_cast<const I*>(codes);
    auto* m=static_cast<const I*>(w);
    const int S=96*count;
    float sums[R]={};
#pragma unroll
    for(int k=lane;k<96;k+=32){
        I lo=a[2*k],hi=a[2*k+1];
        const float sc=reinterpret_cast<const float*>(codes+768)[k];
#pragma unroll
        for(int r=0;r<R;++r){
            const int j=(base+r)*96+k;
            float sw=__half2float(reinterpret_cast<const __half*>(m+2*S)[j]);
            sums[r]=q8i::update(m[j],m[j+S],sw,lo,hi,sc,sums[r]);
        }
    }
    float z=q8i::scatter<32,R>(sums,lane);
    if(!(lane%(32/R)))y[base+lane/(32/R)]=z;
}
__global__ void __launch_bounds__(512)
project_low(const void* wq, const void* wk, const void* wv,
              const void* wd, precision::Matrix fd,
              const void* wb, precision::Matrix fb,
              const void* wg, const float* __restrict__ x,
              float* qkv, float* decay, float* beta, float* gate) {
    int base = blockIdx.x * q8i::fused_rows;
    {
        if (base >= channels && base < channels + decay_span) {
            precision::low_register(fd, x, decay, heads, base - channels);
            return;
        }
    }
    {
        if (base >= channels + decay_span && base < channels + decay_span + beta_span) {
            precision::low_register(fb, x, beta, steps * heads, base - channels - decay_span);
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

// Rate matrices are small: convert scaled halves to float in registers,
// keeping the full float activation and avoiding any CTA-level resource.
__device__ __forceinline__ void rate_fma(precision::Matrix m,const float* x,float* y,int count,int base) {
    const int row=base+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=count) return;
    const auto* src=reinterpret_cast<const q8i::F*>(x);
    float z=0.f;
#pragma unroll 1
    for(int i=lane;i<384;i+=32) {
        const auto w=m.weights[row*384+i];
        const auto a=src[2*i], b=src[2*i+1];
#pragma unroll
        for(int j=0;j<4;++j) {
            float2 v=__half22float2(precision::halves(w[j]));
            const auto t=j<2?a:b;
            z=fmaf(v.x,t[2*(j%2)],z);
            z=fmaf(v.y,t[2*(j%2)+1],z);
        }
    }
#pragma unroll
    for(int d=16;d;d>>=1)z+=__shfl_xor(z,d,64);
    if(!lane)y[row]=z*m.scales[row];
}
__global__ void __launch_bounds__(512) wide_rates(precision::Matrix d,precision::Matrix b,const float* x,float* decay,float* beta) {
    const int base=blockIdx.x*16;
    bool first=base<decay_span;
    rate_fma(first?d:b,x+blockIdx.y*3072,first?decay+blockIdx.y*heads:beta+blockIdx.y*steps*heads,
             first?heads:steps*heads,first?base:base-decay_span);
}
__global__ void __launch_bounds__(512)
project_wide(const void* wq, const void* wk, const void* wv,
              const void* wd, precision::Matrix fd,
              const void* wb, precision::Matrix fb,
              const void* wg, const float* __restrict__ x,
              float* qkv, float* decay, float* beta, float* gate) {
    int base = blockIdx.x * q8i::fused_rows;
    {
        if (base >= channels && base < channels + decay_span) {
            rate_fma(fd, x, decay, heads, base - channels);
            return;
        }
    }
    {
        if (base >= channels + decay_span && base < channels + decay_span + beta_span) {
            rate_fma(fb, x, beta, steps * heads, base - channels - decay_span);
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

// Launch the long chains FIRST, one wave per scalar. Every lane reads
// consecutive aligned octets; no LDS, activation rounding or branch tail.
__device__ __forceinline__ void wave_rate(precision::Matrix d,precision::Matrix b,const float* x,float* decay,float* beta) {
    const int idx=blockIdx.x*8+threadIdx.x/64,lane=threadIdx.x%64;
    const bool first=idx<heads;
    const auto m=first ? d : b;
    const int row=first?idx:idx-heads;
    const auto* src=reinterpret_cast<const q8i::F*>(x+blockIdx.y*3072);
    const float inv=m.scales[row];
    float a=0.f,c=0.f;
#pragma unroll 2
    for(int i=lane;i<384;i+=64) {
        const auto w=m.weights[row*384+i];
        const auto lo=src[2*i], hi=src[2*i+1];
#pragma unroll
        for(int j=0;j<4;++j) {
            float2 v=__half22float2(precision::halves(w[j]));
            const auto t=j<2?lo:hi;
            a=fmaf(v.x,t[2*(j%2)],a);
            c=fmaf(v.y,t[2*(j%2)+1],c);
        }
    }
    const float z=sum64(a+c);
    if(!lane) (first?decay+blockIdx.y*heads:beta+blockIdx.y*steps*heads)[row]=z*inv;
}
__global__ void __launch_bounds__(512) wave_rates(precision::Matrix d,precision::Matrix b,const float* x,float* decay,float* beta) {
    wave_rate(d,b,x,decay,beta);
}

__global__ void __launch_bounds__(512) project_rates(precision::Matrix d,precision::Matrix b,float* decay,float* beta,
        const void* wq,const void* wk,const void* wv,const void* wg,
        const float* x,float* qkv,float* gate) {
    constexpr int n=(steps+1)*heads/8;
    if(blockIdx.x<n) return wave_rate(d,b,x,decay,beta);
    int base=(blockIdx.x-n)*16;
    const void* w;
    float* y;
    int count;
    if(base<nq) { w=wq;y=qkv;count=nq; }
    else if(base<nq+nk) { w=wk;y=qkv+nq;count=nk;base-=nq; }
    else if(base<channels) { w=wv;y=qkv+nq+nk;count=steps*nv;base-=nq+nk; }
    else { w=wg;y=gate;count=nv;base-=channels; }
    q8i::fused(w,x,y,count,base);
}
