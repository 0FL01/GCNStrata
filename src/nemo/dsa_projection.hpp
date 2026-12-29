#pragma once

constexpr int cache_rows = 2*dim + idim, dense_rows = cache_rows + heads*dim;

// C1 research only. Three rank factors read the same normalized x as Q/K/V.
// First 12 groups compress x concurrently with the unchanged target projections.
struct BreadQkv {
    const float* a[3];
    float* rank[3];
};

__global__ void finish_qkv(BreadQkv factors,float* kv,float* q) {
    const int row = blockIdx.x*8 + threadIdx.x/32, lane=threadIdx.x%32;
    const int plane = row < 2*dim ? row/dim : 2;
    const float* b=factors.a[plane]+64*(3072+row-plane*dim)+lane;
    const float* z=factors.rank[plane]+lane;
    const float value=fmaf(b[32],z[32],fmaf(b[0],z[0],0.f));
    const float delta=q8i::leader_sum<true>(value);
    if (!lane) {
        float& y=plane==2 ? q[row-2*dim] : kv[row];
        y+=ldexpf(delta,4);
    }
}

// The grid ends after index K (MTP append), Q (dense), or index weights
// (sparse). Each matrix starts on a block boundary and owns its scale tail.
template<bool append_only,bool joint=false>
__global__ void project(const void* wk, const void* wv, const void* wik,
                        const void* wq, const void* wiq, const void* wiw,
                        const float* x, const float* qin, float* kv, float* ik,
                        float* q, float* iq, float* iw, BreadQkv factors) {
    constexpr int block = q8i::fused_rows;
    static_assert(dim % block == 0 && idim % block == 0 && ih % 2 == 0);
    static_assert(block==16);
    if constexpr(joint) {
        static_assert(!append_only);
        if (blockIdx.x<12) {
            const int plane=blockIdx.x/4;
            const int row=(blockIdx.x%4)*16+threadIdx.x/32,lane=threadIdx.x%32;
            const float* w=factors.a[plane]+3072*row+lane;
            float a=0;
            #pragma unroll 16
            for(int j=0;j<96;j++) a=fmaf(w[j*32],x[lane+j*32],a);
            a=q8i::leader_sum<true>(a);
            if(!lane) factors.rank[plane][row]=a;
            return;
        }
    }
    int base = (blockIdx.x - (joint?12:0)) * block;
    const void* w;
    float* y;
    int count;
    if (base < dim) {
        w = wk; y = kv; count = dim;
    } else if (base < 2*dim) {
        w = wv; y = kv + dim; count = dim; base -= dim;
    } else if (append_only || base < cache_rows) {
        w = wik; y = ik; count = idim; base -= 2*dim;
    } else if (base < dense_rows) {
        w = wq; y = q; count = heads*dim; base -= cache_rows;
    } else if (base < dense_rows + ih*idim) {
        w = wiq; y = iq; count = ih*idim; base -= dense_rows;
        x = qin; // Only index Q consumes normalized activations.
    } else {
        w = wiw; y = iw; count = ih; base -= dense_rows + ih*idim;
    }
    q8i::fused(w, x, y, count, base);
}
