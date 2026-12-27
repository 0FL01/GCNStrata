#pragma once
// Included inside nemo after Residual. Lite singleton only. Keep the norm
// consumer intact (including the compiler's stripe-specific contractions).
struct Seam {
    float* r;
    float keep[3], lw[3], scale[3];

    __device__ __forceinline__ void apply(int i, float v, const float (&x)[3]) const {
#pragma unroll
        for (int k=0;k<3;++k) {
            const float y=blend_with(x[k],v,keep[k],lw[k]);
            r[k*width+i]=scale[k]==1.f ? y : fmaf(scale[k],y-x[k],x[k]);
        }
    }
    template<int K> void project(const void* w,const float* x,hipStream_t s) const;
};

// Evaluate once on the same device as scaled_update. Pass the nine floats
// by value so no CTA needs to fetch gates after the projection finishes.
__global__ void prepare_seam(Seam* dst,float* r,const float* write,const float* retain,const float* scale) {
    const int k=threadIdx.x;
    if (!k) dst->r=r;
    if (k<3) {
        dst->keep[k]=fmaf(logistic(-retain[k]),-0.1f,1.f);
        dst->lw[k]=logistic(write[k]);
        dst->scale[k]=scale[k];
    }
}

// Preserve the stock CTA shape, encoding, ordered G32 loop and leader
// reduction. Only the 8 (Dense: 32) finished rows change destination.
// Fetch their old residuals up front. LDS rounds the projection to FP32
// and lets adjacent lanes issue contiguous stores for all three streams.
template<int K,int W>
__global__ void __launch_bounds__(64*W)
scaled_project(const q8i::I* w,const q8i::F* x,Seam seam) {
    constexpr int rows=2*W;
    static_assert(width%rows==0 && (K==48 || K==128 || K==384));
    const int t=threadIdx.x, base=blockIdx.x*rows, i=base+t;
    float old[3];
    if (t<rows) {
#pragma unroll
        for (int k=0;k<3;++k) old[k]=seam.r[k*width+i];
    }
    __shared__ float result[rows];
    if constexpr (K==384) {
        q8i::panel_rows<1,K,W,false,true>(w,x,result,width,1,base);
    } else {
        q8i::prefetch_rows<K,W,(K==48 ? 2 : 4),q8i::Plain,true>(w,x,result,width);
    }
    __syncthreads();
    if (t<rows) seam.apply(i,result[t],old);
}

template<int K>
void Seam::project(const void* w,const float* x,hipStream_t s) const {
    constexpr int W=K==384 ? 16 : 4;
    scaled_project<K,W><<<width/(2*W),64*W,0,s>>>(static_cast<const q8i::I*>(w),
                                                  reinterpret_cast<const q8i::F*>(x),*this);
}

// The route may still be running during shared Down. Keep its stream join
// where it was and consume both rows after it, not in the Down epilogue.
__global__ void scaled_route(Seam seam,const float* shared,const float* routed) {
    const int i=blockIdx.x*256+threadIdx.x;
    float old[3];
#pragma unroll
    for (int k=0;k<3;++k) old[k]=seam.r[k*width+i];
    seam.apply(i,shared[i]+routed[i],old);
}
