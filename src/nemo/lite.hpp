#pragma once
#include "hyperloop.hpp"

namespace nemo::hyperloop {
// Tiny calibration adapter: predict the signed full-loop response amplitude
// directly from entry. No second history; read all of x before correcting it.
__global__ void amplitude(const float* x,const float* w,float* out) {
    int t=threadIdx.x;
    x+=blockIdx.x*width; w+=(blockIdx.x%3)*width;
    float ss=0, dot=0;
#pragma unroll
    for(int i=t;i<width;i+=256) {
        float a=x[i];
        ss=fmaf(a,a,ss);
        dot=fmaf(a,w[i],dot);
    }
    ss=plane_detail::reduce_first(ss);
    dot=plane_detail::reduce_first(dot);
    __shared__ float a[4], b[4];
    if(!(t&63)) { a[t>>6]=ss; b[t>>6]=dot; }
    __syncthreads();
    if(!t) out[blockIdx.x]=(b[0]+b[1]+b[2]+b[3])*rsqrtf((a[0]+a[1]+a[2]+a[3])/width+1e-5f);
}
__global__ void inject(float* x,const float* w,const float* a) {
    const int j=blockIdx.x*256+threadIdx.x, i=blockIdx.y*wide+j;
    a+=3*blockIdx.y;
    const float score=w[2*wide]+a[0]+a[1]+a[2];
    x[i]=fmaf(score,w[wide+j],x[i]);
}
} // namespace nemo::hyperloop
