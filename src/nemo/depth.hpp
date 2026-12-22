#pragma once
#include "loop.hpp"
namespace nemo {
// Fixed H5 block-12 recipes. T2 adds a second shortcut evaluation only;
// the GDP, shared expert and committed layout stay single-visit.
static_assert(architecture::cuts[1]==12 && architecture::graph.blocks[12].moe &&
              architecture::graph.blocks[12].mixer==architecture::Mixer::GDP);
// Leave the first 64 IDs alone, then ramp over 128 IDs. The probe
// changes only the shortcut input, never the main GDP or shared expert.
__global__ void ramp_input(float* r,float* probe,const float* delta,int age,float scale,float carry) {
    int i=blockIdx.x*256+threadIdx.x;
    float ramp=fminf(1.f,(age+int(i/wide)-64)*(1.f/128));
    float shift=(scale*ramp)*delta[i%wide];
    float v=r[i]+shift;
    r[i]=v;
    if(probe) probe[i]=carry==0 ? v : v+carry*shift;
}
// Condition the correction on expert sensitivity to effort. Apply only
// the difference in writes, never a second retain or shared-FFN update.
__global__ void route_response(float* r,const float* primary,const float* probe,const float* write,float gain) {
    int i=blockIdx.x*256+threadIdx.x;
    float d=gain*(probe[i]-primary[i]);
    if(d==0) return;
    for(int lane=0;lane<3;++lane)
        r[(i/width)*wide+lane*width+i%width]+=d*(2.f*logistic(write[lane]));
}
// Record what route_response is about to apply (NEMO_LOOP=fixed). Reads both
// expanded routes, one CTA per row; the correction itself stays T2's kernel.
__global__ void loop_response(const float* primary,const float* probe,int age,float gain,loop::Visit* visits) {
    static_assert(width==12*256);
    __shared__ float size[4], moved[4];
    const int t=threadIdx.x, row=blockIdx.x;
    primary+=row*width; probe+=row*width;
    float a=0, b=0;
    for(int j=0;j<12;++j) {
        const float x=primary[j*256+t], d=probe[j*256+t]-x;
        a+=x*x; b+=d*d;
    }
    a=moe_detail::sum_wave(a); b=moe_detail::sum_wave(b);
    if(!(t&63)) { size[t>>6]=a; moved[t>>6]=b; }
    __syncthreads();
    if(t) return;
    const float rel=sqrtf(((moved[0]+moved[1])+(moved[2]+moved[3]))/((size[0]+size[1])+(size[2]+size[3])+1e-20f));
    visits[row]={age+row,0,rel,gain*rel};
}
// Research second visit (loop.hpp). One CTA per row: replace the second mix
// by the gated difference from the first. Gating before the expansion keeps
// its 8-bit input scale relative to the difference, not to two full writes.
__global__ void loop_gate(const float* first,float* z,int age,bool apply,const int* before,const int* ids,
                          loop::Visit* visits) {
    using moe_detail::latent;
    using moe_detail::picks;
    static_assert(latent==3*256);
    __shared__ float size[4], moved[4];
    const int t=threadIdx.x, row=blockIdx.x;
    first+=row*latent; z+=row*latent;
    float d[3], a=0, b=0;
    for(int j=0;j<3;++j) {
        const float x=first[j*256+t];
        d[j]=z[j*256+t]-x;
        a+=x*x; b+=d[j]*d[j];
    }
    a=moe_detail::sum_wave(a); b=moe_detail::sum_wave(b);
    if(!(t&63)) { size[t>>6]=a; moved[t>>6]=b; }
    __syncthreads();
    const float rel=sqrtf(((moved[0]+moved[1])+(moved[2]+moved[3]))/((size[0]+size[1])+(size[2]+size[3])+1e-20f));
    const float full=loop::dose(rel), dose=full*loop::ramp(age+row);
    const float g=apply && dose>0.f ? dose/rel : 0.f;
    for(int j=0;j<3;++j) z[j*256+t]=g==0.f ? 0.f : g*d[j];
    if(t) return;
    int flags=full>=loop::limit ? loop::capped : 0;
    if(before) for(int k=0;k<picks;++k) {
        bool found=false;
        for(int m=0;m<picks;++m) found|=before[row*picks+m]==ids[row*picks+k];
        if(!found) flags|=loop::switched;
    }
    visits[row]={age+row,flags,rel,dose};
}
// The expanded difference through the routed write gains. A closed gate
// leaves the residual bits alone, including the sign of zero.
__global__ void loop_write(float* r,const float* delta,const float* write) {
    int i=blockIdx.x*256+threadIdx.x;
    const float d=delta[i];
    if(d==0) return;
    for(int lane=0;lane<3;++lane)
        r[(i/width)*wide+lane*width+i%width]+=d*(2.f*logistic(write[lane]));
}
} // namespace nemo
