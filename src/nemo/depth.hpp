#pragma once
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
// t2-renew: the committed count of one segment (renew.hpp), before the stage's DSA
// blocks read it. A replaced or replayed row also loses its old telemetry here.
__global__ void mark_rows(int age,int pos,int count,int* known,int* fired) {
    const int i=blockIdx.x*256+threadIdx.x;
    if(i>=count) return;
    known[pos+i]=renew::tally(pos ? known[pos-1] : 0,age,i);
    fired[pos+i]=0;
}
} // namespace nemo
