#pragma once
namespace nemo {
// Fixed H5 block-12 recipes. T2 adds a second shortcut evaluation only;
// the GDP, shared expert and committed layout stay single-visit.
static_assert(architecture::cuts[1]==12 && architecture::graph.blocks[12].moe &&
              architecture::graph.blocks[12].mixer==architecture::Mixer::GDP);
// One-based THINK age; release is the last steered ID. Rows outside take the
// stock block without extra launches. T1/T2 hold the shift until THINK ends.
// Relief lets go after one DSA selection's worth of rows, the complement of
// the rejected late onset. Closing THINK already removes the shift in one step.
constexpr int relief_release=dsa_detail::top;
constexpr bool steered(int age,int release) { return age>64 && age<=release; }
static_assert(relief_release==2048 && !steered(0,relief_release) && !steered(64,relief_release) &&
              steered(65,relief_release) && steered(2048,relief_release) && !steered(2049,relief_release));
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
} // namespace nemo
