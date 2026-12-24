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
// t2-credit only. A stateless scalar per THINK row scales the T2 response:
// .5*(1+limit*tanh(v.x+offset)), x = the probe's normalized shortcut input.
// All-zero v and offset give exactly .5. One launch shape for one row or a
// tile and a fixed reduction, so decode, prefill and replay agree. out is
// {gain, raw v.x+offset}; nothing here enters a checkpoint.
__global__ void credit_gate(const float* x,const float* v,float offset,float limit,float* out) {
    __shared__ float partial[4];
    const int t=threadIdx.x;
    x+=blockIdx.x*width;
    float u=0;
#pragma unroll
    for(int j=0;j<12;++j) u=fmaf(x[j*256+t],v[j*256+t],u);
    u=moe_detail::sum_wave(u);
    if(!(t&63)) partial[t>>6]=u;
    __syncthreads();
    if(t) return;
    u=((partial[0]+partial[1])+(partial[2]+partial[3]))+offset;
    out[2*blockIdx.x]=0.5f*(1.f+limit*tanhf(u));
    out[2*blockIdx.x+1]=u;
}
// route_response with a gain per row. Keep that kernel's expressions.
__global__ void credit_response(float* r,const float* primary,const float* probe,const float* write,const float* gate) {
    int i=blockIdx.x*256+threadIdx.x;
    float gain=gate[2*(i/width)];
    float d=gain*(probe[i]-primary[i]);
    if(d==0) return;
    for(int lane=0;lane<3;++lane)
        r[(i/width)*wide+lane*width+i%width]+=d*(2.f*logistic(write[lane]));
}
} // namespace nemo
