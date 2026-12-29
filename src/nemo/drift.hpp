#pragma once
namespace nemo::drift {
// No new positions or control symbols. Move the angular component along
// one TRAIN direction, only as far as the late centroid (at most one
// centroid separation). Keep the length of the incoming residual fixed.
struct Rule { float axis[wide], late, gap; };
__global__ void advance(float* x,const Rule* rule) {
    auto r=x+size_t(blockIdx.x)*wide;
    int i=threadIdx.x;
    float a=0,b=0;
    for(int j=i;j<wide;j+=256) {
        a=fmaf(r[j],r[j],a);
        b=fmaf(r[j],rule->axis[j],b);
    }
    __shared__ float n[256],d[256];
    n[i]=a; d[i]=b; __syncthreads();
    for(int s=128;s;s/=2) {
        if(i<s) { n[i]+=n[i+s]; d[i]+=d[i+s]; }
        __syncthreads();
    }
    float size=sqrtf(n[0]);
    float amount=fminf(rule->gap*size,rule->late*size-d[0]);
    if(amount<=0) return;
    float factor=size*rsqrtf(n[0]+amount*(2.f*d[0]+amount));
    for(int j=i;j<wide;j+=256) r[j]=factor*fmaf(amount,rule->axis[j],r[j]);
}
inline int run(const Rule* rule, float* rows,const int* ids,int count,int before,
               const ThinkTokens& thought,hipStream_t stream) {
    // Opening marker is age 1. Leave 256 payload rows untouched. Only
    // intervene on ordinary payload; no penalty on the closing transition.
    int first=-1;
    for(int t=0;t<=count;t++) {
        if(t<count) before=thought.age(before,ids[t]);
        if(t<count && before>257 && ids[t]>=1000) {
            if(first<0) first=t;
        } else if(first>=0) {
            advance<<<t-first,256,0,stream>>>(rows+first*wide,rule);
            HIP_OK(hipGetLastError());
            first=-1;
        }
    }
    return before;
}
} // namespace nemo::drift
