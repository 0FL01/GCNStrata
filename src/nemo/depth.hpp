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
// NEMO_LOOP=neutral: route_response less its component along delta, one CTA per
// row. size2 is |delta|^2 over all three lanes.
__global__ void neutral_response(float* r,const float* primary,const float* probe,const float* delta,
                                 const float* write,float gain,float size2,int age,loop::Visit* visits) {
    static_assert(width==12*256 && wide==3*width);
    __shared__ float part[4];
    const int t=threadIdx.x, row=blockIdx.x;
    r+=row*wide; primary+=row*width; probe+=row*width;
    float lane[3], d[12], along=0;
    for(int k=0;k<3;++k) lane[k]=2.f*logistic(write[k]);
    for(int j=0;j<12;++j) {
        const int i=j*256+t;
        d[j]=gain*(probe[i]-primary[i]);
        along+=d[j]*(lane[0]*delta[i]+lane[1]*delta[i+width]+lane[2]*delta[i+2*width]);
    }
    along=moe_detail::sum_wave(along);
    if(!(t&63)) part[t>>6]=along;
    __syncthreads();
    const float c=loop::redosed((part[0]+part[1])+(part[2]+part[3]),size2);
    for(int j=0;j<12;++j) for(int k=0;k<3;++k) {
        const int i=k*width+j*256+t;
        const float u=loop::neutral(d[j]*lane[k],c,delta[i]);
        if(u!=0) r[i]+=u;
    }
    if(!t) visits[row]=loop::taken(age+row,c);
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
// NEMO_LOOP=memory: the normalized expert input of the held visit, one CTA per
// row. r is the residual the first visit read (T1's shift included), u the raw
// GDP output of the same token, delta the effort vector. A GDP write is one row
// scaled per lane, so the expert read turns it into a multiple of u; retain is
// left out, it only decays p. With no step this is wide_norm of r.
__global__ void memory_input(const float* r,const float* u,const float* delta,const float* read,const float* write,
                             const float* gain,int age,float* y,int* bounded) {
    static_assert(width==12*256 && wide==3*width);
    constexpr int sums=5;
    __shared__ float part[sums][4];
    const int t=threadIdx.x, row=blockIdx.x;
    r+=row*wide; u+=row*width; y+=row*width;
    const float ramp=loop::ramp(age+row);
    float scale=0;
    for(int k=0;k<3;++k) scale+=read[k]*(2.f*logistic(write[k]));
    float a[12], m[12], v[sums]={}; // pp, mm, pm, ss, ps
    for(int j=0;j<12;++j) {
        const int i=j*256+t;
        a[j]=read[0]*r[i]+read[1]*r[i+width]+read[2]*r[i+2*width];
        m[j]=scale*u[i];
        const float s=ramp*(read[0]*delta[i]+read[1]*delta[i+width]+read[2]*delta[i+2*width]);
        v[0]+=a[j]*a[j]; v[1]+=m[j]*m[j]; v[2]+=a[j]*m[j]; v[3]+=s*s; v[4]+=a[j]*s;
    }
    for(int j=0;j<sums;++j) {
        v[j]=moe_detail::sum_wave(v[j]);
        if(!(t&63)) part[j][t>>6]=v[j];
    }
    __syncthreads();
    for(int j=0;j<sums;++j) v[j]=part[j][0]+part[j][1]+part[j][2]+part[j][3];
    const loop::Turn x=loop::turn(v[0],v[1],v[2],v[3],v[4]);
    const float inv=rsqrtf(x.norm/width+1e-5f);
    for(int j=0;j<12;++j) {
        const int i=j*256+t;
        const float z=x.share==0.f ? a[j] : a[j]+x.share*(m[j]-x.along*a[j]);
        y[i]=z*inv*gain[i];
    }
    if(!t) bounded[row]=x.share>0.f && x.share<1.f ? loop::capped : 0;
}
// loop_response wrote the records of these rows just before.
__global__ void loop_flags(const int* flags,int n,loop::Visit* visits) {
    const int i=blockIdx.x*256+threadIdx.x;
    if(i<n) visits[i].flags=flags[i];
}
// NEMO_LOOP=deep: these rows ran as T1.
__global__ void loop_rest(int age,int n,loop::Visit* visits) {
    const int i=blockIdx.x*256+threadIdx.x;
    if(i<n) visits[i]={age+i,loop::capped,0.f,0.f};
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
// NEMO_LOOP=exit: signals and gains of one row per CTA. a, h and b are the
// expanded primary, held and rerouted outputs; before and after the router
// logits of a and b. dose is the norm of the actual correction over |a|, by
// polarization, so that no second pass over the rows is needed.
__global__ void exit_gate(const float* a,const float* h,const float* b,const float* fit,
                          const float* before,const float* after,const float* bias,
                          const int* first,const int* second,loop::Exit exit,int age,
                          float* gains,loop::Visit* visits,loop::Signal* signals) {
    using namespace moe_detail;
    constexpr int sums=6, rows=gdp_detail::nv;
    static_assert(width==12*256 && rows==6*256 && experts==2*256);
    __shared__ float part[sums+3][4];
    const int t=threadIdx.x, row=blockIdx.x;
    a+=row*width; h+=row*width; b+=row*width; fit+=row*2*rows;
    before+=row*experts; after+=row*experts; first+=row*picks; second+=row*picks;
    float v[sums]={}; // |a|^2, |h-a|^2, |b-h|^2, |b-a|^2, miss, total
    for(int j=0;j<12;++j) {
        const float x=a[j*256+t], y=h[j*256+t], z=b[j*256+t];
        v[0]+=x*x; v[1]+=(y-x)*(y-x); v[2]+=(z-y)*(z-y); v[3]+=(z-x)*(z-x);
    }
    for(int j=0;j<6;++j) { v[4]+=fit[2*(j*256+t)]; v[5]+=fit[2*(j*256+t)+1]; }
    // Lowest selected and highest other score of the new route, and the largest
    // score change over both selections. All as maxima.
    const float none=-__builtin_inff();
    float low=none, high=none, move=none;
    for(int j=0;j<2;++j) {
        const int id=j*256+t;
        const float x=1.f/(1.f+expf(-before[id])), y=1.f/(1.f+expf(-after[id])), score=y+bias[id];
        bool was=false, is=false;
        for(int k=0;k<picks;++k) { was|=first[k]==id; is|=second[k]==id; }
        if(is) low=fmaxf(low,-score); else high=fmaxf(high,score);
        if(was || is) move=fmaxf(move,fabsf(y-x));
    }
    for(int j=0;j<sums;++j) v[j]=sum_wave(v[j]);
    low=gate_detail::wave_max(low); high=gate_detail::wave_max(high); move=gate_detail::wave_max(move);
    if(!(t&63)) {
        for(int j=0;j<sums;++j) part[j][t>>6]=v[j];
        part[sums][t>>6]=low; part[sums+1][t>>6]=high; part[sums+2][t>>6]=move;
    }
    __syncthreads();
    if(t) return;
    for(int j=0;j<sums;++j) v[j]=(part[j][0]+part[j][1])+(part[j][2]+part[j][3]);
    float top[3];
    for(int j=0;j<3;++j) {
        const float* p=part[sums+j];
        top[j]=fmaxf(fmaxf(p[0],p[1]),fmaxf(p[2],p[3]));
    }
    const float f=loop::familiar(v[4],v[5]), d=loop::decisive(-top[0]-top[1],top[2]);
    const float held=loop::opening(exit.held,f,d), route=loop::opening(exit.route,f,d);
    gains[2*row]=held; gains[2*row+1]=route;
    // |held*(h-a)+route*(b-h)|^2 = held*route*|b-a|^2 + (held-route)*(held*|h-a|^2-route*|b-h|^2)
    const float energy=fmaxf(0.f,held*route*v[3]+(held-route)*(held*v[1]-route*v[2]));
    int flags=fabsf(held)>=loop::gain || fabsf(route)>=loop::gain ? loop::capped : 0;
    for(int k=0;k<picks;++k) {
        bool found=false;
        for(int m=0;m<picks;++m) found|=first[m]==second[k];
        if(!found) flags|=loop::switched;
    }
    const float size=v[0]+1e-20f;
    visits[row]={age+row,flags,sqrtf(v[3]/size),sqrtf(energy/size)};
    signals[row]={f,d,held,route,v[1]/size,v[2]/size};
}
// NEMO_LOOP_EXIT=witness, after exit_gate at T2's gains; one thread per row.
// probe and block are the router logits of b and of the finished T1 block.
__global__ void exit_witness(const int* first,const int* second,const float* probe,const float* block,
                             const float* bias,int n,float* gains,loop::Visit* visits,loop::Signal* signals) {
    using moe_detail::experts;
    using moe_detail::picks;
    const int i=blockIdx.x*256+threadIdx.x;
    if(i>=n) return;
    const float trust=loop::corroborated(first+i*picks,second+i*picks,picks,probe+i*experts,block+i*experts,bias);
    loop::admit(trust,gains+2*i,visits[i],signals[i]);
}
__global__ void exit_write(float* r,const float* a,const float* h,const float* b,const float* gains,const float* write) {
    int i=blockIdx.x*256+threadIdx.x;
    const float* g=gains+2*(i/width);
    const float d=loop::correction(a[i],h[i],b[i],g[0],g[1]);
    if(d==0) return;
    for(int lane=0;lane<3;++lane)
        r[(i/width)*wide+lane*width+i%width]+=d*(2.f*logistic(write[lane]));
}
} // namespace nemo
