#pragma once
// Laboratory recurrent graph. Inclusive physical indices, one stage per loop.
namespace nemo {
struct Depth {
    int lo=-1, hi=-1, visits=1;
    bool think=false, local=false;
    float carry=0, gain=0;
    int extra() const { return (hi-lo+1)*(visits-1); }
    explicit Depth(const std::string& name,int ctx) {
        if(name=="off") return;
        auto text=name;
        if(text.size()>=6 && text.compare(text.size()-6,6,":local")==0) {
            local=true;
            text.resize(text.size()-6);
        } else if(text.size()>=6 && text.compare(text.size()-6,6,":think")==0) {
            think=true;
            text.resize(text.size()-6);
        }
        std::replace(text.begin(),text.end(),':',' ');
        std::istringstream in(text);
        if(!(in>>lo>>hi>>visits>>carry>>gain) || !(in>>std::ws).eof() || lo<0 || hi<lo || hi>=architecture::cuts.back()
           || visits<1 || visits>4 || !std::isfinite(carry) || !std::isfinite(gain) || fabsf(carry)>2 || fabsf(gain)>3
           || architecture::graph.blocks[lo].device!=architecture::graph.blocks[hi].device)
            throw std::runtime_error("expected NEMO_LOOP=lo:hi:visits:carry:gain[:think] or lo:hi:1|2:cap:gain:local");
        // Local visits share the physical block. The carry field instead
        // caps the correction RMS relative to the original MoE output.
        if(local) {
            if(visits>2 || carry<0) throw std::runtime_error("expected lo:hi:1|2:cap:gain:local");
            for(int i=lo;i<=hi;i++) {
                auto b=architecture::graph.blocks[i];
                if(b.mixer!=architecture::Mixer::GDP || !b.moe)
                    throw std::runtime_error("local refinement requires GDP+MoE");
            }
            return;
        }
        // Stage 1 sees only the primary; siblings restart here from the
        // committed parent. No partial stage ranges or speculative chains.
        if(think && (visits!=2 || architecture::graph.blocks[lo].device!=1))
            throw std::runtime_error("THINK depth requires stage 1 GDP T2");
        // Bound extra KV to one short-context target pair. Both loops stay
        // wholly outside the Pipe3 split stage (14 speculative, 34 verified).
        if(!think && visits==2 && ((lo==14 && hi==17) || (lo==34 && hi==36))) {
            if(ctx>16384) throw std::runtime_error("DSA depth requires ctx <= 16384");
            return;
        }
        for(int i=lo;i<=hi;i++) if(architecture::graph.blocks[i].mixer!=architecture::Mixer::GDP)
            throw std::runtime_error(think ? "THINK depth requires GDP only" : "expected a GDP span or DSA T2 at 14:17 or 34:36");
    }
};
// One CTA per lane and position. Each feedback visit mixes towards the last
// output at the original scale, not towards an ever-growing residual sum.
__global__ void feedback(float* r, const float* x, float* first, float carry) {
    int base=blockIdx.x*width, t=threadIdx.x;
    __shared__ float ax[4], ay[4];
    float xx=0, yy=0;
    for(int j=t;j<width;j+=256) {
        float a=x[base+j], b=r[base+j];
        xx+=a*a; yy+=b*b;
        if(first) first[base+j]=b;
    }
    for(int i=32;i;i/=2) { xx+=__shfl_down(xx,i,64); yy+=__shfl_down(yy,i,64); }
    if(!(t%64)) { ax[t/64]=xx; ay[t/64]=yy; }
    __syncthreads();
    float scale=sqrtf((ax[0]+ax[1]+ax[2]+ax[3]+1e-8f)/(ay[0]+ay[1]+ay[2]+ay[3]+1e-8f));
    for(int j=t;j<width;j+=256) {
        int k=base+j;
        r[k]=carry==0 ? x[k] : x[k]+carry*(scale*r[k]-x[k]);
    }
}
__global__ void depth_output(float* r,const float* ref,float g,bool single) {
    int i=blockIdx.x*256+threadIdx.x;
    float a=ref[i], b=r[i];
    // One-visit control: amplify/attenuate the block delta, no recurrence.
    r[i]=single ? b+g*(b-a) : (g==0 ? a : a+g*(b-a));
}
// Retain was already applied once. Adjust only the written expert signal,
// including the shared branch, with an optional per-token RMS trust bound.
__global__ void local_delta(float* r,const float* first,const float* second,const float* write,float gain,float cap) {
    if(gain==0) return;
    int t=threadIdx.x;
    r+=blockIdx.x*wide;
    first+=blockIdx.x*width;
    if(second) second+=blockIdx.x*width;
    float d[12], aa=0, dd=0;
    for(int j=0;j<12;j++) {
        int i=t+j*256;
        float a=first[i];
        d[j]=gain*(second ? second[i]-a : a);
        aa+=a*a; dd+=d[j]*d[j];
    }
    float scale=1;
    if(cap>0) {
        __shared__ float ax[4], dx[4];
        for(int i=32;i;i/=2) { aa+=__shfl_down(aa,i,64); dd+=__shfl_down(dd,i,64); }
        if(!(t%64)) { ax[t/64]=aa; dx[t/64]=dd; }
        __syncthreads();
        scale=fminf(1.f,cap*sqrtf((ax[0]+ax[1]+ax[2]+ax[3])/(dx[0]+dx[1]+dx[2]+dx[3]+1e-20f)));
    }
    for(int k=0;k<3;k++) {
        float w=2*logistic(write[k])*scale;
        for(int j=0;j<12;j++) r[k*width+t+j*256]+=w*d[j];
    }
}
} // namespace nemo
