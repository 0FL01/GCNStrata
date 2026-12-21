#pragma once
// Laboratory recurrent graph. Inclusive physical indices, one stage per loop.
namespace nemo {
struct Depth {
    int lo=-1, hi=-1, visits=1;
    int reread=0; // active query window, not a physical block repeat
    bool think=false, step=false;
    float carry=0, gain=0, steer=0;
    int extra() const { return reread ? 0 : (hi-lo+1)*(visits-1); }
    explicit Depth(const std::string& name,int ctx) {
        if(name=="off") return;
        auto text=name;
        if(text.rfind("reread:",0)==0) {
            lo=hi=14;
            static_assert(architecture::graph.blocks[14].device==1 &&
                          architecture::graph.blocks[14].mixer==architecture::Mixer::DSA);
            std::istringstream arg(text.substr(7));
            char a,b;
            if(!(arg>>visits>>a>>reread>>b>>gain) || !(arg>>std::ws).eof() || a!=':' || b!=':' ||
               (visits!=1 && visits!=2) || reread<32 || reread>64 || !std::isfinite(gain) || fabsf(gain)>1)
                throw std::runtime_error("expected reread:1|2:32..64:gain (-1..1)");
            return;
        }
        if(auto pos=text.find(":steer:"); pos!=std::string::npos) {
            std::istringstream arg(text.substr(pos+7));
            if(!(arg>>steer) || !(arg>>std::ws).eof() || !std::isfinite(steer) || steer==0 || fabsf(steer)>16)
                throw std::runtime_error("invalid effort vector scale");
            think=true;
            text.resize(pos);
        } else if(text.size()>=5 && text.compare(text.size()-5,5,":step")==0) {
            think=step=true;
            text.resize(text.size()-5);
        } else if(text.size()>=6 && text.compare(text.size()-6,6,":think")==0) {
            think=true;
            text.resize(text.size()-6);
        }
        std::replace(text.begin(),text.end(),':',' ');
        std::istringstream in(text);
        if(!(in>>lo>>hi>>visits>>carry>>gain) || !(in>>std::ws).eof() || lo<0 || hi<lo || hi>=architecture::cuts.back()
           || visits<1 || visits>4 || !std::isfinite(carry) || !std::isfinite(gain) || fabsf(carry)>2 || fabsf(gain)>3
           || architecture::graph.blocks[lo].device!=architecture::graph.blocks[hi].device)
            throw std::runtime_error("expected NEMO_LOOP=lo:hi:visits:carry:gain[:think|:step]");
        // Stage 1 sees only the primary; siblings restart here from the
        // committed parent. No partial stage ranges or speculative chains.
        if(think && ((visits!=2 && !(steer && visits==1 && carry==0 && gain==0)) || architecture::graph.blocks[lo].device!=1))
            throw std::runtime_error("THINK depth requires stage 1 GDP T2");
        if(step && hi-lo>=3) throw std::runtime_error("step depth supports 1-3 GDP blocks");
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
// A contrastive translation learned at edge 0->1. Injection is gated by
// the token being consumed, not by whether it was guessed or accepted.
__global__ void translate(float* r,const float* delta,float scale) {
    int i=blockIdx.x*256+threadIdx.x;
    r[i]+=scale*delta[i%wide];
}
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
} // namespace nemo
