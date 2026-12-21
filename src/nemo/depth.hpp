#pragma once
// Laboratory recurrent graph. Inclusive physical indices, one stage per loop.
namespace nemo {
struct Depth {
    int lo=-1, hi=-1, visits=1;
    bool think=false, fold=false;
    float carry=0, gain=0, steer=0;
    bool adaptive() const { return steer<0; }
    int extra() const { return (hi-lo+1)*(visits-1); }
    explicit Depth(const std::string& name,int ctx) {
        if(name=="off") return;
        auto text=name;
        if(auto pos=text.find(":steer:"); pos!=std::string::npos) {
            std::istringstream arg(text.substr(pos+7));
            if(!(arg>>steer) || !(arg>>std::ws).eof() || !std::isfinite(steer) || steer==0 || fabsf(steer)>16)
                throw std::runtime_error("invalid effort vector scale");
            think=true;
            text.resize(pos);
        } else if(text.size()>=5 && text.compare(text.size()-5,5,":fold")==0) {
            fold=think=true;
            text.resize(text.size()-5);
        } else if(text.size()>=6 && text.compare(text.size()-6,6,":think")==0) {
            think=true;
            text.resize(text.size()-6);
        }
        std::replace(text.begin(),text.end(),':',' ');
        std::istringstream in(text);
        if(!(in>>lo>>hi>>visits>>carry>>gain) || !(in>>std::ws).eof() || lo<0 || hi<lo || hi>=architecture::cuts.back()
           || visits<1 || visits>4 || !std::isfinite(carry) || !std::isfinite(gain) || fabsf(carry)>2 || (!fold && fabsf(gain)>3)
           || architecture::graph.blocks[lo].device!=architecture::graph.blocks[hi].device)
            throw std::runtime_error("expected NEMO_LOOP=lo:hi:visits:carry:gain[:think]");
        if(fold) {
            static_assert(architecture::graph.blocks[16].mixer==architecture::Mixer::GDP && architecture::graph.blocks[16].moe);
            if(lo!=16 || hi!=16 || visits>2 || carry!=0.25f || ctx>8192)
                throw std::runtime_error("fold requires 16:16:{1,2}:0.25:gain:fold and ctx <= 8192");
            return;
        }
        // Stage 1 sees only the primary; siblings restart here from the
        // committed parent. No partial stage ranges or speculative chains.
        if(think && ((visits!=2 && !(steer && visits==1 && carry==0 && gain==0)) || architecture::graph.blocks[lo].device!=1))
            throw std::runtime_error("THINK depth requires stage 1 GDP T2");
        // Only the first block sees the residual where the vector was fit.
        if(adaptive() && (lo!=architecture::cuts[1] || hi!=lo || !architecture::graph.blocks[lo].moe))
            throw std::runtime_error("negative steering requires block 12 alone");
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
// Adapter layout per visit count: Win[16,wide], bias[16], Wout[16,wide].
constexpr int fold_rank=16, fold_words=fold_rank*(2*wide+1);
static_assert(wide==9216 && sizeof(float)==4);
// One CTA per (row, rank), fixed four-wave tree independent of tile size.
__global__ void fold_encode(float* z,const float* w,const float* after,const float* before) {
    int k=blockIdx.x, row=blockIdx.y, t=threadIdx.x;
    float sum=0;
    for(int j=t;j<wide;j+=256) {
        int i=row*wide+j;
        sum=fmaf(w[k*wide+j],after[i]-before[i],sum);
    }
    for(int d=32;d;d>>=1) sum+=__shfl_down(sum,d,64);
    __shared__ float part[4];
    if(!(t%64)) part[t/64]=sum;
    __syncthreads();
    if(!t) z[row*fold_rank+k]=part[0]+part[1]+part[2]+part[3]+w[fold_rank*wide+k];
}
__global__ void fold_apply(float* row,const float* y1,const float* z,const float* w,float gain) {
    int j=blockIdx.x*256+threadIdx.x, i=blockIdx.y*wide+j;
    float sum=0;
#pragma unroll
    for(int k=0;k<fold_rank;++k)
        sum=fmaf(w[fold_rank*(wide+1)+k*wide+j],z[blockIdx.y*fold_rank+k],sum);
    row[i]=fmaf(gain,sum,y1[i]);
}
// A contrastive translation learned at edge 0->1. Injection is gated by
// the token being consumed, not by whether it was guessed or accepted.
__global__ void translate(float* r,const float* delta,float scale) {
    int i=blockIdx.x*256+threadIdx.x;
    r[i]+=scale*delta[i%wide];
}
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
