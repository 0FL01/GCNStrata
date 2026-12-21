#pragma once
// Only unfiltered T=1. Exp(logit) in a common, unshifted range lets us
// accumulate all contiguous tile prefixes on the host without 1024 rescales.
// A tile certifies only its own first maximum. Anything else uses the
// original, still-intact projection and seed, never a conditional redraw.
namespace unit_draw {
constexpr int size=256, count=vocab/size;
struct Tile { double mass, before; float peak; int id; };
static_assert(sizeof(Tile)==24 && count%16==0);

inline int pick(const Tile* t, double u) {
    double total=0;
    for (int i=0;i<count;++i) total+=t[i].mass;
    double prefix=0;
    const double draw=u*total, guard=0x1p-32*total;
    // All terms are positive and in [exp(-256),exp(256)]. No underflow,
    // even after subtracting the global maximum in the reference sampler.
    // The guard covers the same two serial FP64 sums as cdf_detail plus
    // device exp, tree sums, host tile sums and the common change of scale.
    for (int i=0;i<count;++i) {
        double end=prefix+t[i].mass;
        if (end>draw) {
            double begin=prefix+t[i].before;
            if (draw-begin>guard && begin+std::exp(double(t[i].peak))-draw>guard) return t[i].id;
            return -1;
        }
        prefix=end;
    }
    return -1;
}

#ifdef __HIP__
__global__ void reduce(const float* scores, Tile* tiles, int offset) {
    int lane=threadIdx.x%64, i=blockIdx.x*4+threadIdx.x/64;
    top_detail::Best best{-__builtin_inff(),vocab};
    bool special=false;
    double e[4];
#pragma unroll
    for (int j=0;j<4;++j) {
        int pos=size*i+64*j+lane;
        float x=scores[pos];
        unsigned bits=__float_as_uint(x)&0x7fffffffu;
        special|=bits>0x43800000u || (bits && bits<0x00800000u);
        best=top_detail::better(best,{x,pos});
        e[j]=exp(double(x));
    }
    if (__any(special)) { if (!lane) tiles[i].id=-1; return; }
    best=top_detail::fold(best);
    double sum=0, below=0;
#pragma unroll
    for (int j=0;j<4;++j) {
        sum+=e[j];
        if (size*i+64*j+lane<best.id) below+=e[j];
    }
#pragma unroll
    for (int d=32;d;d>>=1) {
        sum+=__shfl_down(sum,d,64);
        below+=__shfl_down(below,d,64);
    }
    if (!lane) tiles[i]={sum,below,best.score,offset+best.id};
}
#endif
} // namespace unit_draw
