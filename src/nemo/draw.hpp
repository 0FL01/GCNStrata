#pragma once
// Included inside nemo. Unrestricted draw without extra device round trips.
//
// The target projection also returns, per contiguous 256-ID tile, its winner
// and the softmax mass below and above that winner at K inverse temperatures.
// Every partial sum of exp(beta*x) is log-convex in beta, so chords bound it
// from above and extended neighbour chords from below at any beta between the
// nodes. The host accepts an ID only when the draw clears those bounds AND the
// same rounding guard as cdf.hpp. Otherwise the unchanged two-pass CDF decides,
// hence the ID always equals sampling_detail::sample_full.
namespace draw_detail {
constexpr int tile=256, nodes=3, tiles=vocab/tile;
constexpr double span=.5;                       // beta in [1,1.5]/T covers Y.5
constexpr double node(int k) { return 1+span*k/(nodes-1); }
struct Tile {
    double below[nodes], above[nodes];          // relative to this tile's winner
    float score; int id;                        // id<0: nonfinite, use the old path
};
static_assert(sizeof(Tile)==(2*nodes+1)*sizeof(double));

// Positive sums of up to 2^18 terms, exp and division: same envelope as cdf.hpp.
constexpr double guard=0x1p-32;
struct Bound { double lo, hi; };

// v[k] = sum at node k, r = beta relative to the base temperature.
inline Bound between(const double* v, double r) {
    for (int k=0;k<nodes;++k) if (r==node(k)) return {v[k],v[k]};
    if (!(v[nodes-1]>0)) return {0,v[0]};       // empty or fully underflowed
    double f[nodes];
    for (int k=0;k<nodes;++k) f[k]=std::log(v[k]);
    int i=0;
    while (i+2<nodes && r>node(i+1)) ++i;
    auto line=[&](int a,int b) { return f[a]+(f[b]-f[a])*(r-node(a))/(node(b)-node(a)); };
    double lo=f[i+1];                           // decreasing in beta
    if (i) lo=std::max(lo,line(i-1,i));
    if (i+2<nodes) lo=std::max(lo,line(i+1,i+2));
    return {std::exp(lo),std::exp(line(i,i+1))};
}

// exp for -700<x<=0, relative error below 1e-15. The shifted-constant rounding
// keeps the loop vectorizable on baseline x86-64 (no libm, no SSE4 rounding).
inline void exp_all(const double* x, double* y, int n) {
    constexpr double shift=0x1.8p52;
    for (int i=0;i<n;++i) {
        const double t=x[i]*1.4426950408889634+shift, k=t-shift;
        const double r=(x[i]-k*0.693145751953125)-k*1.4286068203094172e-06;
        double p=1./6227020800.;
        p=p*r+1./479001600.; p=p*r+1./39916800.; p=p*r+1./3628800.; p=p*r+1./362880.;
        p=p*r+1./40320.; p=p*r+1./5040.; p=p*r+1./720.; p=p*r+1./120.; p=p*r+1./24.;
        p=p*r+1./6.; p=p*r+.5; p=p*r+1.; p=p*r+1.;
        uint64_t bits; std::memcpy(&bits,&t,8);
        bits=(bits+1023)<<52;                   // low mantissa bits of t hold k
        double e; std::memcpy(&e,&bits,8);
        y[i]=p*e;
    }
}

struct Draw {
    double base=0;                              // temperature the device used, 0 = no summary
    std::vector<double> prefix=std::vector<double>(size_t(tiles+1)*nodes), quarter=std::vector<double>(2*tiles);
    long direct=0, tile_direct=0, one_pass=0, full=0;
    int block=-1; double target=0, slack=0;     // for the one-pass fallback

    // ID, or -1 with block>=0 (one certified tile, exact ID unknown), or -1.
    int pick(const Tile* t, double temp, double u) {
        block=-1;
        const double r=base/temp;
        if (!(base>0 && temp>0 && r>=1 && r<=1+span && std::isfinite(1/temp))) return -1;
        float peak=-__builtin_inff(); int w=0;
        for (int b=0;b<tiles;++b) {
            if (t[b].id<0 || !std::isfinite(t[b].score)) return -1;
            if (t[b].score>peak) peak=t[b].score,w=b;
        }
        // Nodes are 4/4, 5/4 and 6/4 of 1/T: one exponential per tile.
        static_assert(nodes==3 && node(1)==1.25 && node(2)==1.5);
        double *arg=quarter.data(), *q=arg+tiles;
        const double scale=.25/base;
        for (int b=0;b<tiles;++b) arg[b]=std::max((double(t[b].score)-peak)*scale,-115.); // floor^6 stays normal, far below guard
        exp_all(arg,q,tiles);
        auto weight=[&](int b,int k) { const double x=q[b]*q[b], y=x*x; return k==0 ? y : k==1 ? y*q[b] : y*x; };
        double* c=prefix.data(); double s0=0,s1=0,s2=0;
        c[0]=c[1]=c[2]=0;
        for (int b=0;b<tiles;++b) {
            c[b*3+3]=s0+=weight(b,0)*(t[b].below[0]+1+t[b].above[0]);
            c[b*3+4]=s1+=weight(b,1)*(t[b].below[1]+1+t[b].above[1]);
            c[b*3+5]=s2+=weight(b,2)*(t[b].below[2]+1+t[b].above[2]);
        }
        const Bound mass=between(c+tiles*nodes,r);
        if (!(mass.lo>=1-1e-12 && mass.hi<=vocab*(1+1e-12))) return -1;
        const double eps=guard*mass.hi, lo=u*mass.lo-eps, hi=u*mass.hi+eps;
        // Is the draw certainly inside the winner of tile b?
        auto winner=[&](int b) {
            double at[nodes], end[nodes];
            for (int k=0;k<nodes;++k) {
                const double e=weight(b,k);
                at[k]=c[b*nodes+k]+e*t[b].below[k]; end[k]=at[k]+e;
            }
            return lo>between(at,r).hi && hi<between(end,r).lo;
        };
        if (winner(w)) { ++direct; return t[w].id; }
        // Nodes order the prefixes identically at every beta: bisect on the bounds.
        int a=0,z=tiles;
        while (z-a>1) {
            const int m=(a+z)/2;
            const Bound p=between(c+m*nodes,r);
            if (lo>p.hi) a=m; else if (hi<p.lo) z=m; else return -1;
        }
        if (a!=w && winner(a)) { ++tile_direct; return t[a].id; }
        const Bound p=between(c+a*nodes,r);
        block=a; target=.5*((lo-p.hi)+(hi-p.lo)); slack=.5*((hi-p.lo)-(lo-p.hi));
        return -1;
    }
};

#ifdef __HIP__
// One wave per tile, four consecutive IDs per lane, as cdf_detail::masses.
__global__ void summarize(const float* scores, Tile* out, int base, double temp) {
    const int lane=threadIdx.x%64, b=blockIdx.x*4+threadIdx.x/64;
    float x[4]; bool special=false;
    top_detail::Best best{-__builtin_inff(),vocab};
#pragma unroll
    for (int j=0;j<4;++j) {
        x[j]=scores[b*tile+lane*4+j];
        special|=!isfinite(x[j]);
        best=top_detail::better(best,{x[j],lane*4+j});
    }
    if (__any(special)) { if (!lane) out[b].id=-1; return; }
    best=top_detail::fold(best);
#pragma unroll
    for (int k=0;k<nodes;++k) {
        double lo=0, hi=0; const double beta=node(k)/temp;
#pragma unroll
        for (int j=0;j<4;++j) {
            const int i=lane*4+j;
            if (i==best.id) continue;
            const double e=exp((double(x[j])-best.score)*beta);
            if (i<best.id) lo+=e; else hi+=e;
        }
#pragma unroll
        for (int d=32;d;d>>=1) { lo+=__shfl_down(lo,d,64); hi+=__shfl_down(hi,d,64); }
        if (!lane) { out[b].below[k]=lo; out[b].above[k]=hi; }
    }
    if (!lane) { out[b].score=best.score; out[b].id=base+b*tile+best.id; }
}
#endif
} // namespace draw_detail
