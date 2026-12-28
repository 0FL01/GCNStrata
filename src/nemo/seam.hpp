#pragma once
inline constexpr char nova_key[]="NEMO_D19_NOVA", nova_on[]="1";
inline constexpr char nova_bad[]="NEMO_D19_NOVA requires 1, serial, norm or lower on the mi50 plan";
inline constexpr char nova_label[]="d19 nova tail/last/engram/edge=", nova_sep[]="/";
inline constexpr char seam_bad[]="unexpected deferred residual update";
// Included inside namespace nemo at the top of wide.hpp, after blend and
// publish_kernel.
//
// NEMO_D19_NOVA=1. One verified row is a serial chain of small launches. Arc2
// folds each residual update into the next norm, but still materializes the
// residual, one launch at a time, in four places:
//   Lite tail     every scaled update, routed add and injection of B38..B43
//   final norm    the last update before the head input
//   Engram        in front of a lookup that a masked token does not have
//   stage exit    on the GPU, only for relay() to copy it to the host
// These are the same scalar operations in the same order, on a register
// instead of a stored and reloaded float. Nothing is predicted or skipped.
// Cumulative lab controls: serial restores stock B38 DSA dispatch; norm
// additionally rereads each edited residual with stock wide_norm; lower
// removes the Lite changes altogether, retaining only S0..2 seams.
enum class Nova { off, full, serial, norm, lower };
inline Nova nova_mode() {
    static const Nova mode=[] {
        const char* p=std::getenv(nova_key);
        if (!p) return Nova::off;
        if (mi50_plan()) {
            if (!std::strcmp(p,nova_on)) return Nova::full;
            if (!std::strcmp(p,"serial")) return Nova::serial;
            if (!std::strcmp(p,"norm")) return Nova::norm;
            if (!std::strcmp(p,"lower")) return Nova::lower;
        }
        throw std::runtime_error(nova_bad);
    }();
    return mode;
}
inline bool nova() { return nova_mode()!=Nova::off; }

namespace seam {
// An edit is what stock would have stored to the residual before this norm.
// fixed: per-launch scalars; load: all global reads of element i of a lane;
// apply: the new value of lane k.
//
// add_route, then scaled_update.
template<bool Route> struct Scaled {
    const float *u, *routed, *write, *retain, *scale;
    struct Fixed { float keep[3], lw[3], scale[3]; };
    struct Item { float v; };
    __device__ __forceinline__ Fixed fixed() const {
        Fixed f;
#pragma unroll
        for (int k=0; k<3; ++k) {
            f.keep[k]=fmaf(logistic(-retain[k]),-0.1f,1.f);
            f.lw[k]=logistic(write[k]);
            f.scale[k]=scale[k];
        }
        return f;
    }
    __device__ __forceinline__ Item load(int i) const {
        Item item;
        item.v=u[i];
        if constexpr (Route) item.v+=routed[i];
        return item;
    }
    __device__ __forceinline__ float apply(const Fixed& f, const Item& item, int k, float x) const {
        const float y=blend_with(x,item.v,f.keep[k],f.lw[k]);
        return f.scale[k]==1.f ? y : fmaf(f.scale[k],y-x,x);
    }
};
// hyperloop::inject. adapter = [projection | direction | bias].
struct Inject {
    const float *adapter, *amplitude;
    struct Fixed { float score; };
    struct Item { float d[3]; };
    __device__ __forceinline__ Fixed fixed() const {
        Fixed f;
        f.score=adapter[2*wide]+amplitude[0]+amplitude[1]+amplitude[2];
        return f;
    }
    __device__ __forceinline__ Item load(int i) const {
        Item item;
#pragma unroll
        for (int k=0; k<3; ++k) item.d[k]=adapter[wide+k*width+i];
        return item;
    }
    __device__ __forceinline__ float apply(const Fixed& f, const Item& item, int k, float x) const {
        return fmaf(f.score,item.d[k],x);
    }
};

// gfx906 wide_norm ISA (5537fc2f): which of the first two products
// rounds before the FMA depends on the unrolled stripe. Don't let the
// surrounding edit choose a different contraction for either readout.
__device__ __forceinline__ float dot3(const float* w, float x0, float x1, float x2, int j) {
    const float pair=j>=4 && !(j&1) ? fmaf(w[1],x1,w[0]*x0) : fmaf(w[0],x0,w[1]*x1);
    return fmaf(w[2],x2,pair);
}

// update_norm for any edit: one CTA, 256-stride striping, every load issued
// before the first store, wave trees and four partials as in wide_norm.
template<bool Dual, class Edit>
__global__ void edit_norm(Edit edit, float* __restrict__ r, const float* __restrict__ read,
                          const float* __restrict__ gain, float* __restrict__ y,
                          const float* __restrict__ sc_read, const float* __restrict__ sc_gain,
                          float* __restrict__ shortcut) {
    __shared__ float sums[4], sc_sums[4];
    const int tid=threadIdx.x;
    const auto fixed=edit.fixed();
    float a[12], b[12], ss=0, sc=0, lr[12][3];
    typename Edit::Item items[12];
#pragma unroll
    for (int j=0; j<12; ++j) {
        const int i=j*256+tid;
        items[j]=edit.load(i);
#pragma unroll
        for (int k=0; k<3; ++k) lr[j][k]=r[i+k*width];
    }
#pragma unroll
    for (int j=0; j<12; ++j) {
        const int i=j*256+tid;
        const float x0=edit.apply(fixed,items[j],0,lr[j][0]);
        const float x1=edit.apply(fixed,items[j],1,lr[j][1]);
        const float x2=edit.apply(fixed,items[j],2,lr[j][2]);
        r[i]=x0; r[i+width]=x1; r[i+2*width]=x2;
        a[j]=dot3(read,x0,x1,x2,j);
        ss+=a[j]*a[j];
        if constexpr (Dual) {
            b[j]=dot3(sc_read,x0,x1,x2,j);
            sc+=b[j]*b[j];
        }
    }
    for (int d=32; d; d>>=1) {
        ss+=__shfl_down(ss,d,64);
        if constexpr (Dual) sc+=__shfl_down(sc,d,64);
    }
    if (!(tid%64)) {
        sums[tid/64]=ss;
        if constexpr (Dual) sc_sums[tid/64]=sc;
    }
    __syncthreads();
    const float inv=rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width+1e-5f);
    float sc_inv=0;
    if constexpr (Dual) sc_inv=rsqrtf((sc_sums[0]+sc_sums[1]+sc_sums[2]+sc_sums[3])/width+1e-5f);
#pragma unroll
    for (int j=0; j<12; ++j) {
        const int i=j*256+tid;
        y[i]=a[j]*inv*gain[i];
        if constexpr (Dual) shortcut[i]=b[j]*sc_inv*sc_gain[i];
    }
}
template<class Edit>
void launch(Edit edit, float* r, const float* read, const float* gain, float* y,
            const float* sc_read, const float* sc_gain, float* shortcut, hipStream_t s, hipEvent_t ready) {
    auto k=sc_read ? edit_norm<true,Edit> : edit_norm<false,Edit>;
    if (ready) publish_kernel(k,1,256,s,ready,edit,r,read,gain,y,sc_read,sc_gain,shortcut);
    else k<<<1,256,0,s>>>(edit,r,read,gain,y,sc_read,sc_gain,shortcut);
}

// flush + hyperloop::amplitude, one residual lane per CTA. w = adapter.
template<bool Route>
__global__ void update_amplitude(float* __restrict__ x, const float* __restrict__ u, const float* __restrict__ routed,
                                 const float* __restrict__ write, const float* __restrict__ retain,
                                 const float* __restrict__ w, float* __restrict__ out) {
    __shared__ float a[4], b[4];
    const int t=threadIdx.x, k=blockIdx.x;
    x+=k*width;
    w+=k*width;
    const float keep=fmaf(logistic(-retain[k]),-0.1f,1.f), lw=logistic(write[k]);
    float ss=0, dot=0;
#pragma unroll
    for (int i=t; i<width; i+=256) {
        float v=u[i];
        if constexpr (Route) v+=routed[i];
        const float z=blend_with(x[i],v,keep,lw);
        x[i]=z;
        ss=fmaf(z,z,ss);
        dot=fmaf(z,w[i],dot);
    }
    ss=plane_detail::reduce_first(ss);
    dot=plane_detail::reduce_first(dot);
    if (!(t&63)) { a[t>>6]=ss; b[t>>6]=dot; }
    __syncthreads();
    if (!t) out[k]=(b[0]+b[1]+b[2]+b[3])*rsqrtf((a[0]+a[1]+a[2]+a[3])/width+1e-5f);
}

// flush + relay. The device copy of the residual is dead after a stage exit:
// the next pass over this slot starts from its own input edge.
template<bool Route>
__global__ void update_edge(float* __restrict__ edge, const float* __restrict__ r, const float* __restrict__ u,
                            const float* __restrict__ routed, const float* __restrict__ write,
                            const float* __restrict__ retain) {
    const int i=blockIdx.x*256+threadIdx.x;
    float v=u[i];
    if constexpr (Route) v+=routed[i];
#pragma unroll
    for (int k=0; k<3; ++k) edge[k*width+i]=blend(r[k*width+i],v,write[k],retain[k]);
}
} // namespace seam
