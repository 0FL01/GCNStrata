#pragma once
// Included inside nemo, after logistic and update.
#include "seam.hpp"

__global__ void prepare_wide(float* read) {
    int i = threadIdx.x;
    if (i<3) read[i] = logistic(read[i]);
}

const float* wide_read(Layer& l, const std::string& key) {
    // Layer::get allocates a fresh writable device copy, never a shared
    // model view. Stage synchronizes initialization before any stream runs.
    const float* read = l.f32(key);
    prepare_wide<<<1,64>>>(const_cast<float*>(read));
    HIP_OK(hipGetLastError());
    return read;
}

// One CTA per token. Keep the 256-stride scalar striping: adjacent float4
// loads per lane would change both the 12-term sum and the wave reduction.
template<bool Dual>
__global__ void wide_norm(const float* __restrict__ r, const float* __restrict__ read,
                          const float* __restrict__ gain, float* __restrict__ y,
                          const float* __restrict__ sc_read, const float* __restrict__ sc_gain,
                          float* __restrict__ shortcut) {
    static_assert(width==12*256 && wide==3*width);
    r+=blockIdx.x*wide;
    y+=blockIdx.x*width;
    if constexpr (Dual) shortcut+=blockIdx.x*width;
    __shared__ float sums[4], sc_sums[4];
    int tid = threadIdx.x;
    float a[12], b[12], ss=0, sc=0;
#pragma unroll
    for (int j=0; j<12; ++j) {
        int i = j*256+tid;
        float x0=r[i], x1=r[i+width], x2=r[i+2*width];
        a[j] = read[0]*x0+read[1]*x1+read[2]*x2;
        ss += a[j]*a[j];
        if constexpr (Dual) {
            b[j] = sc_read[0]*x0+sc_read[1]*x1+sc_read[2]*x2;
            sc += b[j]*b[j];
        }
    }
    for (int d=32; d; d>>=1) {
        ss += __shfl_down(ss,d,64);
        if constexpr (Dual) sc += __shfl_down(sc,d,64);
    }
    if (!(tid%64)) {
        sums[tid/64]=ss;
        if constexpr (Dual) sc_sums[tid/64]=sc;
    }
    __syncthreads();
    float inv = rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width + 1e-5f);
    float sc_inv=0;
    if constexpr (Dual) sc_inv = rsqrtf((sc_sums[0]+sc_sums[1]+sc_sums[2]+sc_sums[3])/width + 1e-5f);
#pragma unroll
    for (int j=0; j<12; ++j) {
        int i = j*256+tid;
        y[i]=a[j]*inv*gain[i];
        if constexpr (Dual) shortcut[i]=b[j]*sc_inv*sc_gain[i];
    }
}

// Single-token decode: apply a deferred residual update (u, plus an optional
// routed expert row added exactly as add_route does), then the next wide
// norm(s), in one CTA. Same per-element operations as update + wide_norm.
// scale (Lite sub-steps) and amplitude (Lite injection, u = adapter) only occur
// on the tail with NEMO_D19_NOVA=1, where the next norm always consumes them.
struct Pending {
    const float *u=nullptr, *routed=nullptr, *write=nullptr, *retain=nullptr;
    const float *scale=nullptr, *amplitude=nullptr;
    explicit operator bool() const { return u; }
};
// Stage exit of a single row: write the updated residual straight to its edge.
void flush_edge(float* edge, const float* r, Pending& p, hipStream_t s) {
    if (!p || p.scale || p.amplitude) throw std::logic_error(seam_bad);
    auto k = p.routed ? seam::update_edge<true> : seam::update_edge<false>;
    k<<<width/256,256,0,s>>>(edge,r,p.u,p.routed,p.write,p.retain);
    p=Pending{};
}
template<bool Dual, bool Route>
__global__ void update_norm(float* __restrict__ r, const float* __restrict__ u, const float* __restrict__ routed,
                            const float* __restrict__ write, const float* __restrict__ retain,
                            const float* __restrict__ read, const float* __restrict__ gain, float* __restrict__ y,
                            const float* __restrict__ sc_read, const float* __restrict__ sc_gain,
                            float* __restrict__ shortcut) {
    __shared__ float sums[4], sc_sums[4];
    int tid = threadIdx.x;
    float a[12], b[12], ss=0, sc=0;
    float keep[3], lw[3];
#pragma unroll
    for (int k=0; k<3; ++k) { keep[k]=fmaf(logistic(-retain[k]),-0.1f,1.f); lw[k]=logistic(write[k]); }
    // Issue every load before the first store (one CTA is latency-bound).
    float lr[12][3], lu[12];
#pragma unroll
    for (int j=0; j<12; ++j) {
        int i = j*256+tid;
        lu[j] = u[i];
        if constexpr (Route) lu[j] += routed[i];
#pragma unroll
        for (int k=0; k<3; ++k) lr[j][k] = r[i+k*width];
    }
#pragma unroll
    for (int j=0; j<12; ++j) {
        int i = j*256+tid;
        float v = lu[j];
        float x0=blend_with(lr[j][0],v,keep[0],lw[0]);
        float x1=blend_with(lr[j][1],v,keep[1],lw[1]);
        float x2=blend_with(lr[j][2],v,keep[2],lw[2]);
        r[i]=x0; r[i+width]=x1; r[i+2*width]=x2;
        a[j] = read[0]*x0+read[1]*x1+read[2]*x2;
        ss += a[j]*a[j];
        if constexpr (Dual) {
            b[j] = sc_read[0]*x0+sc_read[1]*x1+sc_read[2]*x2;
            sc += b[j]*b[j];
        }
    }
    for (int d=32; d; d>>=1) {
        ss += __shfl_down(ss,d,64);
        if constexpr (Dual) sc += __shfl_down(sc,d,64);
    }
    if (!(tid%64)) {
        sums[tid/64]=ss;
        if constexpr (Dual) sc_sums[tid/64]=sc;
    }
    __syncthreads();
    float inv = rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width + 1e-5f);
    float sc_inv=0;
    if constexpr (Dual) sc_inv = rsqrtf((sc_sums[0]+sc_sums[1]+sc_sums[2]+sc_sums[3])/width + 1e-5f);
#pragma unroll
    for (int j=0; j<12; ++j) {
        int i = j*256+tid;
        y[i]=a[j]*inv*gain[i];
        if constexpr (Dual) shortcut[i]=b[j]*sc_inv*sc_gain[i];
    }
}
// Routed rows are added by update_norm or flush; the plain update reads u only.
__global__ void update_route(float* r, const float* u, const float* routed, const float* write, const float* retain) {
    int i=blockIdx.x*256+threadIdx.x;
    float v=u[i]+routed[i];
    for (int k=0; k<3; ++k) r[k*width+i]=blend(r[k*width+i],v,write[k],retain[k]);
}
void flush(float* r, Pending& p, hipStream_t s) {
    if (!p) return;
    if (p.scale || p.amplitude) throw std::logic_error(seam_bad);
    if (p.routed) update_route<<<12,256,0,s>>>(r,p.u,p.routed,p.write,p.retain);
    else update<<<dim3(12,1),256,0,s>>>(r,p.u,p.write,p.retain);
    p=Pending{};
}
// Norm the residual for the next consumer, folding any pending update.
void pending_norm(float* r, Pending& p, const float* read, const float* gain, float* y,
                  const float* sc_read, const float* sc_gain, float* shortcut, hipStream_t s,
                  hipEvent_t ready=nullptr) {
    const bool dual = sc_read;
    if (p.scale || p.amplitude) {
        // Diagnostic replay: only the replacement norm can release the fork.
        const bool replay=nova_mode()==Nova::norm;
        auto run=[&](auto edit) {
            seam::launch(edit,r,read,gain,y,sc_read,sc_gain,shortcut,s,replay ? nullptr : ready);
        };
        if (p.amplitude) run(seam::Inject{p.u,p.amplitude});
        else if (p.routed) run(seam::Scaled<true>{p.u,p.routed,p.write,p.retain,p.scale});
        else run(seam::Scaled<false>{p.u,nullptr,p.write,p.retain,p.scale});
        p=Pending{};
        if (!replay) return;
    }
    if (!p) {
        if (ready) publish_kernel(wide_norm<true>,1,256,s,ready,r,read,gain,y,sc_read,sc_gain,shortcut);
        else if (dual) wide_norm<true><<<1,256,0,s>>>(r,read,gain,y,sc_read,sc_gain,shortcut);
        else wide_norm<false><<<1,256,0,s>>>(r,read,gain,y,nullptr,nullptr,nullptr);
        return;
    }
    auto k = dual ? (p.routed ? update_norm<true,true> : update_norm<true,false>)
                  : (p.routed ? update_norm<false,true> : update_norm<false,false>);
    if (ready) publish_kernel(k,1,256,s,ready,r,p.u,p.routed,p.write,p.retain,read,gain,y,sc_read,sc_gain,shortcut);
    else k<<<1,256,0,s>>>(r,p.u,p.routed,p.write,p.retain,read,gain,y,sc_read,sc_gain,shortcut);
    p=Pending{};
}

void wide_input(const float* r, const float* read, const float* gain, float* y, hipStream_t s, int n) {
    wide_norm<false><<<n,256,0,s>>>(r,read,gain,y,nullptr,nullptr,nullptr);
}
