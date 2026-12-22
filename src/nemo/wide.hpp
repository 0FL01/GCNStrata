#pragma once
// Included inside nemo, after logistic and update.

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

// Encode the 3072-float normalized activation staged in LDS once into q8i::ActQ8.
// Exact same per-32 G32 quantization as q8i::panel_rows / q8i::encode.
__device__ __forceinline__ void encode_lds_act(const float* x_lds, q8i::ActQ8* __restrict__ act, int tid) {
    static_assert(width == 3072);
    __syncthreads();
    const auto* xf = reinterpret_cast<const q8i::F*>(x_lds);
    auto* a0_u = reinterpret_cast<unsigned*>(act->a);
    auto* a1_u = reinterpret_cast<unsigned*>(act->a + 96);
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const int idx = tid + 256 * h;
        unsigned q;
        float sv;
        q8i::digits(xf[idx], q, sv);
        const int blk = idx >> 3;
        const int word = idx & 7;
        if (word < 4) a0_u[blk * 4 + word] = q;
        else a1_u[blk * 4 + (word - 4)] = q;
        if (!word) act->sc[blk] = sv;
    }
}

// One CTA per token. Keep the 256-stride scalar striping: adjacent float4
// loads per lane would change both the 12-term sum and the wave reduction.
template<bool Dual, bool Encode = false>
__global__ void wide_norm(const float* __restrict__ r, const float* __restrict__ read,
                          const float* __restrict__ gain, float* __restrict__ y,
                          const float* __restrict__ sc_read, const float* __restrict__ sc_gain,
                          float* __restrict__ shortcut, q8i::ActQ8* __restrict__ act = nullptr) {
    static_assert(width==12*256 && wide==3*width);
    r+=blockIdx.x*wide;
    y+=blockIdx.x*width;
    if constexpr (Dual) shortcut+=blockIdx.x*width;
    __shared__ float sums[4], sc_sums[4];
    alignas(16) __shared__ float x_lds[Encode ? width : 1];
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
        float out_v = a[j]*inv*gain[i];
        y[i]=out_v;
        if constexpr (Encode) x_lds[i]=out_v;
        if constexpr (Dual) shortcut[i]=b[j]*sc_inv*sc_gain[i];
    }
    if constexpr (Encode) encode_lds_act(x_lds, act, tid);
    else { (void)x_lds; (void)act; }
}

// Single-token decode: apply a deferred residual update (u, plus an optional
// routed expert row added exactly as add_route does), then the next wide
// norm(s), in one CTA. Same per-element operations as update + wide_norm.
struct Pending {
    const float *u=nullptr, *routed=nullptr, *write=nullptr, *retain=nullptr;
    explicit operator bool() const { return u; }
};
template<bool Dual, bool Route, bool Encode = false>
__global__ void update_norm(float* __restrict__ r, const float* __restrict__ u, const float* __restrict__ routed,
                            const float* __restrict__ write, const float* __restrict__ retain,
                            const float* __restrict__ read, const float* __restrict__ gain, float* __restrict__ y,
                            const float* __restrict__ sc_read, const float* __restrict__ sc_gain,
                            float* __restrict__ shortcut, q8i::ActQ8* __restrict__ act = nullptr) {
    __shared__ float sums[4], sc_sums[4];
    alignas(16) __shared__ float x_lds[Encode ? width : 1];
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
        float out_v = a[j]*inv*gain[i];
        y[i]=out_v;
        if constexpr (Encode) x_lds[i]=out_v;
        if constexpr (Dual) shortcut[i]=b[j]*sc_inv*sc_gain[i];
    }
    if constexpr (Encode) encode_lds_act(x_lds, act, tid);
    else { (void)x_lds; (void)act; }
}
// Routed rows are added by update_norm or flush; the plain update reads u only.
__global__ void update_route(float* r, const float* u, const float* routed, const float* write, const float* retain) {
    int i=blockIdx.x*256+threadIdx.x;
    float v=u[i]+routed[i];
    for (int k=0; k<3; ++k) r[k*width+i]=blend(r[k*width+i],v,write[k],retain[k]);
}
void flush(float* r, Pending& p, hipStream_t s) {
    if (!p) return;
    if (p.routed) update_route<<<12,256,0,s>>>(r,p.u,p.routed,p.write,p.retain);
    else update<<<dim3(12,1),256,0,s>>>(r,p.u,p.write,p.retain);
    p=Pending{};
}
// Norm the residual for the next consumer, folding any pending update.
void pending_norm(float* r, Pending& p, const float* read, const float* gain, float* y,
                  const float* sc_read, const float* sc_gain, float* shortcut, hipStream_t s,
                  q8i::ActQ8* act = nullptr) {
    const bool dual = sc_read;
    if (!p) {
        if (act) {
            if (dual) wide_norm<true,true><<<1,256,0,s>>>(r,read,gain,y,sc_read,sc_gain,shortcut,act);
            else wide_norm<false,true><<<1,256,0,s>>>(r,read,gain,y,nullptr,nullptr,nullptr,act);
        } else {
            if (dual) wide_norm<true,false><<<1,256,0,s>>>(r,read,gain,y,sc_read,sc_gain,shortcut,nullptr);
            else wide_norm<false,false><<<1,256,0,s>>>(r,read,gain,y,nullptr,nullptr,nullptr,nullptr);
        }
        return;
    }
    if (act) {
        auto k = dual ? (p.routed ? update_norm<true,true,true> : update_norm<true,false,true>)
                      : (p.routed ? update_norm<false,true,true> : update_norm<false,false,true>);
        k<<<1,256,0,s>>>(r,p.u,p.routed,p.write,p.retain,read,gain,y,sc_read,sc_gain,shortcut,act);
    } else {
        auto k = dual ? (p.routed ? update_norm<true,true,false> : update_norm<true,false,false>)
                      : (p.routed ? update_norm<false,true,false> : update_norm<false,false,false>);
        k<<<1,256,0,s>>>(r,p.u,p.routed,p.write,p.retain,read,gain,y,sc_read,sc_gain,shortcut,nullptr);
    }
    p=Pending{};
}

void wide_input(const float* r, const float* read, const float* gain, float* y, hipStream_t s, int n) {
    wide_norm<false><<<n,256,0,s>>>(r,read,gain,y,nullptr,nullptr,nullptr);
}
