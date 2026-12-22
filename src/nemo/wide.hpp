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
struct WideCoeff {
    float c[3];
};
struct BlendCoeff {
    float keep[3];
    float lw2[3];
};
__global__ void prepare_blend(const float* write, const float* retain, BlendCoeff* out) {
    int k = threadIdx.x;
    if (k < 3) {
        out->keep[k] = fmaf(logistic(-retain[k]), -0.1f, 1.f);
        float lw = logistic(write[k]);
        out->lw2[k] = lw + lw;
    }
}
__device__ __forceinline__ float blend_coeff(float x, float u, float keep, float lw2) {
    return fmaf(x, keep, u * lw2);
}

struct Pending {
    const float *u=nullptr, *routed=nullptr, *write=nullptr, *retain=nullptr;
    BlendCoeff blend{};
    explicit operator bool() const { return u; }
};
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
    if (p.routed) update_route<<<12,256,0,s>>>(r,p.u,p.routed,p.write,p.retain);
    else update<<<dim3(12,1),256,0,s>>>(r,p.u,p.write,p.retain);
    p=Pending{};
}
// Norm the residual for the next consumer, folding any pending update.
void pending_norm(float* r, Pending& p, const float* read, const float* gain, float* y,
                  const float* sc_read, const float* sc_gain, float* shortcut, hipStream_t s) {
    const bool dual = sc_read;
    if (!p) {
        if (dual) wide_norm<true><<<1,256,0,s>>>(r,read,gain,y,sc_read,sc_gain,shortcut);
        else wide_norm<false><<<1,256,0,s>>>(r,read,gain,y,nullptr,nullptr,nullptr);
        return;
    }
    auto k = dual ? (p.routed ? update_norm<true,true> : update_norm<true,false>)
                  : (p.routed ? update_norm<false,true> : update_norm<false,false>);
    k<<<1,256,0,s>>>(r,p.u,p.routed,p.write,p.retain,read,gain,y,sc_read,sc_gain,shortcut);
    p=Pending{};
}

void wide_input(const float* r, const float* read, const float* gain, float* y, hipStream_t s, int n) {
    wide_norm<false><<<n,256,0,s>>>(r,read,gain,y,nullptr,nullptr,nullptr);
}

namespace wide_d13 {
using Quad = float __attribute__((ext_vector_type(4)));
static_assert(width == 12 * 256 && wide == 3 * width && sizeof(Quad) == 16 && alignof(Quad) == 16);
constexpr int quads = width / 4; // 768

template<int Op>
__device__ __forceinline__ float dpp_row_move(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), Op, 15, 15, false));
}

// Exact lane-0 equivalent of 6-step __shfl_down(v, 32..1, 64).
__device__ __forceinline__ float d13_wave_sum(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 31));
    v += dpp_row_move<0x128>(v);
    v += dpp_row_move<0x104>(v);
    v += dpp_row_move<0x4e>(v);
    v += dpp_row_move<0xb1>(v);
    return v;
}

// Exact Wave-0 Quad-DPP reduction of 12 x 4 x 64 LDS buffer to inv RMS.
// Lane (16*w + r) and component c in 0..3 correspond to original thread
// (64*w + 4*r + c) summed sequentially over j = 0..11, then reduced with
// __shfl_down(32,16,8,4,2,1) per original wave w, then left-to-right w=0..3.
template<class Read>
__device__ __forceinline__ float quad_reduce_inv_from(Read&& at) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const float v0 = at(j, 0);
        const float v1 = at(j, 1);
        const float v2 = at(j, 2);
        const float v3 = at(j, 3);
        s0 += v0 * v0;
        s1 += v1 * v1;
        s2 += v2 * v2;
        s3 += v3 * v3;
    }
    s0 += dpp_row_move<0x128>(s0); s1 += dpp_row_move<0x128>(s1);
    s2 += dpp_row_move<0x128>(s2); s3 += dpp_row_move<0x128>(s3);
    s0 += dpp_row_move<0x104>(s0); s1 += dpp_row_move<0x104>(s1);
    s2 += dpp_row_move<0x104>(s2); s3 += dpp_row_move<0x104>(s3);
    s0 += dpp_row_move<0x4e>(s0);  s1 += dpp_row_move<0x4e>(s1);
    s2 += dpp_row_move<0x4e>(s2);  s3 += dpp_row_move<0x4e>(s3);
    s0 += dpp_row_move<0xb1>(s0);  s1 += dpp_row_move<0xb1>(s1);
    s2 += dpp_row_move<0xb1>(s2);  s3 += dpp_row_move<0xb1>(s3);
    const float wsum = (s0 + s2) + (s1 + s3);
    const int wb = __float_as_int(wsum);
    const float w0 = __int_as_float(__builtin_amdgcn_readlane(wb, 0));
    const float w1 = __int_as_float(__builtin_amdgcn_readlane(wb, 16));
    const float w2 = __int_as_float(__builtin_amdgcn_readlane(wb, 32));
    const float w3 = __int_as_float(__builtin_amdgcn_readlane(wb, 48));
    return rsqrtf((w0 + w1 + w2 + w3) / width + 1e-5f);
}

__device__ __forceinline__ Quad blend4(Quad x, Quad u, float keep, float lw2) {
    return Quad{
        blend_coeff(x[0], u[0], keep, lw2),
        blend_coeff(x[1], u[1], keep, lw2),
        blend_coeff(x[2], u[2], keep, lw2),
        blend_coeff(x[3], u[3], keep, lw2)
    };
}
// D12 amude ISA (c1a233f6), all six wide_norm/update_norm variants:
// the compiler contracts the first two products differently on stripes
// 4,6,8,10. Pin which product rounds first even when four lanes share a thread.
__device__ __forceinline__ float dot3(WideCoeff rd, float x0, float x1, float x2, int stripe) {
    const bool swapped = stripe >= 4 && !(stripe & 1);
    const float pair = swapped ? fmaf(rd.c[1], x1, rd.c[0]*x0) : fmaf(rd.c[0], x0, rd.c[1]*x1);
    return fmaf(rd.c[2], x2, pair);
}
__device__ __forceinline__ Quad dot3_4(WideCoeff rd, Quad x0, Quad x1, Quad x2) {
    Quad z;
#pragma unroll
    for (int c=0; c<4; ++c) z[c]=dot3(rd,x0[c],x1[c],x2[c],threadIdx.x >> 6);
    return z;
}
__device__ __forceinline__ Quad scale4(Quad a, float inv, Quad g) {
    return Quad{
        a[0] * inv * g[0],
        a[1] * inv * g[1],
        a[2] * inv * g[2],
        a[3] * inv * g[3]
    };
}

// Mode 1: Split-CTA 768T float4 Quad-DPP. Dual runs y (CTA 0) and shortcut (CTA 1)
// on separate CUs with zero cross-CTA sync; update_norm writes r_dst lanes 0..2
// on CTAs [norm_ctas .. norm_ctas+2] into a disjoint ping-pong buffer.
template<bool Dual>
__global__ void __launch_bounds__(768)
wide_norm_split768(const float* __restrict__ r, WideCoeff rd, const float* __restrict__ gain,
                   float* __restrict__ y, WideCoeff sc_rd, const float* __restrict__ sc_gain,
                   float* __restrict__ shortcut) {
    __shared__ float sa[12][4][64];
    __shared__ float shared_inv;
    const bool is_sc = Dual && (blockIdx.x == 1);
    const WideCoeff coeff = is_sc ? sc_rd : rd;
    const float* gp = is_sc ? sc_gain : gain;
    float* outp = is_sc ? shortcut : y;
    const int t = threadIdx.x, j = t >> 6, lane = t & 63;
    const auto* r4 = reinterpret_cast<const Quad*>(r);
    const Quad x0 = r4[t];
    const Quad x1 = r4[t + quads];
    const Quad x2 = r4[t + 2 * quads];
    __builtin_amdgcn_sched_barrier(0);
    const Quad g = reinterpret_cast<const Quad*>(gp)[t];
    __builtin_amdgcn_sched_barrier(0);
    const Quad a = dot3_4(coeff, x0, x1, x2);
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    __syncthreads();
    if (t < 64) {
        const float inv = quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv = inv;
    }
    __syncthreads();
    reinterpret_cast<Quad*>(outp)[t] = scale4(a, shared_inv, g);
}

template<bool Dual, bool Route>
__global__ void __launch_bounds__(768)
update_norm_split768(const float* __restrict__ r_src, float* __restrict__ r_dst,
                     const float* __restrict__ u, const float* __restrict__ routed,
                     BlendCoeff bc, WideCoeff rd, const float* __restrict__ gain, float* __restrict__ y,
                     WideCoeff sc_rd, const float* __restrict__ sc_gain, float* __restrict__ shortcut) {
    __shared__ float sa[12][4][64];
    __shared__ float shared_inv;
    constexpr int norm_ctas = Dual ? 2 : 1;
    const int b = blockIdx.x, t = threadIdx.x;
    const auto* r4 = reinterpret_cast<const Quad*>(r_src);
    Quad v = reinterpret_cast<const Quad*>(u)[t];
    [[maybe_unused]] Quad rt = {};
    if constexpr (Route) rt = reinterpret_cast<const Quad*>(routed)[t];
    else (void)routed;
    if (b >= norm_ctas) {
        const int k = b - norm_ctas; // 0, 1, 2
        const Quad rk = r4[k * quads + t];
        const float kp = k == 0 ? bc.keep[0] : (k == 1 ? bc.keep[1] : bc.keep[2]);
        const float lw = k == 0 ? bc.lw2[0]  : (k == 1 ? bc.lw2[1]  : bc.lw2[2]);
        if constexpr (Route) v = v + rt;
        reinterpret_cast<Quad*>(r_dst)[k * quads + t] = blend4(rk, v, kp, lw);
        return;
    }
    const bool is_sc = Dual && (b == 1);
    const WideCoeff coeff = is_sc ? sc_rd : rd;
    const float* gp = is_sc ? sc_gain : gain;
    float* outp = is_sc ? shortcut : y;
    const Quad r0 = r4[t];
    const Quad r1 = r4[t + quads];
    const Quad r2 = r4[t + 2 * quads];
    __builtin_amdgcn_sched_barrier(0);
    const Quad g = reinterpret_cast<const Quad*>(gp)[t];
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (Route) v = v + rt;
    const Quad x0 = blend4(r0, v, bc.keep[0], bc.lw2[0]);
    const Quad x1 = blend4(r1, v, bc.keep[1], bc.lw2[1]);
    const Quad x2 = blend4(r2, v, bc.keep[2], bc.lw2[2]);
    const Quad a = dot3_4(coeff, x0, x1, x2);
    const int j = t >> 6, lane = t & 63;
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    __syncthreads();
    if (t < 64) {
        const float inv = quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv = inv;
    }
    __syncthreads();
    reinterpret_cast<Quad*>(outp)[t] = scale4(a, shared_inv, g);
}

// Mode 2: In-place 1-CTA 768T float4 Quad-DPP (no ping-pong; Wave 0 and Wave 1
// reduce y and shortcut concurrently when Dual).
template<bool Dual>
__global__ void __launch_bounds__(768)
wide_norm_inplace768(const float* __restrict__ r, WideCoeff rd, const float* __restrict__ gain,
                     float* __restrict__ y, WideCoeff sc_rd, const float* __restrict__ sc_gain,
                     float* __restrict__ shortcut) {
    __shared__ float sa[12][4][64];
    [[maybe_unused]] __shared__ float sb[Dual ? 12 : 1][4][64];
    __shared__ float shared_inv[2];
    const int t = threadIdx.x, j = t >> 6, lane = t & 63;
    const auto* r4 = reinterpret_cast<const Quad*>(r);
    const Quad x0 = r4[t];
    const Quad x1 = r4[t + quads];
    const Quad x2 = r4[t + 2 * quads];
    __builtin_amdgcn_sched_barrier(0);
    const Quad g = reinterpret_cast<const Quad*>(gain)[t];
    [[maybe_unused]] Quad sg = {};
    if constexpr (Dual) sg = reinterpret_cast<const Quad*>(sc_gain)[t];
    else { (void)sc_rd; (void)sc_gain; (void)shortcut; }
    __builtin_amdgcn_sched_barrier(0);
    const Quad a = dot3_4(rd, x0, x1, x2);
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    [[maybe_unused]] Quad b = {};
    if constexpr (Dual) {
        b = dot3_4(sc_rd, x0, x1, x2);
        sb[j][0][lane] = b[0]; sb[j][1][lane] = b[1]; sb[j][2][lane] = b[2]; sb[j][3][lane] = b[3];
    }
    __syncthreads();
    if (t < 64) {
        const float inv = quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv[0] = inv;
    } else if constexpr (Dual) {
        if (t < 128) {
            const float inv = quad_reduce_inv_from([&](int jj, int c) { return sb[jj][c][lane]; });
            if (!lane) shared_inv[1] = inv;
        }
    }
    __syncthreads();
    reinterpret_cast<Quad*>(y)[t] = scale4(a, shared_inv[0], g);
    if constexpr (Dual) reinterpret_cast<Quad*>(shortcut)[t] = scale4(b, shared_inv[1], sg);
}

template<bool Dual, bool Route>
__global__ void __launch_bounds__(768)
update_norm_inplace768(float* __restrict__ r, const float* __restrict__ u, const float* __restrict__ routed,
                       BlendCoeff bc, WideCoeff rd, const float* __restrict__ gain, float* __restrict__ y,
                       WideCoeff sc_rd, const float* __restrict__ sc_gain, float* __restrict__ shortcut) {
    __shared__ float sa[12][4][64];
    [[maybe_unused]] __shared__ float sb[Dual ? 12 : 1][4][64];
    __shared__ float shared_inv[2];
    const int t = threadIdx.x, j = t >> 6, lane = t & 63;
    auto* r4 = reinterpret_cast<Quad*>(r);
    Quad v = reinterpret_cast<const Quad*>(u)[t];
    [[maybe_unused]] Quad rt = {};
    if constexpr (Route) rt = reinterpret_cast<const Quad*>(routed)[t];
    else (void)routed;
    const Quad r0 = r4[t];
    const Quad r1 = r4[t + quads];
    const Quad r2 = r4[t + 2 * quads];
    __builtin_amdgcn_sched_barrier(0);
    const Quad g = reinterpret_cast<const Quad*>(gain)[t];
    [[maybe_unused]] Quad sg = {};
    if constexpr (Dual) sg = reinterpret_cast<const Quad*>(sc_gain)[t];
    else { (void)sc_rd; (void)sc_gain; (void)shortcut; }
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (Route) v = v + rt;
    const Quad x0 = blend4(r0, v, bc.keep[0], bc.lw2[0]);
    const Quad x1 = blend4(r1, v, bc.keep[1], bc.lw2[1]);
    const Quad x2 = blend4(r2, v, bc.keep[2], bc.lw2[2]);
    r4[t] = x0;
    r4[t + quads] = x1;
    r4[t + 2 * quads] = x2;
    const Quad a = dot3_4(rd, x0, x1, x2);
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    [[maybe_unused]] Quad b = {};
    if constexpr (Dual) {
        b = dot3_4(sc_rd, x0, x1, x2);
        sb[j][0][lane] = b[0]; sb[j][1][lane] = b[1]; sb[j][2][lane] = b[2]; sb[j][3][lane] = b[3];
    }
    __syncthreads();
    if (t < 64) {
        const float inv = quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv[0] = inv;
    } else if constexpr (Dual) {
        if (t < 128) {
            const float inv = quad_reduce_inv_from([&](int jj, int c) { return sb[jj][c][lane]; });
            if (!lane) shared_inv[1] = inv;
        }
    }
    __syncthreads();
    reinterpret_cast<Quad*>(y)[t] = scale4(a, shared_inv[0], g);
    if constexpr (Dual) reinterpret_cast<Quad*>(shortcut)[t] = scale4(b, shared_inv[1], sg);
}

// Mode 3: Split-CTA 256T scalar DPP (1 barrier, zero array LDS, early gain preload,
// ping-pong r_src -> r_dst written by 12 parallel CTAs).
template<bool Dual>
__global__ void __launch_bounds__(256)
wide_norm_split256(const float* __restrict__ r, WideCoeff rd, const float* __restrict__ gain,
                   float* __restrict__ y, WideCoeff sc_rd, const float* __restrict__ sc_gain,
                   float* __restrict__ shortcut) {
    __shared__ float sums[4];
    const bool is_sc = Dual && (blockIdx.x == 1);
    const WideCoeff coeff = is_sc ? sc_rd : rd;
    const float* gp = is_sc ? sc_gain : gain;
    float* outp = is_sc ? shortcut : y;
    const int tid = threadIdx.x;
    float lr[12][3], lg[12], a[12];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        lr[j][0] = r[i];
        lr[j][1] = r[i + width];
        lr[j][2] = r[i + 2 * width];
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 12; ++j) lg[j] = gp[j * 256 + tid];
    __builtin_amdgcn_sched_barrier(0);
    float ss = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        a[j] = dot3(coeff, lr[j][0], lr[j][1], lr[j][2], j);
        ss += a[j] * a[j];
    }
    ss = d13_wave_sum(ss);
    if (!(tid & 63)) sums[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / width + 1e-5f);
#pragma unroll
    for (int j = 0; j < 12; ++j) outp[j * 256 + tid] = a[j] * inv * lg[j];
}

template<bool Dual, bool Route>
__global__ void __launch_bounds__(256)
update_norm_split256(const float* __restrict__ r_src, float* __restrict__ r_dst,
                     const float* __restrict__ u, const float* __restrict__ routed,
                     BlendCoeff bc, WideCoeff rd, const float* __restrict__ gain, float* __restrict__ y,
                     WideCoeff sc_rd, const float* __restrict__ sc_gain, float* __restrict__ shortcut) {
    __shared__ float sums[4];
    constexpr int norm_ctas = Dual ? 2 : 1;
    const int b = blockIdx.x, tid = threadIdx.x;
    if (b >= norm_ctas) {
        const int i = (b - norm_ctas) * 256 + tid;
        float v = u[i];
        if constexpr (Route) v += routed[i];
        else (void)routed;
        const float r0 = r_src[i];
        const float r1 = r_src[i + width];
        const float r2 = r_src[i + 2 * width];
        r_dst[i] = blend_coeff(r0, v, bc.keep[0], bc.lw2[0]);
        r_dst[i + width] = blend_coeff(r1, v, bc.keep[1], bc.lw2[1]);
        r_dst[i + 2 * width] = blend_coeff(r2, v, bc.keep[2], bc.lw2[2]);
        return;
    }
    const bool is_sc = Dual && (b == 1);
    const WideCoeff coeff = is_sc ? sc_rd : rd;
    const float* gp = is_sc ? sc_gain : gain;
    float* outp = is_sc ? shortcut : y;
    float lr[12][3], lu[12], lg[12], a[12];
    [[maybe_unused]] float lrt[Route ? 12 : 1];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        lu[j] = u[i];
        if constexpr (Route) lrt[j] = routed[i];
        lr[j][0] = r_src[i];
        lr[j][1] = r_src[i + width];
        lr[j][2] = r_src[i + 2 * width];
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 12; ++j) lg[j] = gp[j * 256 + tid];
    __builtin_amdgcn_sched_barrier(0);
    float ss = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        float v = lu[j];
        if constexpr (Route) v += lrt[j];
        const float x0 = blend_coeff(lr[j][0], v, bc.keep[0], bc.lw2[0]);
        const float x1 = blend_coeff(lr[j][1], v, bc.keep[1], bc.lw2[1]);
        const float x2 = blend_coeff(lr[j][2], v, bc.keep[2], bc.lw2[2]);
        a[j] = dot3(coeff, x0, x1, x2, j);
        ss += a[j] * a[j];
    }
    ss = d13_wave_sum(ss);
    if (!(tid & 63)) sums[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / width + 1e-5f);
#pragma unroll
    for (int j = 0; j < 12; ++j) outp[j * 256 + tid] = a[j] * inv * lg[j];
}

// Mode 4: In-place 1-CTA 256T scalar DPP (1 barrier, zero array LDS, early gain preload).
template<bool Dual>
__global__ void __launch_bounds__(256)
wide_norm_inplace256(const float* __restrict__ r, WideCoeff rd, const float* __restrict__ gain,
                     float* __restrict__ y, WideCoeff sc_rd, const float* __restrict__ sc_gain,
                     float* __restrict__ shortcut) {
    __shared__ float sums[4];
    [[maybe_unused]] __shared__ float sc_sums[4];
    const int tid = threadIdx.x;
    float lr[12][3], lg[12], a[12];
    [[maybe_unused]] float lsg[Dual ? 12 : 1], b[Dual ? 12 : 1];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        lr[j][0] = r[i];
        lr[j][1] = r[i + width];
        lr[j][2] = r[i + 2 * width];
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        lg[j] = gain[i];
        if constexpr (Dual) lsg[j] = sc_gain[i];
    }
    if constexpr (!Dual) { (void)sc_rd; (void)sc_gain; (void)shortcut; }
    __builtin_amdgcn_sched_barrier(0);
    float ss = 0;
    [[maybe_unused]] float sc = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const float x0 = lr[j][0], x1 = lr[j][1], x2 = lr[j][2];
        a[j] = dot3(rd, x0, x1, x2, j);
        ss += a[j] * a[j];
        if constexpr (Dual) {
            b[j] = dot3(sc_rd, x0, x1, x2, j);
            sc += b[j] * b[j];
        }
    }
    ss = d13_wave_sum(ss);
    if constexpr (Dual) sc = d13_wave_sum(sc);
    if (!(tid & 63)) {
        sums[tid >> 6] = ss;
        if constexpr (Dual) sc_sums[tid >> 6] = sc;
    }
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / width + 1e-5f);
    [[maybe_unused]] float sc_inv = 0;
    if constexpr (Dual) sc_inv = rsqrtf((sc_sums[0] + sc_sums[1] + sc_sums[2] + sc_sums[3]) / width + 1e-5f);
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        y[i] = a[j] * inv * lg[j];
        if constexpr (Dual) shortcut[i] = b[j] * sc_inv * lsg[j];
    }
}

template<bool Dual, bool Route>
__global__ void __launch_bounds__(256)
update_norm_inplace256(float* __restrict__ r, const float* __restrict__ u, const float* __restrict__ routed,
                       BlendCoeff bc, WideCoeff rd, const float* __restrict__ gain, float* __restrict__ y,
                       WideCoeff sc_rd, const float* __restrict__ sc_gain, float* __restrict__ shortcut) {
    __shared__ float sums[4];
    [[maybe_unused]] __shared__ float sc_sums[4];
    const int tid = threadIdx.x;
    float lr[12][3], lu[12];
    [[maybe_unused]] float lrt[Route ? 12 : 1];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        lu[j] = u[i];
        if constexpr (Route) lrt[j] = routed[i];
        lr[j][0] = r[i];
        lr[j][1] = r[i + width];
        lr[j][2] = r[i + 2 * width];
    }
    if constexpr (!Route) (void)routed;
    if constexpr (!Dual) { (void)sc_rd; (void)sc_gain; (void)shortcut; }
    __builtin_amdgcn_sched_barrier(0);
    float a[12], lg[12];
    [[maybe_unused]] float b[Dual ? 12 : 1], lsg[Dual ? 12 : 1];
    float ss = 0;
    [[maybe_unused]] float sc = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        lg[j] = gain[i];
        if constexpr (Dual) lsg[j] = sc_gain[i];
        float v = lu[j];
        if constexpr (Route) v += lrt[j];
        const float x0 = blend_coeff(lr[j][0], v, bc.keep[0], bc.lw2[0]);
        const float x1 = blend_coeff(lr[j][1], v, bc.keep[1], bc.lw2[1]);
        const float x2 = blend_coeff(lr[j][2], v, bc.keep[2], bc.lw2[2]);
        r[i] = x0; r[i + width] = x1; r[i + 2 * width] = x2;
        a[j] = dot3(rd, x0, x1, x2, j);
        ss += a[j] * a[j];
        if constexpr (Dual) {
            b[j] = dot3(sc_rd, x0, x1, x2, j);
            sc += b[j] * b[j];
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    ss = d13_wave_sum(ss);
    if constexpr (Dual) sc = d13_wave_sum(sc);
    if (!(tid & 63)) {
        sums[tid >> 6] = ss;
        if constexpr (Dual) sc_sums[tid >> 6] = sc;
    }
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / width + 1e-5f);
    [[maybe_unused]] float sc_inv = 0;
    if constexpr (Dual) sc_inv = rsqrtf((sc_sums[0] + sc_sums[1] + sc_sums[2] + sc_sums[3]) / width + 1e-5f);
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + tid;
        y[i] = a[j] * inv * lg[j];
        if constexpr (Dual) shortcut[i] = b[j] * sc_inv * lsg[j];
    }
}

// Fused Stage 0 entry: passes token_id by value (eliminating 4-byte H2D memcpy),
// writes r[0..2] on CTAs 1..3 and Block 0's normalized input y on CTA 0.
__global__ void __launch_bounds__(768)
embed_wide_norm_768(const QBlock* __restrict__ table, int token_id, float* __restrict__ r,
                    WideCoeff rd, const float* __restrict__ gain, float* __restrict__ y) {
    __shared__ float sa[12][4][64];
    __shared__ float shared_inv;
    const int b = blockIdx.x, t = threadIdx.x;
    const QBlock* row = table + size_t(token_id) * (width / 32);
    const QBlock& blk = row[t >> 3];
    const int qoff = (t & 7) << 2;
    const __half hd = blk.d;
    const signed char q0 = blk.q[qoff + 0];
    const signed char q1 = blk.q[qoff + 1];
    const signed char q2 = blk.q[qoff + 2];
    const signed char q3 = blk.q[qoff + 3];
    if (b > 0) {
        const float d = __half2float(hd);
        reinterpret_cast<Quad*>(r)[(b - 1) * quads + t] = Quad{d * q0, d * q1, d * q2, d * q3};
        return;
    }
    const Quad g = reinterpret_cast<const Quad*>(gain)[t];
    __builtin_amdgcn_sched_barrier(0);
    const float d = __half2float(hd);
    const Quad v{d * q0, d * q1, d * q2, d * q3};
    const Quad a = dot3_4(rd, v, v, v);
    const int j = t >> 6, lane = t & 63;
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    __syncthreads();
    if (t < 64) {
        const float inv = quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv = inv;
    }
    __syncthreads();
    reinterpret_cast<Quad*>(y)[t] = scale4(a, shared_inv, g);
}

// Fused Stage 1/2/3 entry: reads pinned host input ONCE over PCIe via float4,
// writes local r, and computes first block's dual wide_norm (y + shortcut).
__global__ void __launch_bounds__(768)
handoff_in_wide_norm_768(const float* __restrict__ input, float* __restrict__ r,
                         WideCoeff rd, const float* __restrict__ gain, float* __restrict__ y,
                         WideCoeff sc_rd, const float* __restrict__ sc_gain, float* __restrict__ shortcut) {
    __shared__ float sa[12][4][64], sb[12][4][64];
    __shared__ float shared_inv[2];
    const int t = threadIdx.x, j = t >> 6, lane = t & 63;
    const auto* in4 = reinterpret_cast<const Quad*>(input);
    auto* r4 = reinterpret_cast<Quad*>(r);
    const Quad x0 = in4[t];
    const Quad x1 = in4[t + quads];
    const Quad x2 = in4[t + 2 * quads];
    __builtin_amdgcn_sched_barrier(0);
    const Quad g = reinterpret_cast<const Quad*>(gain)[t];
    const Quad sg = reinterpret_cast<const Quad*>(sc_gain)[t];
    __builtin_amdgcn_sched_barrier(0);
    r4[t] = x0;
    r4[t + quads] = x1;
    r4[t + 2 * quads] = x2;
    const Quad a = dot3_4(rd, x0, x1, x2);
    const Quad b = dot3_4(sc_rd, x0, x1, x2);
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    sb[j][0][lane] = b[0]; sb[j][1][lane] = b[1]; sb[j][2][lane] = b[2]; sb[j][3][lane] = b[3];
    __syncthreads();
    if (t < 64) {
        const float inv = quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv[0] = inv;
    } else if (t < 128) {
        const float inv = quad_reduce_inv_from([&](int jj, int c) { return sb[jj][c][lane]; });
        if (!lane) shared_inv[1] = inv;
    }
    __syncthreads();
    reinterpret_cast<Quad*>(y)[t] = scale4(a, shared_inv[0], g);
    reinterpret_cast<Quad*>(shortcut)[t] = scale4(b, shared_inv[1], sg);
}

// Elementwise flush via float4 (12 CTAs x 64 threads = 768 quads).
// Safe for both dst == r_src (in-place Stage 2 split2 flush) and dst == pinned host output.
template<bool Route>
__global__ void __launch_bounds__(64)
flush_out_f4(const float* r_src, const float* __restrict__ u,
             const float* __restrict__ routed, BlendCoeff bc, float* dst) {
    const int t = blockIdx.x * 64 + threadIdx.x;
    const auto* r4 = reinterpret_cast<const Quad*>(r_src);
    Quad v = reinterpret_cast<const Quad*>(u)[t];
    if constexpr (Route) v = v + reinterpret_cast<const Quad*>(routed)[t];
    else (void)routed;
    const Quad x0 = r4[t];
    const Quad x1 = r4[t + quads];
    const Quad x2 = r4[t + 2 * quads];
    auto* d4 = reinterpret_cast<Quad*>(dst);
    d4[t] = blend4(x0, v, bc.keep[0], bc.lw2[0]);
    d4[t + quads] = blend4(x1, v, bc.keep[1], bc.lw2[1]);
    d4[t + 2 * quads] = blend4(x2, v, bc.keep[2], bc.lw2[2]);
}

__global__ void __launch_bounds__(64)
copy_wide_f4(const float* __restrict__ src, float* __restrict__ dst) {
    const int t = blockIdx.x * 64 + threadIdx.x;
    const auto* s4 = reinterpret_cast<const Quad*>(src);
    auto* d4 = reinterpret_cast<Quad*>(dst);
    d4[t] = s4[t];
    d4[t + quads] = s4[t + quads];
    d4[t + 2 * quads] = s4[t + 2 * quads];
}

// Fused Stage 3 exit: folds final pending update (without writing dead r),
// applies output wide_norm, and stores both device hidden and optional pinned host output.
template<bool Route, bool HasOut>
__global__ void __launch_bounds__(768)
finish_hidden_out_768(const float* __restrict__ r_src, const float* __restrict__ u,
                      const float* __restrict__ routed, BlendCoeff bc,
                      WideCoeff rd, const float* __restrict__ gain,
                      float* __restrict__ hidden, float* __restrict__ output) {
    __shared__ float sa[12][4][64];
    __shared__ float shared_inv;
    const int t = threadIdx.x, j = t >> 6, lane = t & 63;
    const auto* r4 = reinterpret_cast<const Quad*>(r_src);
    Quad v = reinterpret_cast<const Quad*>(u)[t];
    [[maybe_unused]] Quad rt = {};
    if constexpr (Route) rt = reinterpret_cast<const Quad*>(routed)[t];
    else (void)routed;
    const Quad r0 = r4[t];
    const Quad r1 = r4[t + quads];
    const Quad r2 = r4[t + 2 * quads];
    __builtin_amdgcn_sched_barrier(0);
    const Quad g = reinterpret_cast<const Quad*>(gain)[t];
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (Route) v = v + rt;
    const Quad x0 = blend4(r0, v, bc.keep[0], bc.lw2[0]);
    const Quad x1 = blend4(r1, v, bc.keep[1], bc.lw2[1]);
    const Quad x2 = blend4(r2, v, bc.keep[2], bc.lw2[2]);
    const Quad a = dot3_4(rd, x0, x1, x2);
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    __syncthreads();
    if (t < 64) {
        const float inv = quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv = inv;
    }
    __syncthreads();
    const Quad out = scale4(a, shared_inv, g);
    reinterpret_cast<Quad*>(hidden)[t] = out;
    if constexpr (HasOut) reinterpret_cast<Quad*>(output)[t] = out;
    else (void)output;
}

template<bool HasOut>
__global__ void __launch_bounds__(768)
wide_hidden_out_768(const float* __restrict__ r_src, WideCoeff rd, const float* __restrict__ gain,
                    float* __restrict__ hidden, float* __restrict__ output) {
    __shared__ float sa[12][4][64];
    __shared__ float shared_inv;
    const int t = threadIdx.x, j = t >> 6, lane = t & 63;
    const auto* r4 = reinterpret_cast<const Quad*>(r_src);
    const Quad x0 = r4[t];
    const Quad x1 = r4[t + quads];
    const Quad x2 = r4[t + 2 * quads];
    __builtin_amdgcn_sched_barrier(0);
    const Quad g = reinterpret_cast<const Quad*>(gain)[t];
    __builtin_amdgcn_sched_barrier(0);
    const Quad a = dot3_4(rd, x0, x1, x2);
    sa[j][0][lane] = a[0]; sa[j][1][lane] = a[1]; sa[j][2][lane] = a[2]; sa[j][3][lane] = a[3];
    __syncthreads();
    if (t < 64) {
        const float inv = quad_reduce_inv_from([&](int jj, int c) { return sa[jj][c][lane]; });
        if (!lane) shared_inv = inv;
    }
    __syncthreads();
    const Quad out = scale4(a, shared_inv, g);
    reinterpret_cast<Quad*>(hidden)[t] = out;
    if constexpr (HasOut) reinterpret_cast<Quad*>(output)[t] = out;
    else (void)output;
}
} // namespace wide_d13

inline void wide_input_d13(const float* r, WideCoeff rd, const float* gain, float* y, hipStream_t s) {
    const int mode = d13_residual();
    if (mode <= 2) {
        wide_d13::wide_norm_split768<false><<<1, 768, 0, s>>>(r, rd, gain, y, WideCoeff{}, nullptr, nullptr);
    } else {
        wide_d13::wide_norm_inplace256<false><<<1, 256, 0, s>>>(r, rd, gain, y, WideCoeff{}, nullptr, nullptr);
    }
}

inline void pending_norm_d13(float*& r, float*& alt, Pending& p,
                             WideCoeff rd, const float* gain, float* y,
                             bool dual, WideCoeff sc_rd, const float* sc_gain, float* shortcut,
                             hipStream_t s) {
    const int mode = d13_residual();
    if (!p) {
        if (mode == 1) {
            (dual ? wide_d13::wide_norm_split768<true> : wide_d13::wide_norm_split768<false>)
                <<<dual ? 2 : 1, 768, 0, s>>>(r, rd, gain, y, sc_rd, sc_gain, shortcut);
        } else if (mode == 2) {
            (dual ? wide_d13::wide_norm_inplace768<true> : wide_d13::wide_norm_inplace768<false>)
                <<<1, 768, 0, s>>>(r, rd, gain, y, sc_rd, sc_gain, shortcut);
        } else if (mode == 3) {
            (dual ? wide_d13::wide_norm_split256<true> : wide_d13::wide_norm_split256<false>)
                <<<dual ? 2 : 1, 256, 0, s>>>(r, rd, gain, y, sc_rd, sc_gain, shortcut);
        } else {
            (dual ? wide_d13::wide_norm_inplace256<true> : wide_d13::wide_norm_inplace256<false>)
                <<<1, 256, 0, s>>>(r, rd, gain, y, sc_rd, sc_gain, shortcut);
        }
        return;
    }
    if (mode == 1) {
        auto k = dual ? (p.routed ? wide_d13::update_norm_split768<true,true> : wide_d13::update_norm_split768<true,false>)
                      : (p.routed ? wide_d13::update_norm_split768<false,true> : wide_d13::update_norm_split768<false,false>);
        k<<<(dual ? 2 : 1) + 3, 768, 0, s>>>(r, alt, p.u, p.routed, p.blend, rd, gain, y, sc_rd, sc_gain, shortcut);
        std::swap(r, alt);
    } else if (mode == 2) {
        auto k = dual ? (p.routed ? wide_d13::update_norm_inplace768<true,true> : wide_d13::update_norm_inplace768<true,false>)
                      : (p.routed ? wide_d13::update_norm_inplace768<false,true> : wide_d13::update_norm_inplace768<false,false>);
        k<<<1, 768, 0, s>>>(r, p.u, p.routed, p.blend, rd, gain, y, sc_rd, sc_gain, shortcut);
    } else if (mode == 3) {
        auto k = dual ? (p.routed ? wide_d13::update_norm_split256<true,true> : wide_d13::update_norm_split256<true,false>)
                      : (p.routed ? wide_d13::update_norm_split256<false,true> : wide_d13::update_norm_split256<false,false>);
        k<<<(dual ? 2 : 1) + 12, 256, 0, s>>>(r, alt, p.u, p.routed, p.blend, rd, gain, y, sc_rd, sc_gain, shortcut);
        std::swap(r, alt);
    } else {
        auto k = dual ? (p.routed ? wide_d13::update_norm_inplace256<true,true> : wide_d13::update_norm_inplace256<true,false>)
                      : (p.routed ? wide_d13::update_norm_inplace256<false,true> : wide_d13::update_norm_inplace256<false,false>);
        k<<<1, 256, 0, s>>>(r, p.u, p.routed, p.blend, rd, gain, y, sc_rd, sc_gain, shortcut);
    }
    p = Pending{};
}

inline void flush_to_d13(const float* r_src, float* dst, Pending& p, hipStream_t s) {
    if (!p) {
        if (r_src != dst) wide_d13::copy_wide_f4<<<12, 64, 0, s>>>(r_src, dst);
        return;
    }
    if (p.routed) wide_d13::flush_out_f4<true><<<12, 64, 0, s>>>(r_src, p.u, p.routed, p.blend, dst);
    else wide_d13::flush_out_f4<false><<<12, 64, 0, s>>>(r_src, p.u, nullptr, p.blend, dst);
    p = Pending{};
}

inline void finish_hidden_d13(const float* r_src, Pending& p, WideCoeff rd, const float* gain,
                              float* hidden, float* output, hipStream_t s) {
    if (!p) {
        if (output) wide_d13::wide_hidden_out_768<true><<<1, 768, 0, s>>>(r_src, rd, gain, hidden, output);
        else wide_d13::wide_hidden_out_768<false><<<1, 768, 0, s>>>(r_src, rd, gain, hidden, nullptr);
        return;
    }
    if (output) {
        if (p.routed) wide_d13::finish_hidden_out_768<true,true><<<1, 768, 0, s>>>(r_src, p.u, p.routed, p.blend, rd, gain, hidden, output);
        else wide_d13::finish_hidden_out_768<false,true><<<1, 768, 0, s>>>(r_src, p.u, nullptr, p.blend, rd, gain, hidden, output);
    } else {
        if (p.routed) wide_d13::finish_hidden_out_768<true,false><<<1, 768, 0, s>>>(r_src, p.u, p.routed, p.blend, rd, gain, hidden, nullptr);
        else wide_d13::finish_hidden_out_768<false,false><<<1, 768, 0, s>>>(r_src, p.u, nullptr, p.blend, rd, gain, hidden, nullptr);
    }
    p = Pending{};
}
