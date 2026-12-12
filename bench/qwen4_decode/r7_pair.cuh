// Included in fused_gr.cu's private namespace by the standalone probe only.
static_assert(N == 2048 && D == 8192 && LR == 256 && HC == 4 && THREADS == 256);

// Two virtual 128-thread passes preserve the original eight warp partials.
__device__ __forceinline__ void norm128(const FusedGrArgs &a, int c, float *xn) {
    __shared__ float part[8], rs;
    int t = threadIdx.x;
    float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / float(HC)) : 0.0f;
    float4 r[2][2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        float ss = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int d = (t + p * 128 + j * 256) * 4, i = c * N + d;
            float4 v = *reinterpret_cast<const float4 *>(a.R + i);
            float4 g = *reinterpret_cast<const float4 *>(a.w_norm + i);
            if (a.apply) {
                float4 b = *reinterpret_cast<const float4 *>(a.bo_prev + d);
                v = make_float4(fmaf(b.x, gw, v.x), fmaf(b.y, gw, v.y), fmaf(b.z, gw, v.z), fmaf(b.w, gw, v.w));
            }
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            r[p][j] = make_float4(v.x*g.x, v.y*g.y, v.z*g.z, v.w*g.w);
        }
        float s = warp_sum(ss);
        if (!(t & 31)) part[p * 4 + t / 32] = s;
    }
    __syncthreads();
    if (!t) {
        float s = 0;
        for (int w = 0; w < 8; ++w) s += part[w];
        rs = rsqrtf(s / float(N) + a.eps);
        a.rs[c] = rs;
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 v = r[p][j];
            reinterpret_cast<float4 *>(xn + c*N)[t + p*128 + j*256] = make_float4(v.x*rs,v.y*rs,v.z*rs,v.w*rs);
        }
}

// Four independent rows, both tokens per lane. Each wave64 contains two
// original XOR32 trees; there is no cross-half arithmetic. Stage two rounds
// of each XN at once, ping-pong so one barrier per tile suffices.
__device__ __forceinline__ void down_pair(const GrMulti &m, int b, float4 *sm) {
    int t = threadIdx.x, lane = t & 31;
    bool inj = b == 64;
    int row = (inj ? 0 : b * 4) + t / 32;
    auto w = reinterpret_cast<const uint4 *>(inj ? m.a[0].w_inject : m.a[0].w_down) + row * (D/8) + lane;
    float a = 0, z = 0;
    uint4 w0 = __ldg(w), w1 = __ldg(w + 32);
    one_wait(m.sync, 8);
#pragma unroll 1
    for (int h = 0; h < 16; ++h) {
        float4 *tile = sm + (h & 1) * 256;
        int dst = (t & 1) * 64 + (t >> 1);
        auto x = reinterpret_cast<const float4 *>(m.xn) + h * 128 + t;
        tile[dst] = x[0];
        tile[128 + dst] = x[D/4];
        uint4 u = w0, v = w1;
        if (h < 15) {
            w0 = __ldg(w + (h+1)*64);
            w1 = __ldg(w + (h+1)*64 + 32);
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            int j = lane + 32*q;
            Bf16x8 wt = unpack8(q ? v : u);
            a += dot8u(wt, tile[j], tile[64+j]);
            z += dot8u(wt, tile[128+j], tile[192+j]);
        }
    }
    float s[2] = {warp_sum(a), warp_sum(z)};
#pragma unroll
    for (int k = 0; k < 2; ++k) if (lane == k) {
        if (inj) m.a[k].inject_out[row] = s[k];
        else {
            float x = s[k] / float(HC);
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

// One pass instead of selected's two. Reuse four packed chunks across
// tokens; j=0,1 own their epilogues. Keep residual arithmetic, not XN reuse.
template<int NT> __device__ __forceinline__ void up_pair(const GrMulti &m, int bx, float *sm) {
    constexpr int C = NT / 32;
    int t = threadIdx.x, j = t & 7, r = t >> 3, c = r / C, d = bx*C + r%C, i = c*N + d;
    auto w = reinterpret_cast<const uint4 *>(m.a[0].w_up) + i*32 + j;
    uint4 wt[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) wt[q] = __ldg(w + q*8);
    const auto &a = m.a[j & 1];
    float rv = 0, wn = 0, bo = 0, ip = 0;
    if (j < 2) {
        rv = a.R[i]; wn = a.w_norm[i];
        if (a.apply) { bo = a.bo_prev[d]; ip = a.inj_prev[c]; }
    }
    one_wait(m.sync + 16, NT == 128 ? 65 : 66);
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int l = 0; l < LR; l += NT) sm[k*LR+l+t] = m.a[k].lo[l+t];
    __syncthreads();
    float mine = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        float p[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) p[q] = dot8(wt[q], sm + k*LR + (j+8*q)*8);
        float v = xor8((p[0]+p[2])+(p[1]+p[3]));
        if (j == k) mine = v;
    }
    float *g = sm + 2*LR;
    if (j < 2) {
        if (a.apply) {
            rv = fmaf(bo, 2.0f * sigmoidf_(ip / float(HC)), rv);
            a.R_out[i] = rv;
        }
        g[j*HC*C+r] = rv * wn * a.rs[c] * sigmoidf_(mine);
    }
    __syncthreads();
    if (t < 2*C) {
        float s = 0;
#pragma unroll
        for (int h = 0; h < HC; ++h) s += g[(t/C*HC+h)*C+t%C];
        m.a[t/C].mixed[bx*C+t%C] = s / float(HC);
    }
}

template<int NT> __global__ void __launch_bounds__(NT, 3) gr_exact7(GrMulti m) {
    extern __shared__ __align__(16) float4 hbuf[];
    constexpr int ND = NT == 128 ? 65 : 66, NU = N / (NT/32);
    int b = blockIdx.x;
    if (b < ND) {
        if (b < 8) {
            if constexpr (NT == 128) norm128(m.a[b/HC], b%HC, m.xn + (b/HC)*D);
            else norm_split_fast_body(m, b/HC, b%HC);
            one_signal(m.sync);
        }
        if constexpr (NT == 128) down_pair(m, b, hbuf);
        else {
            one_wait(m.sync, 8);
            down_staged_body<1,true>(m, hbuf, b%ONE_ND, b/ONE_ND);
        }
        one_signal(m.sync + 16);
        return;
    }
    up_pair<NT>(m, b-ND, reinterpret_cast<float *>(hbuf));
    if (!threadIdx.x && __hip_atomic_fetch_add(m.sync+32, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == NU-1)
        one_reset(m.sync);
}
