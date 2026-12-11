// Included after qwen4_hc_narrow.cuh inside strata::kernels.
// Explicit full40 ownership kernels only; ordinary fused_gr dispatch is unchanged.
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
namespace {
static_assert(N==2048 && HC==4 && D==8192 && LR==256);
__global__ void __launch_bounds__(THREADS) q4_hc_rank_norm_kernel(GrMulti m) {
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
            // Every rank materializes its complete R once. finish only reads it.
            *reinterpret_cast<float4*>(a.R_out + i) = r;
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
}

template<int T, int BT, int TILE>
__global__ void __launch_bounds__(BT) q4_hc_rank_down_kernel(GrMulti m, int rank) {
    static_assert(BT == 64 || BT == 128);
    static_assert(TILE % 256 == 0 && D % TILE == 0);
    constexpr int W = BT / 32, Q = TILE / 256, NTILES = D / TILE;
    extern __shared__ __align__(16) float4 tiles[];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int global_row = int(blockIdx.x) * W + warp;
    const bool inject = global_row >= 64;
    const int row = inject ? global_row - 64 : global_row;
    const bool active = global_row < 64 + HC && (!inject || m.a[0].w_inject);
    const uint16_t* matrix = inject && active ? m.a[0].w_inject : m.a[0].w_down;
    const auto* weights = reinterpret_cast<const uint4*>(matrix + size_t(active ? row : 0) * D);
    constexpr size_t buffer = size_t(T) * (TILE / 4);
    uint4 current[Q], next[Q];
    float acc[T] = {};
    if (active) {
#pragma unroll
        for (int q = 0; q < Q; ++q) current[q] = __ldg(weights + lane + 32 * q);
    }
    q4_hc_stage<T,BT,TILE>(m, 0, tiles);
    q4_hc_stage<T,BT,TILE>(m, 1, tiles + buffer);
#pragma unroll 1
    for (int h = 0; h < NTILES; ++h) {
        if (active && h + 1 < NTILES) {
#pragma unroll
            for (int q = 0; q < Q; ++q)
                next[q] = __ldg(weights + (h + 1) * (TILE / 8) + lane + 32 * q);
        }
        __syncthreads();
        const float4* tile = tiles + (h & 1) * buffer;
        if (active) {
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const int chunk = lane + 32 * q;
                const Bf16x8 w = unpack8(current[q]);
#pragma unroll
                for (int token = 0; token < T; ++token) {
                    const float4* x = tile + size_t(token) * (TILE / 4);
                    // h/q still visits lane, lane+32, lane+64, ... in order.
                    // Each term is the same eight ordered FMAs as staged down.
                    acc[token] += dot8u(w, x[chunk], x[TILE / 8 + chunk]);
                }
            }
        }
        __syncthreads();
        if (h + 2 < NTILES) q4_hc_stage<T,BT,TILE>(m, h + 2, tiles + (h & 1) * buffer);
        if (active && h + 1 < NTILES) {
#pragma unroll
            for (int q = 0; q < Q; ++q) current[q] = next[q];
        }
    }
    if (!active) return;
#pragma unroll
    for (int token = 0; token < T; ++token) {
        const float sum = warp_sum(acc[token]);
        if (lane == token) {
            if (inject) m.a[token].inject_out[row] = sum;
            else {
                const float x = sum / float(HC);
                m.a[token].lo[rank * 64 + row] = x / (1.0f + __expf(-x));
            }
        }
    }
}

// Native gr_up_multi_kernel row arithmetic with the up bank's feature mapping.
// R was materialized by begin; applying the pending write here would double it.
template<int T>
__global__ void __launch_bounds__(THREADS) q4_hc_rank_up_kernel(GrMulti m, int rank) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float g[T][HC][UPM_COLS];
    const int t=threadIdx.x, lane=t&31, warp=t>>5;
    const int local_d0=blockIdx.x*UPM_COLS, d0=rank*512+local_d0;
    for(int i=t;i<T*LR;i+=THREADS) lo[i/LR][i%LR]=m.a[i/LR].lo[i%LR];
    __syncthreads();
    for(int r=warp;r<HC*UPM_COLS;r+=WARPS) {
        const int c=r/UPM_COLS, dd=r-c*UPM_COLS, i=c*N+d0+dd;
        const int packed_row=c*512+local_d0+dd;
        const uint4* w4=reinterpret_cast<const uint4*>(m.a[0].w_up+size_t(packed_row)*LR);
        const Bf16x8 wa=unpack8(__ldg(w4+lane));
        float rv=0.0f, wn=0.0f, rsc=0.0f;
        if(lane<T) {const auto& a=m.a[lane];rv=a.R[i];wn=a.w_norm[i];rsc=a.rs[c];}
        float mine=0.0f;
#pragma unroll
        for(int k=0;k<T;++k) {
            float acc=dot8u_ptr(wa,lo[k]+lane*8);
            acc=warp_sum(acc);
            if(lane==k) mine=acc;
        }
        if(lane<T) {const float x=rv*wn*rsc;g[lane][c][dd]=x*sigmoidf_(mine);}
    }
    __syncthreads();
    for(int i=t;i<T*UPM_COLS;i+=THREADS) {
        const int k=i/UPM_COLS, col=i-k*UPM_COLS;
        float sum=0.0f;
#pragma unroll
        for(int c=0;c<HC;++c) sum+=g[k][c][col];
        m.a[k].mixed[d0+col]=sum/float(HC);
    }
}

bool q4_hc_rank_args(const FusedGrArgs* a,int T,int rank,void* stream,GrMulti& m) {
    if(!a || !stream || T<1 || T>8 || rank<0 || rank>3) return false;
    int device=-1;cudaDeviceProp prop{};
    if(cudaGetDevice(&device)!=cudaSuccess || cudaGetDeviceProperties(&prop,device)!=cudaSuccess ||
       prop.warpSize!=64 || !gfx_arch_is(prop.gcnArchName,"gfx906")) return false;
    for(int t=0;t<T;++t) {
        const auto& x=a[t];
        if(!x.R || !x.w_norm || !x.w_down || !x.w_up || !x.lo || !x.rs || !x.mixed ||
           (x.w_inject && !x.inject_out) ||
           (x.apply && (!x.bo_prev || !x.inj_prev || x.R_out!=x.R)) ||
           x.q8_down || x.q8_up || x.q8_inject || x.s_down || x.s_up || x.q8_mixed || x.q8_cnt ||
           !std::isfinite(x.eps) || x.eps<=0.0f || x.eps!=a[0].eps ||
           x.w_norm!=a[0].w_norm || x.w_down!=a[0].w_down || x.w_up!=a[0].w_up ||
           x.w_inject!=a[0].w_inject) return false;
        const uintptr_t aligned=reinterpret_cast<uintptr_t>(x.R)|reinterpret_cast<uintptr_t>(x.w_norm)|
            reinterpret_cast<uintptr_t>(x.w_down)|reinterpret_cast<uintptr_t>(x.w_up)|
            reinterpret_cast<uintptr_t>(x.w_inject)|reinterpret_cast<uintptr_t>(x.bo_prev)|
            reinterpret_cast<uintptr_t>(x.lo);
        if(aligned&15u) return false;
        m.a[t]=x;
    }
    m.T=T;return true;
}
} // namespace
#endif

bool qwen4_hc_rank_begin(const FusedGrArgs* a,int T,int rank,float* xn,void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    GrMulti m{};
    if(!xn || (reinterpret_cast<uintptr_t>(xn)&15u) || !q4_hc_rank_args(a,T,rank,stream,m)) return false;
    m.xn=xn;const auto s=static_cast<cudaStream_t>(stream);
    q4_hc_rank_norm_kernel<<<unsigned(T),THREADS,0,s>>>(m);
    constexpr int BT=64,TILE=512;
    const size_t lds=size_t(2*T*TILE)*sizeof(float);
#define Q4_HCR_BEGIN(T) case T:q4_hc_rank_down_kernel<T,BT,TILE><<<34,BT,lds,s>>>(m,rank);break
    switch(T) {Q4_HCR_BEGIN(1);Q4_HCR_BEGIN(2);Q4_HCR_BEGIN(3);Q4_HCR_BEGIN(4);
        Q4_HCR_BEGIN(5);Q4_HCR_BEGIN(6);Q4_HCR_BEGIN(7);Q4_HCR_BEGIN(8);}
#undef Q4_HCR_BEGIN
    return true;
#else
    (void)a;(void)T;(void)rank;(void)xn;(void)stream;return false;
#endif
}
bool qwen4_hc_rank_finish(const FusedGrArgs* a,int T,int rank,void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    GrMulti m{};if(!q4_hc_rank_args(a,T,rank,stream,m)) return false;
    const auto s=static_cast<cudaStream_t>(stream);
#define Q4_HCR_FINISH(T) case T:q4_hc_rank_up_kernel<T><<<32,THREADS,0,s>>>(m,rank);break
    switch(T) {Q4_HCR_FINISH(1);Q4_HCR_FINISH(2);Q4_HCR_FINISH(3);Q4_HCR_FINISH(4);
        Q4_HCR_FINISH(5);Q4_HCR_FINISH(6);Q4_HCR_FINISH(7);Q4_HCR_FINISH(8);}
#undef Q4_HCR_FINISH
    return true;
#else
    (void)a;(void)T;(void)rank;(void)stream;return false;
#endif
}
