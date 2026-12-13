// Untimed staged oracle. No counters, signed planes or DOT intrinsics. Retain
// the existing FLOW3 normalization and native image contract; independently
// quantize XN / hidden and evaluate each product as signed int8 x int32.
namespace strata::kernels {
namespace {
__global__ void oracle_norm(GrMulti m) {
    norm_split_fast_body<true>(m, blockIdx.x / HC, blockIdx.x % HC);
}
template<int Width>
__global__ void oracle_quant(const float* x, int* q, float* scale) {
    __shared__ float peak[256];
    const int base = Width * blockIdx.x, i = threadIdx.x;
    float p = 0;
    for (int j = i; j < Width; j += 256) p = fmaxf(p, fabsf(x[base + j]));
    peak[i] = p;
    for (int k = 128; k; k >>= 1) {
        __syncthreads();
        if (i < k) peak[i] = fmaxf(peak[i], peak[i+k]);
    }
    __syncthreads();
    const float d = peak[0] / 32639.f;
    if (!i) scale[blockIdx.x] = d;
    for (int j = i; j < Width; j += 256) {
        int v = d == 0 ? 0 : int(rintf(x[base + j] / d));
        q[base + j] = max(-32639, min(32639, v));
    }
}
__device__ int oracle_dot(PairBank w, int g, const int* q) {
    const auto* codes = reinterpret_cast<const int8_t*>(w.codes) + g * 32;
    int v = 0;
#pragma unroll 1
    for (int i = 0; i < 32; ++i) v += int(codes[i]) * q[i];
    return v;
}
__device__ float oracle_block(PairBank w, int g, const int* q) {
    float base = __fmul_rn(float(oracle_dot(w, g, q)), float(w.scales[g]));
    if (!w.residual) return base;
    const auto* bytes = reinterpret_cast<const unsigned char*>(w.residual) + g * 16;
    int corr = 0;
#pragma unroll 1
    for (int i = 0; i < 32; ++i) {
        int nib = (bytes[i % 16] >> (i >= 16 ? 4 : 0)) & 15;
        int hi = (q[i] + 128) >> 8;
        corr += (nib >= 8 ? nib - 16 : nib) * hi;
    }
    return fmaf(float(corr), float(w.correction[g]) / 16.f, base);
}
__global__ void oracle_down(GrMulti m, PairBank w, const int* q, const float* scale) {
    int t = blockIdx.y, row = blockIdx.x, lane = threadIdx.x;
    __shared__ float acc[64];
    float v = 0;
    for (int c = 0; c < HC; ++c) {
        int g = row * 256 + c * 64 + lane;
        float dot = oracle_block(w, g, q + t * D + c * N + lane * 32);
        v = fmaf(dot, scale[t * HC + c], v);
    }
    acc[lane] = v;
    for (int d = 32; d; d >>= 1) {
        __syncthreads();
        if (lane < d) acc[lane] += acc[lane + d];
    }
    if (!lane) {
        if (row >= LR) m.a[t].inject_out[row - LR] = acc[0];
        else {
            float z = acc[0] / 4.f;
            m.a[t].lo[row] = z / (1.f + __expf(-z));
        }
    }
}
template<bool Comp>
__global__ void oracle_mix(GrMulti m, PairBank w, const int* q, const float* scale) {
    int t = blockIdx.y, col = blockIdx.x * 64 + threadIdx.x;
    float y = 0;
    for (int c = 0; c < HC; ++c) {
        int row = c * N + col;
        // Only lanes 0..3 contribute after the first XOR4. In the native
        // control the local multiply is fused; W4 already closed each dot
        // with its correction FMA, so both sides are rounded before add.
        float pair[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int g = row * 8 + j;
            const int* a = q + t * LR + 32 * j;
            if constexpr (Comp) {
                pair[j] = __fadd_rn(oracle_block(w, g, a), oracle_block(w, g+4, a+128));
            } else {
                float remote = __fmul_rn(float(oracle_dot(w, g+4, a+128)), float(w.scales[g+4]));
                pair[j] = fmaf(float(oracle_dot(w, g, a)), float(w.scales[g]), remote);
            }
        }
        float e = pair[0] + pair[2];
        float o = pair[1] + pair[3];
        float gate = sigmoidf_((e + o) * scale[t]);
        y = __fadd_rn(y, __fmul_rn(m.xn[t * D + row], gate));
    }
    m.a[t].mixed[col] = y / 4.f;
}
void staged_pair(GrMulti m, PairData p, bool native, int* q, float* d, hipStream_t stream) {
    for (int t = 0; t < 2; ++t) m.a[t].q8_mixed = nullptr;
    oracle_norm<<<8,256,0,stream>>>(m);
    oracle_quant<N><<<8,256,0,stream>>>(m.xn, q, d);
    oracle_down<<<dim3(260,2),64,0,stream>>>(m,p.down,q,d);
    if (native) {
        oracle_quant<LR><<<2,256,0,stream>>>(m.a[0].lo, q, d);
        if (p.up.residual) oracle_mix<true><<<dim3(32,2),64,0,stream>>>(m,p.up,q,d);
        else oracle_mix<false><<<dim3(32,2),64,0,stream>>>(m,p.up,q,d);
    } else {
        gr_up_fast_kernel<<<UPM_BLOCKS,THREADS,0,stream>>>(m);
    }
}
} // namespace
} // namespace strata::kernels
