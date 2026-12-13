// Included inside strata::kernels on gfx906 Q4 Lite only.
namespace {
// R20 policy: GU R1+LDS and Down R2 both assign four lanes per K block
// and reduce XOR32 first. Only lane zero observes the DPP suffix.
__device__ __forceinline__ float share_writer(float v) {
    return expert_writer_sum<true, 32>(v + __shfl_xor(v, 32, 64));
}

// Four independent row pairs per CTA. Load each projection fragment once
// for both columns and each activation fragment once for both projections.
__global__ void __launch_bounds__(256) share_gu2(const block_q8_0* gate, const block_q8_0* up,
                                                const block_q8_1* x, float* sg, float* su) {
    const int lane = threadIdx.x & 63, row = blockIdx.x * 4 + threadIdx.x / 64;
    const int q = 2 * (lane & 3);
    float g[2]{}, u[2]{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int b = lane / 4 + 16 * i;
        const auto& gw = gate[row * 64 + b];
        const auto& uw = up[row * 64 + b];
        const int g0 = get_int_b2(gw.qs, q), g1 = get_int_b2(gw.qs, q + 1);
        const int u0 = get_int_b2(uw.qs, q), u1 = get_int_b2(uw.qs, q + 1);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const auto& a = x[64 * t + b];
            const int a0 = get_int_b4(a.qs, q), a1 = get_int_b4(a.qs, q + 1);
            const float d = __low2float(a.ds);
            g[t] += __half2float(gw.d) * d * float(STRATA_DP4A(g1, a1, STRATA_DP4A(g0, a0, 0)));
            u[t] += __half2float(uw.d) * d * float(STRATA_DP4A(u1, a1, STRATA_DP4A(u0, a0, 0)));
        }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const float gv = share_writer(g[t]), uv = share_writer(u[t]);
        if (!lane) {
            sg[t * 512 + row] = gv;
            su[t * 512 + row] = uv;
        }
    }
}

// One wave per output, one contribution per lane. Reuse its weight
// fragment across all active columns without a separate scaling pass.
__global__ void share_down(const block_q8_0* w, const block_q8_1* h, const float* scalar, float* out) {
    const int lane = threadIdx.x & 63, row = blockIdx.x * 4 + threadIdx.x / 64;
    const int b = lane / 4, q = 2 * (lane & 3);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        float v = 0.f;
        v += vec_dot_q8_0_q8_1(w + row * 16, h + 16 * t + b, b, q);
        v = share_writer(v);
        if (!lane) out[t * 2048 + row] = v * __fdividef(1.f, 1.f + __expf(-scalar[t]));
    }
}

// Diagnostic only. One CTA, one writer, all compares serialized on sh_cs_.
// Word zero belongs to resident_plan. Words 1..4 count completed checks,
// with a sticky high bit on mismatch. The host drains after the fork join.
__global__ void share_compare(const uint32_t* a, const uint32_t* b, int words, volatile uint32_t* status, int code) {
    __shared__ unsigned mismatch;
    if (!threadIdx.x) mismatch = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < words; i += blockDim.x)
        if (a[i] != b[i]) atomicOr(&mismatch, 0x80000000u);
    __syncthreads();
    if (!threadIdx.x) {
        status[code] = (status[code] + 1) | mismatch;
        __threadfence_system();
    }
}
} // namespace

void q4_share_compare(const void* a, const void* b, int words, uint32_t* error, int code, void* stream) {
    share_compare<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b), words, error, code);
    check("share/compare");
}

void q4_share2(const void* gate, const void* up, const void* down, const void* x, float* sg, float* su,
               void* hidden, const float* scalar, float* out, void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    share_gu2<<<128, 256, 0, s>>>(static_cast<const block_q8_0*>(gate), static_cast<const block_q8_0*>(up),
                                  static_cast<const block_q8_1*>(x), sg, su);
    check("share/gu2");
    native_swiglu_quantize_q8_1(sg, su, hidden, 512, 2, stream);
    share_down<<<512, 256, 0, s>>>(static_cast<const block_q8_0*>(down), static_cast<const block_q8_1*>(hidden),
                                    scalar, out);
    check("share/down");
}
