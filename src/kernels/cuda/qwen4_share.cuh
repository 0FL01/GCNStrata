// Included inside strata::kernels on gfx906 Q4 Lite only.
namespace {
// One Q8_1 block per CTA. Each wave computes two rows; both projections
// reuse the same activation words. Keep native SmallTraits' four lanes per
// block, four ordered contributions per lane and descending XOR64 tree.
__global__ void __launch_bounds__(1024) share_gu(const block_q8_0* gate, const block_q8_0* up,
                                                const block_q8_1* x, block_q8_1* h) {
    __shared__ uint32_t image[64 * 9];
    __shared__ float result[32];
    const int tid = threadIdx.x, t = blockIdx.y, lane = tid & 63;
    if (tid < 64 * 9) image[tid] = reinterpret_cast<const uint32_t*>(x + 64 * t)[tid];
    __syncthreads();
    const auto* a = reinterpret_cast<const block_q8_1*>(image);
#pragma unroll 1
    for (int j = tid / 64; j < 32; j += 16) {
        const int row = blockIdx.x * 32 + j;
        float g = 0, u = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = lane / 4 + 16 * i, q = 2 * (lane & 3);
            g += vec_dot_q8_0_q8_1(gate + row * 64, a + b, b, q);
            u += vec_dot_q8_0_q8_1(up + row * 64, a + b, b, q);
        }
#pragma unroll
        for (int off = 32; off; off >>= 1) {
            g += __shfl_xor(g, off, 64);
            u += __shfl_xor(u, off, 64);
        }
        if (!lane) result[j] = __fmul_rn(__fdividef(g, __fadd_rn(1.f, __expf(-g))), u);
    }
    __syncthreads();
    if (tid < 32) q8_1_store(result[tid], h, t * 512 + blockIdx.x * 32 + tid);
}

// One wave per output, one contribution per lane. Reuse its weight
// fragment across all active columns without a separate scaling pass.
template<int T>
__global__ void share_down(const block_q8_0* w, const block_q8_1* h, const float* scalar, float* out) {
    const int lane = threadIdx.x & 63, row = blockIdx.x * 4 + threadIdx.x / 64;
    const int b = lane / 4, q = 2 * (lane & 3);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = 0.f;
        v += vec_dot_q8_0_q8_1(w + row * 16, h + 16 * t + b, b, q);
#pragma unroll
        for (int off = 32; off; off >>= 1) v += __shfl_xor(v, off, 64);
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

void q4_share(int n, const void* gate, const void* up, const void* down, const void* x, void* hidden,
              const float* scalar, float* out, void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    auto h = static_cast<block_q8_1*>(hidden);
    share_gu<<<dim3(16, n), 1024, 0, s>>>(static_cast<const block_q8_0*>(gate), static_cast<const block_q8_0*>(up),
                                         static_cast<const block_q8_1*>(x), h);
    check("share/gu");
#define SHARE_DOWN(T) case T: share_down<T><<<512, 256, 0, s>>>(static_cast<const block_q8_0*>(down), h, scalar, out); break
    switch (n) {
        SHARE_DOWN(1); SHARE_DOWN(2); SHARE_DOWN(3); SHARE_DOWN(4);
        default: std::abort();
    }
#undef SHARE_DOWN
    check("share/down");
}
