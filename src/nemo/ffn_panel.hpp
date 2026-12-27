#pragma once
// Included inside nemo::moe_detail. The Up producer writes two int4 planes
// and FP32 scales into the existing private hidden row (36 B per 32 values).
// No batch workspace: the routed experts may still be using the other stream.
template<int K, int Threads>
__global__ void __launch_bounds__(Threads)
panel_down(const q8i::I* __restrict__ w, const q8i::I* __restrict__ input, float* __restrict__ y) {
    using q8i::I;
    static_assert(K % 128 == 0 && Threads >= K && embed % (Threads/32) == 0);
    constexpr int S = embed*K;
    const int t = threadIdx.x, lane = t%32, row = blockIdx.x*(Threads/32) + t/32;
    const auto* scales = reinterpret_cast<const __half*>(w + 2*S);
    __shared__ I panel[2*K];
    __shared__ float factor[K];
    // Request the cached activation first, then issue four stripes of
    // streaming weights before waiting for LDS. Each lane owns the same
    // K sequence as the ordinary FP32-input projection, including K=384.
    constexpr int loads = (2*K + Threads-1)/Threads;
    I digits[loads];
#pragma unroll
    for (int i=0; i<loads; ++i) if (t+i*Threads<2*K) digits[i] = input[t+i*Threads];
    float scale;
    if (t<K) scale = reinterpret_cast<const float*>(input+2*K)[t];
    float z = 0;
#pragma unroll
    for (int first=0; first<K; first+=128) {
        I lo[4], hi[4];
        __half d[4];
#pragma unroll
        for (int p=0; p<4; ++p) {
            const int j = row*K + first + lane + 32*p;
            lo[p] = w[j]; hi[p] = w[S+j]; d[p] = scales[j];
        }
        __builtin_amdgcn_sched_barrier(0);
        if (!first) {
#pragma unroll
            for (int i=0; i<loads; ++i) if (t+i*Threads<2*K) panel[t+i*Threads] = digits[i];
            if (t<K) factor[t] = scale;
            __syncthreads();
        }
#pragma unroll
        for (int p=0; p<4; ++p) {
            const int k = first + lane + 32*p;
            z = q8i::update(lo[p], hi[p], __half2float(d[p]), panel[k], panel[K+k], factor[k], z);
        }
        if (first+128<K) __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int d=16; d; d>>=1) z += __shfl_xor(z, d, 64);
    if (!lane) y[row] = z;
}

template<int H>
void panel_ffn(const void* up, const void* down, const float* x, float* h, float* y, hipStream_t s) {
    static_assert(H == hidden || H == dense);
    constexpr int K = H/32, threads = H == hidden ? 256 : 512;
    q8i::prefetch<embed/32, 16, 3, Activated, true><<<K, 1024, 0, s>>>(
        static_cast<const q8i::I*>(up), reinterpret_cast<const q8i::F*>(x), h, H);
    HIP_OK(hipGetLastError());
    panel_down<K, threads><<<embed/(threads/32), threads, 0, s>>>(
        static_cast<const q8i::I*>(down), reinterpret_cast<const q8i::I*>(h), y);
    HIP_OK(hipGetLastError());
}
