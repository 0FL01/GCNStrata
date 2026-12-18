// Included inside nemo after QBlock. Layout: all signed bytes, then all
// original half scales, both in GGUF block order. No row padding.
namespace plane_detail {
using Octet = signed char __attribute__((ext_vector_type(8)));
using Inputs = float __attribute__((ext_vector_type(8), aligned(16)));

__global__ void split(const QBlock* src, Octet* q, __half* d, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    d[i] = src[i].d;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        __builtin_memcpy(q + 4*i+j, src[i].q + 8*j, 8);
}

// Same eight products per lane, scale FMA and wave tree as q8_rows.
// Share activation loads across two rows on large grids.
template<int Rows, int Unroll>
__device__ __forceinline__ void project_rows(const Octet* __restrict__ q,
        const __half* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int n, int row) {
    int lane = threadIdx.x % 64;
    float acc[Rows] = {};
#pragma unroll Unroll
    for (int k = lane; k < n; k += 64) {
        Inputs a = x[k];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            int i = (row+r)*n + k;
            Octet v = q[i];
            float dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(float(v[j]), a[j], dot);
            acc[r] = fmaf(__half2float(d[i/4]), dot, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        for (int delta = 32; delta; delta >>= 1)
            acc[r] += __shfl_down(acc[r], delta, 64);
        if (!lane) y[row+r] = acc[r];
    }
}

template<int Rows, int Unroll>
__global__ void rows(const Octet* __restrict__ q, const __half* __restrict__ d,
                     const Inputs* __restrict__ x, float* __restrict__ y, int n, int out) {
    int row = (blockIdx.x * 4 + threadIdx.x / 64) * Rows;
    if (row >= out) return;
    project_rows<Rows, Unroll>(q, d, x, y, n, row);
}

const int fast_mode = [] {
    const char* mode = std::getenv("NEMO_Q8_FAST");
    if (!mode || !mode[0] || mode[1]) return 0;
    return mode[0] == '2' ? 2 : mode[0] == '1' ? 1 : 0;
}();

// gfx906: wave64, four 16-lane DPP rows. Only the low half of each
// successive group feeds lane zero. Let LLVM schedule DPP hazards.
__device__ __forceinline__ float reduce_first(float v) {
    v += __shfl_down(v,32,64);
    v += __shfl_down(v,16,64);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x128,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x104,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x4e,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0xb1,15,15,false));
    return v;
}

template<int Rows>
__device__ __forceinline__ void store_tile(float (&acc)[Rows], float* y, int row, int lane) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = reduce_first(acc[r]);
    if (!lane) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) y[row+r] = acc[r];
    }
}

// Four rows per wave. Keep the lookahead in raw form: no conversions
// dependent on the new VMEM reads until the previous stripe is consumed.
struct Stripe {
    Inputs a;
    Octet v[4];
    __half scale[4];
};

template<int N>
__device__ __forceinline__ Stripe fetch_stripe(const Octet* q, const __half* d,
        const Inputs* x, int k) {
    Stripe p;
    p.a = x[k];
#pragma unroll
    for (int r = 0; r < 4; ++r) p.v[r] = q[r*N + k];
#pragma unroll
    for (int r = 0; r < 4; ++r) p.scale[r] = d[r*(N/4) + k/4];
    return p;
}

template<int N>
__device__ __forceinline__ void stream_four_rows(const Octet* __restrict__ q,
        const __half* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int base) {
    static_assert(N == 384 || N == 512);
    const int lane = threadIdx.x % 64;
    const int row = base + 4 * __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    q += row*N;
    d += row*(N/4);
    float acc[4] = {};
    Stripe current = fetch_stripe<N>(q, d, x, lane);
#pragma unroll
    for (int k = 0; k < N; k += 64) {
        Stripe next;
        if (k + 64 < N) next = fetch_stripe<N>(q, d, x, lane + k + 64);
        // Bound the scheduling window to two stripes. Not a waitcnt or
        // a workgroup barrier: the next stripe can still be in flight.
        __builtin_amdgcn_sched_barrier(0);
        float dot[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                dot[r] = fmaf(float(current.v[r][j]), current.a[j], dot[r]);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[r] = fmaf(__half2float(current.scale[r]), dot[r], acc[r]);
        if (k + 128 < N) __builtin_amdgcn_sched_barrier(0);
        if (k + 64 < N) current = next;
    }
    store_tile(acc, y, row, lane);
}

template<int N>
__global__ void __launch_bounds__(256) streamed(const Octet* q, const __half* d,
        const Inputs* x, float* y) {
    stream_four_rows<N>(q, d, x, y, blockIdx.x * 16);
}

// Full tiles only. Trade two K steps x two rows for one x four: same
// four independent dot chains, half the X loads but fewer waves per grid.
template<int Rows, int Steps>
__global__ void __launch_bounds__(256) tiled(const Octet* __restrict__ q,
        const __half* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int n) {
    const int row = (blockIdx.x*4 + threadIdx.x/64)*Rows, lane = threadIdx.x%64;
    const int first = row*n + lane;
    float acc[Rows] = {};
    for (int base = 0; base < n; base += 64*Steps) {
        Inputs a[Steps];
        Octet weights[Steps][Rows];
        float scales[Steps][Rows], dot[Steps][Rows] = {};
#pragma unroll
        for (int t = 0; t < Steps; ++t) {
            int k = base + 64*t;
            a[t] = x[k+lane];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                int i = first + r*n + k;
                weights[t][r] = q[i];
                scales[t][r] = __half2float(d[i/4]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int t = 0; t < Steps; ++t) {
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    dot[t][r] = fmaf(float(weights[t][r][j]), a[t][j], dot[t][r]);
            }
        }
#pragma unroll
        for (int t = 0; t < Steps; ++t) {
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                acc[r] = fmaf(scales[t][r], dot[t][r], acc[r]);
        }
    }
    store_tile(acc, y, row, lane);
}
} // namespace plane_detail

void repack_plane(void* gpu_raw, size_t bytes) {
    using namespace plane_detail;
    if (!bytes || bytes % sizeof(QBlock)) throw std::runtime_error("invalid Q8 plane size");
    const size_t blocks = bytes / sizeof(QBlock), chunk = std::min(blocks, size_t(65536));
    void* tmp = nullptr;
    HIP_OK(hipMalloc(&tmp, chunk*sizeof(QBlock) + blocks*sizeof(__half)));
    std::unique_ptr<void, decltype(&hipFree)> guard(tmp, &hipFree);
    auto* staging = static_cast<QBlock*>(tmp);
    auto* scales = reinterpret_cast<__half*>(staging + chunk);
    auto* q = static_cast<Octet*>(gpu_raw);
    // Forward compaction never touches the next chunk. Delay the scale tail
    // until its source has been consumed (48 MiB + 2.125 MiB peak for LM).
    for (size_t i = 0; i < blocks; i += chunk) {
        int count = int(std::min(chunk, blocks-i));
        HIP_OK(hipMemcpy(staging, static_cast<QBlock*>(gpu_raw)+i,
                         count*sizeof(QBlock), hipMemcpyDeviceToDevice));
        split<<<(count+255)/256,256>>>(staging, q+4*i, scales+i, count);
        HIP_OK(hipGetLastError());
    }
    HIP_OK(hipMemcpy(q+4*blocks, scales, blocks*sizeof(__half), hipMemcpyDeviceToDevice));
}

void q8_plane(const void* w, const float* x, float* y, int in, int out, hipStream_t s) {
    using namespace plane_detail;
    auto* q = static_cast<const Octet*>(w);
    auto* d = reinterpret_cast<const __half*>(q + size_t(out)*(in/8));
    auto* a = reinterpret_cast<const Inputs*>(x);
    if (fast_mode && out >= 128 && !(out%8) && !(in%1024)) {
        if (fast_mode == 2 && out >= 3072 && !(out%16)) {
            if (in == 3072)
                streamed<3072/8><<<out/16,256,0,s>>>(q,d,a,y);
            else if (in == 4096)
                streamed<4096/8><<<out/16,256,0,s>>>(q,d,a,y);
            else
                tiled<4,1><<<out/16,256,0,s>>>(q,d,a,y,in/8);
        } else {
            tiled<2,2><<<out/8,256,0,s>>>(q,d,a,y,in/8);
        }
        return;
    }
    if (out>=128 && !(out%8))
        rows<2,2><<<(out+7)/8,256,0,s>>>(q,d,a,y,in/8,out);
    else
        rows<1,3><<<(out+3)/4,256,0,s>>>(q,d,a,y,in/8,out);
}
