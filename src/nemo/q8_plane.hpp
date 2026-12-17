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
// Share activation loads across two rows only on the large vocabulary grid.
template<int Rows, int Unroll>
__global__ void rows(const Octet* __restrict__ q, const __half* __restrict__ d,
                     const Inputs* __restrict__ x, float* __restrict__ y, int n, int out) {
    int row = (blockIdx.x * 4 + threadIdx.x / 64) * Rows;
    if (row >= out) return;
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
    if (in == width && out == vocab)
        rows<2,2><<<(out+7)/8,256,0,s>>>(q,d,a,y,in/8,out);
    else
        rows<1,3><<<(out+3)/4,256,0,s>>>(q,d,a,y,in/8,out);
}
