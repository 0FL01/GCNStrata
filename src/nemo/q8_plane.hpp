// Included inside nemo after QBlock. Layout: all signed bytes, then all
// original half scales. GGUF order unless striped. No row padding.
namespace plane_detail {
using Octet = signed char __attribute__((ext_vector_type(8)));
using Inputs = float __attribute__((ext_vector_type(8), aligned(16)));

// Zip the two logical half-waves within each 512-column stripe. Each
// 16-byte pair contains octets k and k+32; each half2 spans blocks b,b+8.
// A 65536-block staging chunk is an integer number of stripes.
using Pair = signed char __attribute__((ext_vector_type(16)));
template<int Half, bool Striped>
__device__ __forceinline__ int slot(int i) {
    if constexpr (!Striped) return i;
    return (i & ~(2*Half-1)) | ((i & (Half-1)) << 1) | ((i & Half) != 0);
}

__global__ void split(const QBlock* src, Octet* q, __half* d, int count, bool striped) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (striped) {
        d[slot<8,true>(i)] = src[i].d;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            __builtin_memcpy(q + slot<32,true>(4*i+j), src[i].q + 8*j, 8);
        return;
    }
    d[i] = src[i].d;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        __builtin_memcpy(q + 4*i+j, src[i].q + 8*j, 8);
}

// Same eight products per lane, scale FMA and wave tree as q8_rows.
// Share activation loads across two rows on large grids.
template<int Rows, int Unroll, bool Striped>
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
            Octet v = q[slot<32,Striped>(i)];
            float dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(float(v[j]), a[j], dot);
            acc[r] = fmaf(__half2float(d[slot<8,Striped>(i/4)]), dot, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        for (int delta = 32; delta; delta >>= 1)
            acc[r] += __shfl_down(acc[r], delta, 64);
        if (!lane) y[row+r] = acc[r];
    }
}

const int fast_mode = [] {
    const char* mode = std::getenv("NEMO_Q8_FAST");
    if (!mode || !mode[0] || mode[1]) return 0;
    return mode[0] == '2' ? 2 : mode[0] == '1' ? 1 : 0;
}();

// gfx906: wave64, four 16-lane DPP rows. Only the low half of each
// successive group feeds lane zero. Let LLVM schedule DPP hazards.
template<int Width = 32>
__device__ __forceinline__ float reduce_half(float v) {
    v += __shfl_down(v,16,Width);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x128,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x104,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x4e,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0xb1,15,15,false));
    return v;
}

__device__ __forceinline__ float reduce_first(float v) {
    v += __shfl_down(v,32,64);
    return reduce_half<64>(v);
}

// Full tiles only. Trade two K steps x two rows for one x four: same
// four independent dot chains, half the X loads but fewer waves per grid.
template<int Rows, int Steps, bool Striped>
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
                weights[t][r] = q[slot<32,Striped>(i)];
                scales[t][r] = __half2float(d[slot<8,Striped>(i/4)]);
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
#pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = reduce_first(acc[r]);
    if (!lane) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) y[row+r] = acc[r];
    }
}
} // namespace plane_detail

void repack_plane(void* gpu_raw, size_t bytes, bool striped) {
    using namespace plane_detail;
    if (!bytes || bytes % sizeof(QBlock)) throw std::runtime_error("invalid Q8 plane size");
    const size_t blocks = bytes / sizeof(QBlock), chunk = std::min(blocks, size_t(65536));
    if (striped && blocks % 16) throw std::runtime_error("incomplete Q8 stripe");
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
        split<<<(count+255)/256,256>>>(staging, q+4*i, scales+i, count, striped);
        HIP_OK(hipGetLastError());
    }
    HIP_OK(hipMemcpy(q+4*blocks, scales, blocks*sizeof(__half), hipMemcpyDeviceToDevice));
}

template<bool Striped>
void launch_plane(const void* w, const float* x, float* y, int in, int out, hipStream_t s) {
    using namespace plane_detail;
    auto* q = static_cast<const Octet*>(w);
    auto* d = reinterpret_cast<const __half*>(q + size_t(out)*(in/8));
    auto* a = reinterpret_cast<const Inputs*>(x);
    if (fast_mode && out >= 128 && !(out%8) && !(in%1024)) {
        if (fast_mode == 2 && out >= 3072 && !(out%16))
            tiled<4,1,Striped><<<out/16,256,0,s>>>(q,d,a,y,in/8);
        else
            tiled<2,2,Striped><<<out/8,256,0,s>>>(q,d,a,y,in/8);
        return;
    }
    if (out>=128 && !(out%8))
        rows<2,2,Striped><<<(out+7)/8,256,0,s>>>(q,d,a,y,in/8,out);
    else
        rows<1,3,Striped><<<(out+3)/4,256,0,s>>>(q,d,a,y,in/8,out);
}

void q8_plane(const void* w, const float* x, float* y, int in, int out, hipStream_t s) {
    if (striped_matrix(in,out)) launch_plane<true>(w,x,y,in,out,s);
    else launch_plane<false>(w,x,y,in,out,s);
}
