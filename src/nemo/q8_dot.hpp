#pragma once

// Included inside nemo after q8_plane.hpp. Only activations use scratch.
namespace dot_detail {
using I4 = int __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
struct Weight { I4 a, b; };
struct Digits { Weight hi, lo; };
static_assert(sizeof(Digits) == 64 && sizeof(Weight) == 32);

// One float4 per lane. Like moe_detail: x ~= (254*hi + lo)*scale,
// absolute error <= maxabs/64516 plus FP rounding.
__global__ void encode(const F4* __restrict__ x, Digits* __restrict__ a,
                       float* __restrict__ scale, int blocks) {
    int i = blockIdx.x*128 + threadIdx.x;
    if (i/8 >= blocks) return;
    F4 v = x[i];
    float m = fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3])));
#pragma unroll
    for (int d = 4; d; d >>= 1) m = fmaxf(m,__shfl_xor(m,d,64));
    float inv = m > 0.f ? 127.f/m : 0.f;
    unsigned hi = 0, lo = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float z = v[j]*inv, h = nearbyintf(z);
        int l = int(nearbyintf((z-h)*254.f));
        hi |= (unsigned(int(h)) & 255u) << (8*j);
        lo |= (unsigned(l) & 255u) << (8*j);
    }
    auto* words = reinterpret_cast<unsigned*>(a + i/8);
    words[i%8] = hi;
    words[8+i%8] = lo;
    if (!(i%8)) scale[i/8] = m / (127.f*254.f);
}

__device__ __forceinline__ int dot32(Weight w, Weight x) {
    int v = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) v = __builtin_amdgcn_sdot4(w.a[j],x.a[j],v,false);
#pragma unroll
    for (int j = 0; j < 4; ++j) v = __builtin_amdgcn_sdot4(w.b[j],x.b[j],v,false);
    return v;
}

// Combine in int32 (bound 32*128*127*255), then round once to FP32.
// Both paths visit blocks lane%16 + 16*i in ascending order.
__device__ __forceinline__ float update(float acc, Weight w, float dw, Digits x, float dx) {
    int dot = dot32(w,x.hi)*254 + dot32(w,x.lo);
    return fmaf(float(dot),dw*dx,acc);
}

__device__ __forceinline__ float reduce16(float v) {
#pragma unroll
    for (int d = 8; d; d >>= 1) v += __shfl_xor(v,d,64);
    return v;
}

// Four independent rows per wave. No LDS or workgroup barriers. Also
// covers tiny projections and non-tiled input widths without padding.
__global__ void rows(const Weight* __restrict__ q, const __half* __restrict__ d,
                     const Digits* __restrict__ x, const float* __restrict__ scale,
                     float* __restrict__ y, int cols, int out) {
    int row = blockIdx.x*8 + threadIdx.x/16, lane = threadIdx.x%16;
    if (row >= out) return;
    int base = blockIdx.y*cols;
    float sum = 0;
#pragma unroll 2
    for (int k = lane; k < cols; k += 16) {
        int i = row*cols+k;
        sum = update(sum,q[i],__half2float(d[i]),x[base+k],scale[base+k]);
    }
    sum = reduce16(sum);
    if (!lane) y[blockIdx.y*out+row] = sum;
}

// 64 rows x 8 tokens x 512 K. Each wave computes 16 rows, each lane
// holds four Q8 blocks and streams eight pairs of digits through them.
// A 16-lane strip reads 512 contiguous weight bytes. Stage only X:
// each lane loads one 32-byte digit, reused across all 64 rows.
// Constrain the actual CTA size: a 1024-thread allocation budget can
// force this register tile to spill on gfx906.
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_flat_work_group_size(256,256)))
#endif
__global__ void mmq(const Weight* __restrict__ q,
        const __half* __restrict__ d, const Digits* __restrict__ x,
        const float* __restrict__ scale, float* __restrict__ y,
        int cols, int out, int n) {
    __shared__ I4 panel[4][128];
    __shared__ float dx[128];
    const int tid = threadIdx.x, lane = tid%16;
    const int row = blockIdx.x*64 + tid/16, first = blockIdx.y*8;
    const int slot = tid%128, digit = tid/128;
    const int token = first + slot/16;
    const int src = (token < n ? token : n-1)*cols + lane;
    float acc[8][4] = {};
    for (int k = 0; k < cols; k += 16) {
        Weight a = digit ? x[src+k].lo : x[src+k].hi;
        float s = scale[src+k];
        Weight w[4];
        float dw[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = (row+16*r)*cols + k + lane;
            w[r] = q[i];
            dw[r] = __half2float(d[i]);
        }
        // Issue global loads before waiting for readers of the old panel.
        __syncthreads();
        panel[2*digit][slot] = a.a;
        panel[2*digit+1][slot] = a.b;
        if (!digit) dx[slot] = s;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            int p = 16*t+lane;
            Digits v = {{panel[0][p],panel[1][p]}, {panel[2][p],panel[3][p]}};
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[t][r] = update(acc[t][r],w[r],dw[r],v,dx[p]);
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float sum = reduce16(acc[t][r]);
            if (!lane && first+t < n) y[(first+t)*out+row+16*r] = sum;
        }
    }
}
} // namespace dot_detail

void q8_dot(const void* w, const float* x, float* y, int in, int out, int n,
            hipStream_t s, float* tmp) {
    using namespace dot_detail;
    if (n < 1 || n > 128 || in <= 0 || in%32 || out <= 0 || size_t(n)*(in/32)*17 > 2000000)
        throw std::runtime_error("invalid Q8 dot shape or workspace size");
    if (in == width && out == vocab) {
        for (int t = 0; t < n; ++t) q8_plane(w,x+t*in,y+t*out,in,out,s);
        return;
    }
    int cols = in/32, blocks = n*cols;
    auto* q = static_cast<const Weight*>(w);
    auto* d = reinterpret_cast<const __half*>(q + size_t(out)*cols);
    auto* a = reinterpret_cast<Digits*>(tmp);
    float* scale = tmp + blocks*16;
    encode<<<(blocks+15)/16,128,0,s>>>(reinterpret_cast<const F4*>(x),a,scale,blocks);
    if (n >= 5 && !(cols%16) && !(out%64))
        mmq<<<dim3(out/64,(n+7)/8),256,0,s>>>(q,d,a,scale,y,cols,out,n);
    else
        rows<<<dim3((out+7)/8,n),128,0,s>>>(q,d,a,scale,y,cols,out);
}
