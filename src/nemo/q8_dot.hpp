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

// Only lane zero of each strip is consumed. Rotate by eight (xor 8),
// then shift left by four: lanes 0..3 read 4..7, exactly as xor 4.
// Quad permutations finish xor 2,1. No cross-row or LDS permutes.
__device__ __forceinline__ float reduce_first(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x128,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x104,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x4e,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0xb1,15,15,false));
    return v;
}

// Prefill: 64 rows x 16 tokens, eight waves. Trade two resident weights
// per lane instead of four for twice the weight reuse at the same 32
// accumulators. The short-batch 64x8 tile uses four waves. Each thread
// stages one 32-byte digit; only the activation panel goes through LDS.
template<int Tokens, int Rows, bool Tail>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_flat_work_group_size(256,512)))
#endif
__global__ void mmq(const Weight* __restrict__ q,
        const __half* __restrict__ d, const Digits* __restrict__ x,
        const float* __restrict__ scale, float* __restrict__ y,
        int cols, int out, int n) {
    constexpr int slots = Tokens*16, strips = Tokens*2;
    __shared__ I4 panel[4][slots];
    __shared__ float dx[slots];
    const int tid = threadIdx.x, lane = tid%16;
    const int row = blockIdx.x*strips*Rows + tid/16, first = blockIdx.y*Tokens;
    const int slot = tid%slots, digit = tid/slots;
    const int token = first + slot/16;
    const int base = (token < n ? token : n-1)*cols;
    float acc[Tokens][Rows] = {};
    for (int k = 0; k < cols; k += 16) {
        // Missing blocks must skip the FMA, not merely contribute zero.
        // All threads still participate in both panel barriers.
        const bool valid = !Tail || k+lane < cols;
        int src = base+k+lane;
        Weight a = {};
        if (valid) a = digit ? x[src].lo : x[src].hi;
        float s = valid && !digit ? scale[src] : 0.f;
        Weight w[Rows];
        float dw[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            int j = row+strips*r;
            if (valid && (!Tail || j < out)) {
                int i = j*cols + k + lane;
                w[r] = q[i];
                dw[r] = __half2float(d[i]);
            }
        }
        __syncthreads();
        panel[2*digit][slot] = a.a;
        panel[2*digit+1][slot] = a.b;
        if (!digit) dx[slot] = s;
        __syncthreads();
        if (valid) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                int p = 16*t+lane;
                Digits v = {{panel[0][p],panel[1][p]}, {panel[2][p],panel[3][p]}};
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    if (!Tail || row+strips*r < out)
                        acc[t][r] = update(acc[t][r],w[r],dw[r],v,dx[p]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            int j = row+strips*r;
            float sum = reduce_first(acc[t][r]);
            if (!lane && first+t < n && (!Tail || j < out)) y[(first+t)*out+j] = sum;
        }
    }
}
} // namespace dot_detail

void q8_dot(const void* w, const float* x, float* y, int in, int out, int n,
            hipStream_t s, float* tmp) {
    using namespace dot_detail;
    if (n < 1 || n > tile_rows || in <= 0 || in%32 || out <= 0 || size_t(n)*(in/32)*17 > 2000000)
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
    if (n < 5 || out < 16) {
        rows<<<dim3((out+7)/8,n),128,0,s>>>(q,d,a,scale,y,cols,out);
    } else if (out%64 || cols%16) {
        // GDP 24/72 outputs and MoE 768 input (24 blocks).
        mmq<8,2,true><<<dim3((out+31)/32,(n+7)/8),256,0,s>>>(q,d,a,scale,y,cols,out,n);
    } else if (out >= 512 && (n%16 == 0 || n%16 >= 9)) {
        // Use the wider panel only when it costs no extra padded tokens.
        mmq<16,2,false><<<dim3(out/64,(n+15)/16),512,0,s>>>(q,d,a,scale,y,cols,out,n);
    } else {
        mmq<8,4,false><<<dim3(out/64,(n+7)/8),256,0,s>>>(q,d,a,scale,y,cols,out,n);
    }
}
