#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
namespace dsa_detail {
constexpr int dim = 256, heads = 16, idim = 128, ih = 4, top = 2048;
constexpr int tile = 32, stride = dim + 2;
#ifdef NEMO_DSA_FP32
using Element = float;
#else
using Element = _Float16;
#endif
using H4 = Element __attribute__((ext_vector_type(4)));
constexpr int pair_slots = 2 * sizeof(Element) / sizeof(float);
constexpr int kv_stride = dim * pair_slots, index_stride = idim/2 * pair_slots;

__device__ __forceinline__ H4 load4(const float* p) {
    H4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
__device__ __forceinline__ float sum_octet_leader(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
    return v;
}
__global__ __launch_bounds__(128) void score_long(const float* __restrict__ index,
        const float* __restrict__ q, const float* __restrict__ weights,
        unsigned* __restrict__ keys, unsigned* hist, int n) {
    using Q4 = float __attribute__((ext_vector_type(4)));
    __shared__ Q4 panel[128];
    const int t = threadIdx.x, lane = t & 7, row = blockIdx.x * 16 + t/8;
    __builtin_memcpy(panel+t, q+t*4, sizeof(Q4));
    if (blockIdx.x < 8) hist[blockIdx.x*128+t] = 0;
    H4 packed[4];
    const float* k = index + (row < n ? row : n-1)*index_stride;
#pragma unroll
    for (int i=0; i<4; ++i) packed[i] = load4(k + (lane+8*i)*2*pair_slots);
    __syncthreads();
    float dot[ih] = {};
#pragma unroll
    for (int i=0; i<4; ++i) {
        const Q4 v = __builtin_convertvector(packed[i], Q4);
#pragma unroll
        for (int h=0; h<ih; ++h) {
            const Q4 a = panel[h*32+lane+8*i];
#pragma unroll
            for (int j=0; j<4; ++j) dot[h] += a[j]*v[j];
        }
    }
    float s = 0;
#pragma unroll
    for (int h=0; h<ih; ++h)
        s += fmaxf(sum_octet_leader(dot[h]), 0.f) * (weights[h]*0.04419417382415922f);
    if (!lane && row < n) {
        unsigned u = __float_as_uint(s);
        if ((u << 1) == 0) u = 0;
        keys[row] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
    }
}
__global__ __launch_bounds__(128) void score8(const float* __restrict__ index,
        const float* __restrict__ q, const float* __restrict__ weights,
        unsigned* __restrict__ keys, unsigned* hist, int n) {
    using Q4 = float __attribute__((ext_vector_type(4)));
    __shared__ Q4 panel[128];
    const int t = threadIdx.x, lane = t & 7, row = blockIdx.x * 16 + t/8;
    __builtin_memcpy(panel+t, q+t*4, sizeof(Q4));
    if (blockIdx.x < 8) hist[blockIdx.x*128+t] = 0;
    unsigned packed[4];
    const float* k = index + (row < n ? row : n-1)*32;
#pragma unroll
    for (int i=0; i<4; ++i) packed[i] = __float_as_uint(k[lane+8*i]);
    __syncthreads();
    float dot[ih] = {};
#pragma unroll
    for (int i=0; i<4; ++i) {
        Q4 v;
#pragma unroll
 for(int j=0;j<4;j++){unsigned u=packed[i]>>(8*j);unsigned short h=((u&127)<<7)|((u&128)<<8);_Float16 x;__builtin_memcpy(&x,&h,2);v[j]=float(x)*256.f;}
#pragma unroll
        for (int h=0; h<ih; ++h) {
            const Q4 a = panel[h*32+lane+8*i];
#pragma unroll
            for (int j=0; j<4; ++j) dot[h] += a[j]*v[j];
        }
    }
    float s = 0;
#pragma unroll
    for (int h=0; h<ih; ++h)
        s += fmaxf(sum_octet_leader(dot[h]), 0.f) * (weights[h]*0.04419417382415922f);
    if (!lane && row < n) {
        unsigned u = __float_as_uint(s);
        if ((u << 1) == 0) u = 0;
        keys[row] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
    }
}
}
namespace dot {
constexpr int dim = 256, heads = 16, idim = 128, ih = 4, top = 2048;
constexpr int index_groups = idim/32, index_stride = idim/4 + index_groups;
// 32 channels, so a projection outlier only sets the step for its group.
__device__ __forceinline__ void pack_index(float* dst, float a, float b) {
    const int lane = threadIdx.x & 63;
    float peak = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int d = 8; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 64));
    const float mul = peak > 0.f ? 127.f / peak : 0.f;
    const int x = int(nearbyintf(a * mul)), y = int(nearbyintf(b * mul));
    const unsigned pair = (unsigned(x) & 255u) | ((unsigned(y) & 255u) << 8);
    const unsigned word = pair | (__shfl_xor(pair, 1, 64) << 16);
    if (!(lane & 1)) __builtin_memcpy(dst + lane/2, &word, sizeof(word));
    if (!(lane & 15)) dst[idim/4 + lane/16] = peak * (1.f/127.f);
}

__global__ void pack_queries(const float* q, float* packed) {
    const int head = blockIdx.x * ih + threadIdx.x/64;
    const int i = head*idim + 2*(threadIdx.x & 63);
    pack_index(packed + head*index_stride, q[i], q[i+1]);
}
struct IndexGroup {
    int words[8];
    float scale;
};

__device__ __forceinline__ IndexGroup load_group(const float* row, int lane) {
    IndexGroup v;
    __builtin_memcpy(v.words, row + lane*8, sizeof(v.words));
    v.scale = row[idim/4 + lane];
    return v;
}

__device__ __forceinline__ float index_dot(const IndexGroup& k, const IndexGroup& q) {
    int dot = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        dot = __builtin_amdgcn_sdot4(k.words[i], q.words[i], dot, false);
    float v = float(dot) * (k.scale * q.scale);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
    return v;
}

// Decode and tiled prefill use the same head order and reduction tree.
// Two keys per quad; reuse both across queries and all four signed weights.
template<int Queries>
__global__ __launch_bounds__(64) void score(const float* __restrict__ index,
        const float* __restrict__ q, const float* __restrict__ weights,
        unsigned* __restrict__ keys, int first, int rows) {
    const int query = Queries * blockIdx.x, lane = threadIdx.x & 3;
    const int base = 32 * blockIdx.y + threadIdx.x / 4;
    const int end = query+Queries < rows ? query+Queries : rows;
    const int last = first + end - 2;
    IndexGroup k[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = base + 16*r;
        k[r] = load_group(index + (row < last ? row : last)*index_stride, lane);
    }
#pragma unroll
    for (int a = 0; a < Queries; ++a) {
        if (query+a >= rows) break;
        float value[2] = {};
#pragma unroll
        for (int h = 0; h < ih; ++h) {
            const int head = (query+a)*ih+h;
            const IndexGroup x = load_group(q + head*index_stride, lane);
            const float weight = weights[head] * 0.04419417382415922f;
#pragma unroll
            for (int r = 0; r < 2; ++r)
                value[r] = fmaf(fmaxf(index_dot(k[r], x), 0.f), weight, value[r]);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = base + 16*r;
            if (!lane && row < first + query + a) {
                unsigned u = __float_as_uint(value[r]);
                if ((u << 1) == 0) u = 0; // tie both signed zeros
                keys[(query+a)*gridDim.y*32 + row] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
            }
        }
    }
}

}

__global__ void packed_score(const int* k,const float* scale,const float* q,const float* w,unsigned* keys,unsigned* hist,int n){
 int t=threadIdx.x, row=blockIdx.x*32+t/4, l=t%4;
 if(blockIdx.x<8) hist[blockIdx.x*128+t]=0;
 int i=row<n?row:n-1;
 using Vec=int __attribute__((ext_vector_type(4)));
 Vec a,b; __builtin_memcpy(&a,k+i*32+l*4,16);__builtin_memcpy(&b,k+i*32+l*4+16,16);
 float v=0;
#pragma unroll
 for(int h=0;h<4;h++){
 int d=0;
#pragma unroll
 for(int j=0;j<4;j++){
 d=__builtin_amdgcn_sdot4(a[j],__float_as_int(q[h*36+l*8+j]),d,false);
 d=__builtin_amdgcn_sdot4(b[j],__float_as_int(q[h*36+l*8+j+4]),d,false);}
 float z=d*(scale[i*4+l]*q[h*36+32+l]);
 z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),0x4e,15,15,false));
 z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),0xb1,15,15,false));
 v=fmaf(fmaxf(z,0.f),w[h]*0.04419417382415922f,v);}
 if(!l&&row<n){unsigned u=__float_as_uint(v);if((u<<1)==0)u=0;keys[row]=u^((u>>31)?~0u:0x80000000u);}}
#define OK(e) do{hipError_t err=(e);if(err!=hipSuccess){puts(hipGetErrorString(err));exit(1);}}while(0)
int main(){float *x,*q,*w,*p;unsigned *keys,*hist;
OK(hipMalloc(&x,350016*256));OK(hipMalloc(&q,2048));OK(hipMalloc(&p,2048));OK(hipMalloc(&w,16));OK(hipMalloc(&hist,4096));OK(hipMalloc(&keys,350016*4));
OK(hipMemset(x,58,350016*256));OK(hipMemset(q,60,2048));OK(hipMemset(w,62,16));
hipEvent_t a,b; OK(hipEventCreate(&a));OK(hipEventCreate(&b));
for(int n:{90287,117607,137886,350000})for(int r=0;r<6;r++)for(int j=0;j<4;j++){
OK(hipEventRecord(a));for(int t=0;t<200;t++){
if(j==0)dsa_detail::score_long<<<(n+15)/16,128>>>(x,q,w,keys,hist,n);
if(j==1)dsa_detail::score8<<<(n+15)/16,128>>>(x,q,w,keys,hist,n);
if(j>=2){if(j==2)dot::pack_queries<<<1,256>>>(q,p);packed_score<<<(n+31)/32,128>>>((int*)x,x+350016*32,p,w,keys,hist,n);}}
OK(hipGetLastError());OK(hipEventRecord(b));OK(hipEventSynchronize(b));float ms;OK(hipEventElapsedTime(&ms,a,b));printf("%d %d %d %.3f\n",n,r,j,ms*5);}}
