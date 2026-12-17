#pragma once

// Included inside nemo after q8_plane.hpp. Only activations use scratch.
namespace digit_detail {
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
// Both paths visit blocks lane%8 + 8*i in ascending order.
__device__ __forceinline__ float update(float acc, Weight w, float dw, Digits x, float dx) {
    // Each signed dot fits 20 bits. Avoid LLVM's 64-bit multiply-add.
    int dot;
    asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(dot)
        : "v"(dot32(w,x.hi)), "s"(254), "v"(dot32(w,x.lo)));
    return fmaf(float(dot),dw*dx,acc);
}

// The only consumer is lane zero of each eight-lane strip. DPP shifts by
// four within a 16-lane row, then swaps pairs and neighbours in each quad.
__device__ __forceinline__ float reduce8(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x104,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x4e,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0xb1,15,15,false));
    return v;
}

// One wave per eight output rows. No LDS or read/write dependencies
// between waves. Also handles tiny and non-tiled projections.
__global__ void __launch_bounds__(64) rows(const Weight* __restrict__ q,
        const __half* __restrict__ d, const Digits* __restrict__ x,
        const float* __restrict__ scale, float* __restrict__ y, int cols, int out) {
    const int row = blockIdx.x*8 + threadIdx.x/8, lane = threadIdx.x%8;
    if (row >= out) return;
    const int base = blockIdx.y*cols;
    float sum = 0;
#pragma unroll 1
    for (int k = 0; k < cols; k += 8) {
        int i = row*cols+k+lane, j = base+k+lane;
        Weight w = q[i];
        Digits a = x[j];
        __half dw = d[i];
        float dx = scale[j];
        // Keep all payload loads ahead of the first dependent dot.
#if __has_builtin(__builtin_amdgcn_sched_barrier)
        __builtin_amdgcn_sched_barrier(0);
#endif
        sum = update(sum,w,__half2float(dw),a,dx);
    }
    sum = reduce8(sum);
    if (!lane) y[blockIdx.y*out+row] = sum;
}

// 32 rows x 32 tokens x 256 K. Each thread stages one weight and one
// activation block; all 32 partners reuse them. Split LDS into int4 planes
// so each group of eight lanes touches 32 adjacent banks. Each wave owns
// eight strips of four rows, keeping the weights live across eight tokens.
__global__ void __launch_bounds__(256) panel(const Weight* __restrict__ q,
        const __half* __restrict__ d, const Digits* __restrict__ x,
        const float* __restrict__ scale, float* __restrict__ y, int cols, int out, int n) {
    __shared__ I4 data[6][256];
    __shared__ float sw[256], sx[256];
    const int tid = threadIdx.x, lane = tid%8;
    const int first = blockIdx.x*32, start = blockIdx.y*32;
    const int row = tid/8%8, token = tid/64;
    const int src = start + tid/8;
    const int wi = (first+tid/8)*cols + lane;
    const int xi = (src < n ? src : n-1)*cols + lane;
    float acc[8][4] = {};
    for (int k = 0; k < cols; k += 8) {
        Weight w = q[wi+k];
        Digits a = x[xi+k];
        float dw = __half2float(d[wi+k]), dx = scale[xi+k];
        __syncthreads();
        data[0][tid] = w.a;
        data[1][tid] = w.b;
        data[2][tid] = a.hi.a;
        data[3][tid] = a.hi.b;
        data[4][tid] = a.lo.a;
        data[5][tid] = a.lo.b;
        sw[tid] = dw;
        sx[tid] = dx;
        __syncthreads();
        Weight weights[4];
        float scales[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int p = (row+8*r)*8+lane;
            weights[r] = {data[0][p],data[1][p]};
            scales[r] = sw[p];
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            int p = (token+4*t)*8+lane;
            Digits v = {{data[2][p],data[3][p]}, {data[4][p],data[5][p]}};
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[t][r] = update(acc[t][r],weights[r],scales[r],v,sx[p]);
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        int dst = start+token+4*t;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float sum = reduce8(acc[t][r]);
            if (!lane && dst < n) y[dst*out+first+row+8*r] = sum;
        }
    }
}

// Four waves, 64 rows x 16 tokens. Keep two rows of W per strip in
// registers (no W staging or cross-wave W reads). Only X crosses waves:
// each pair of strips puts hi and lo for one token in adjacent LDS octets.
// Each wave then broadcasts the same eight blocks across its eight strips.
// Alternating X buffers need only one barrier per stripe: the barrier for
// stripe i+1 also retires all reads of i before the buffer is reused in i+2.
__global__ void __attribute__((amdgpu_flat_work_group_size(1,256)))
tile37(const Weight* __restrict__ q, const __half* __restrict__ d,
       const Digits* __restrict__ x, const float* __restrict__ scale,
       float* __restrict__ y, unsigned cols, unsigned out, unsigned n) {
    __shared__ I4 data[2][2][256];
    __shared__ float scales[2][128];
    const unsigned tid = threadIdx.x, lane = tid%8;
    const unsigned first = blockIdx.x*64, start = blockIdx.y*16;
    const unsigned row = tid/8;
    const unsigned src = start + tid/16;
    const unsigned wi = (first+row)*cols + lane;
    const unsigned xi = (src < n ? src : n-1)*cols + lane;
    float acc[16][2] = {};
#pragma unroll 1
    for (unsigned k = 0; k < cols; k += 8) {
        Weight w0 = q[wi+k];
        float dw0 = __half2float(d[wi+k]);
        Weight w1 = q[wi+32*cols+k];
        float dw1 = __half2float(d[wi+32*cols+k]);
        const bool hi = !(tid & 8);
        Weight part = hi ? x[xi+k].hi : x[xi+k].lo;
        float dx = hi ? scale[xi+k] : 0.f;
        auto& xs = data[(k/8)%2];
        auto& sx = scales[(k/8)%2];
        xs[0][tid] = part.a;
        xs[1][tid] = part.b;
        if (hi) sx[tid/16*8+lane] = dx;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            unsigned p = t*16+lane;
            Digits v = {{xs[0][p],xs[1][p]}, {xs[0][p+8],xs[1][p+8]}};
            acc[t][0] = update(acc[t][0],w0,dw0,v,sx[t*8+lane]);
            acc[t][1] = update(acc[t][1],w1,dw1,v,sx[t*8+lane]);
            // Compiler fence only: do not keep the next tokens' digits live.
#if __has_builtin(__builtin_amdgcn_sched_barrier)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        unsigned dst = start+t;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = reduce8(acc[t][r]);
            if (!lane && dst < n) y[dst*out+first+row+32*r] = sum;
        }
    }
}

const bool use_tile37 = [] {
    const char* mode = std::getenv("NEMO_TILE37");
    return mode && mode[0]=='1' && !mode[1];
}();

const bool enabled = planes && [] {
    const char* mode = std::getenv("NEMO_DIGIT");
    return mode && mode[0]=='1' && !mode[1];
}();

// One allocation per issuing stream, separate from Layer::workspace.
// A stage and the MTP worker may overlap on GPU 2. A fork temporarily
// replaces the binding on the same host thread while enqueueing its route.
struct Workspace {
    hipStream_t stream{};
    float* ptr = nullptr;
    size_t blocks = 0;
    void init(Layer& owner, hipStream_t s, int rows, int in) {
        if (!enabled) return;
        stream = s;
        blocks = size_t(rows)*(in/32);
        ptr = owner.alloc(17*blocks);
    }
};
thread_local const Workspace* current = nullptr;
struct Binding {
    const Workspace* previous = current;
    explicit Binding(const Workspace& ws) { current = &ws; }
    ~Binding() { current = previous; }
};

void launch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    if (n < 1 || n > tile_rows || in <= 0 || in%256 || out <= 0 ||
        !current || current->stream != s || !current->ptr || size_t(n)*(in/32) > current->blocks)
        throw std::runtime_error("invalid digit Q8 shape or stream workspace");
    const int cols = in/32, blocks = n*cols;
    auto* q = static_cast<const Weight*>(w);
    auto* d = reinterpret_cast<const __half*>(q + size_t(out)*cols);
    auto* a = reinterpret_cast<Digits*>(current->ptr);
    auto* scale = current->ptr + 16*blocks;
    encode<<<(blocks+15)/16,128,0,s>>>(reinterpret_cast<const F4*>(x),a,scale,blocks);
    if (n >= 16 && !(out%64) && use_tile37)
        tile37<<<dim3(out/64,(n+15)/16),256,0,s>>>(q,d,a,scale,y,cols,out,n);
    else if (n >= 16 && !(out%32))
        panel<<<dim3(out/32,(n+31)/32),256,0,s>>>(q,d,a,scale,y,cols,out,n);
    else
        rows<<<dim3((out+7)/8,n),64,0,s>>>(q,d,a,scale,y,cols,out);
}
} // namespace digit_detail
