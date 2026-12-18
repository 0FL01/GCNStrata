#pragma once
// Included inside nemo, after logistic and the reference norm.
const bool use_wide = [] {
    const char* p = std::getenv("NEMO_WIDE");
    return p && p[0]=='1' && !p[1];
}();

__global__ void prepare_wide(float* read) {
    int i = threadIdx.x;
    if (i<3) read[i] = logistic(read[i]);
}

const float* wide_read(Layer& l, const std::string& key) {
    // Layer::get allocates a fresh writable device copy, never a shared
    // model view. Stage synchronizes initialization before any stream runs.
    const float* read = l.f32(key);
    if (use_wide) {
        prepare_wide<<<1,64>>>(const_cast<float*>(read));
        HIP_OK(hipGetLastError());
    }
    return read;
}

// One CTA per token. Keep the 256-stride scalar striping: adjacent float4
// loads per lane would change both the 12-term sum and the wave reduction.
template<bool Dual, bool Update, class T>
__device__ __forceinline__ void wide_norm_impl(
                          T* __restrict__ r, const float* __restrict__ read,
                          const float* __restrict__ gain, float* __restrict__ y,
                          const float* __restrict__ sc_read, const float* __restrict__ sc_gain,
                          float* __restrict__ shortcut, const float* __restrict__ u,
                          const float* __restrict__ write, const float* __restrict__ retain) {
    static_assert(width==12*256 && wide==3*width);
    r+=blockIdx.x*wide;
    y+=blockIdx.x*width;
    if constexpr (Dual) shortcut+=blockIdx.x*width;
    __shared__ float sums[4], sc_sums[4];
    int tid = threadIdx.x;
    float a[12], b[12], ss=0, sc=0;
#pragma unroll
    for (int j=0; j<12; ++j) {
        int i = j*256+tid;
        // This thread owns all three lanes for i. Publish the exact update
        // for the later FFN add and forward the same FP32 values to RMSNorm.
        float v[3];
#pragma unroll
        for (int k=0; k<3; ++k) {
            float x=r[k*width+i];
            if constexpr (Update) {
                x = (1.f-0.1f*logistic(-retain[k]))*x + (2.f*logistic(write[k]))*u[i];
                r[k*width+i]=x;
            }
            v[k]=x;
        }
        float x0=v[0], x1=v[1], x2=v[2];
        a[j] = read[0]*x0+read[1]*x1+read[2]*x2;
        ss += a[j]*a[j];
        if constexpr (Dual) {
            b[j] = sc_read[0]*x0+sc_read[1]*x1+sc_read[2]*x2;
            sc += b[j]*b[j];
        }
    }
    for (int d=32; d; d>>=1) {
        ss += __shfl_down(ss,d,64);
        if constexpr (Dual) sc += __shfl_down(sc,d,64);
    }
    if (!(tid%64)) {
        sums[tid/64]=ss;
        if constexpr (Dual) sc_sums[tid/64]=sc;
    }
    __syncthreads();
    float inv = rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width + 1e-5f);
    float sc_inv=0;
    if constexpr (Dual) sc_inv = rsqrtf((sc_sums[0]+sc_sums[1]+sc_sums[2]+sc_sums[3])/width + 1e-5f);
#pragma unroll
    for (int j=0; j<12; ++j) {
        int i = j*256+tid;
        y[i]=a[j]*inv*gain[i];
        if constexpr (Dual) shortcut[i]=b[j]*sc_inv*sc_gain[i];
    }
}

template<bool Dual>
__global__ void wide_norm(const float* __restrict__ r, const float* __restrict__ read,
                          const float* __restrict__ gain, float* __restrict__ y,
                          const float* __restrict__ sc_read, const float* __restrict__ sc_gain,
                          float* __restrict__ shortcut) {
    wide_norm_impl<Dual,false>(r,read,gain,y,sc_read,sc_gain,shortcut,nullptr,nullptr,nullptr);
}

// Decode only: one row, with the pre-mixer shortcut already materialized.
__global__ void wide_update_norm(float* __restrict__ r, const float* __restrict__ u,
                                 const float* __restrict__ write, const float* __restrict__ retain,
                                 const float* __restrict__ read, const float* __restrict__ gain,
                                 float* __restrict__ y) {
    wide_norm_impl<false,true>(r,read,gain,y,nullptr,nullptr,nullptr,u,write,retain);
}

void wide_input(const float* r, const float* read, const float* gain, float* y, hipStream_t s, int n) {
    if (use_wide) wide_norm<false><<<n,256,0,s>>>(r,read,gain,y,nullptr,nullptr,nullptr);
    else norm<<<n,256,0,s>>>(r,read,gain,y);
}
