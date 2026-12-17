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
template<bool Dual>
__global__ void wide_norm(const float* __restrict__ r, const float* __restrict__ read,
                          const float* __restrict__ gain, float* __restrict__ y,
                          const float* __restrict__ sc_read, const float* __restrict__ sc_gain,
                          float* __restrict__ shortcut) {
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
        float x0=r[i], x1=r[i+width], x2=r[i+2*width];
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

void wide_input(const float* r, const float* read, const float* gain, float* y, hipStream_t s, int n) {
    if (use_wide) wide_norm<false><<<n,256,0,s>>>(r,read,gain,y,nullptr,nullptr,nullptr);
    else norm<<<n,256,0,s>>>(r,read,gain,y);
}
