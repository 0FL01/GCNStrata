#pragma once
#include "block.hpp"

namespace nemo::hyperloop {
constexpr int rank=256, pieces=12, chunk=wide/pieces;
static_assert(width==3072 && wide==9216 && chunk==768);

inline unsigned bf(const unsigned char* p) { return p[0]+256u*p[1]; }
inline float expand(const unsigned char* p) {
    uint32_t bits=bf(p)<<16;
    float x;
    std::memcpy(&x,&bits,4);
    return x;
}
// Transpose for contiguous wave reads. The pinned matrices have unbiased
// exponents -27..-4; scaling by 2^16 makes every coefficient normal in half.
inline void pack(const unsigned char* src,uint16_t* dst,int rows,int cols) {
    for (int c=0;c<cols;++c) for (int r=0;r<rows;++r) {
        unsigned b=bf(src+2*(r*cols+c));
        int e=int((b>>7)&255)-127+16+15;
        if (e<1 || e>30) throw std::runtime_error("Hyperloop: unexpected matrix exponent");
        dst[c*rows+r]=uint16_t((b&0x8000)|(e<<10)|((b&127)<<3));
    }
}

// Consume the old end in place. Each of the three streams gets its own RMS.
__global__ void normalize(float* end,const float* gain) {
    int t=threadIdx.x;
    end+=blockIdx.x*width;
    gain+=(blockIdx.x%3)*width;
    float x[width/256], sum=0;
#pragma unroll
    for (int j=0;j<width/256;++j) {
        x[j]=end[t+j*256];
        sum=fmaf(x[j],x[j],sum);
    }
    __shared__ float waves[4];
    sum=plane_detail::reduce_first(sum);
    if (!(t%64)) waves[t/64]=sum;
    __syncthreads();
    float inv=rsqrtf(((waves[0]+waves[1])+(waves[2]+waves[3]))/width+1e-5f);
#pragma unroll
    for (int j=0;j<width/256;++j) end[t+j*256]=(x[j]*inv)*gain[t+j*256];
}

using H4=_Float16 __attribute__((ext_vector_type(4)));
using F4=float __attribute__((ext_vector_type(4)));
// A wave owns one output or one fixed split of it. Neither the FMA order
// nor the reduction tree depends on the number of rows in this launch.
template<int Size>
__device__ __forceinline__ float dot(const float* x,const H4* w) {
    float acc=0;
#pragma unroll
    for (int i=0;i<Size/4;i+=64) {
        int j=i+threadIdx.x%64;
        F4 a=reinterpret_cast<const F4*>(x)[j];
        F4 b=__builtin_convertvector(w[j],F4);
#pragma unroll
        for (int k=0;k<4;++k) acc=fmaf(a[k],b[k],acc);
    }
    return plane_detail::reduce_first(acc);
}
__global__ void compress(const float* x,const H4* a,float* parts) {
    int col=blockIdx.x*4+threadIdx.x/64, split=blockIdx.y, row=blockIdx.z;
    float s=dot<chunk>(x+row*wide+split*chunk,a+(col*wide+split*chunk)/4);
    if (!(threadIdx.x%64)) parts[(row*pieces+split)*rank+col]=s;
}
__global__ void merge(const float* parts,float* low) {
    int i=blockIdx.x*rank+threadIdx.x;
    float sum=0;
#pragma unroll
    for (int p=0;p<pieces;++p) sum+=parts[(blockIdx.x*pieces+p)*rank+threadIdx.x];
    low[i]=sum*0x1p-16f;
}
__global__ void correct(const float* entry,float* end,const H4* b,const float* low,const float* gate) {
    int col=blockIdx.x*4+threadIdx.x/64, row=blockIdx.y, i=row*wide+col;
    float delta=dot<rank>(low+row*rank,b+col*(rank/4))*0x1p-16f;
    if (!(threadIdx.x%64)) end[i]=fmaf(gate[col],delta,entry[i]);
}
} // namespace nemo::hyperloop

namespace nemo {
struct Hyperloop {
    const float *scales, *gate, *gain;
    const hyperloop::H4 *a, *b;
    float *parts, *low;

    explicit Hyperloop(Layer& global) {
        using namespace hyperloop;
        const auto* data=nemo_loop_data+368; // builtin adapter validated by Tail
        auto upload=[&](const void* src,size_t size) {
            void* ptr=global.reserve(size);
            HIP_OK(hipMemcpy(ptr,src,size,hipMemcpyHostToDevice));
            return ptr;
        };
        gate=static_cast<float*>(upload(data,36960));
        scales=gate+wide;
        std::vector<float> norm(wide);
        for (int i=0;i<wide;++i) norm[i]=expand(data+9474144+2*i);
        gain=static_cast<float*>(upload(norm.data(),wide*sizeof(float)));
        std::vector<uint16_t> matrix(wide*rank);
        pack(data+36960,matrix.data(),wide,rank);
        a=static_cast<H4*>(upload(matrix.data(),matrix.size()*2));
        pack(data+4755552,matrix.data(),rank,wide);
        b=static_cast<H4*>(upload(matrix.data(),matrix.size()*2));
        parts=global.alloc(tile_rows*pieces*rank);
        low=global.alloc(tile_rows*rank);
    }
    // Distinct entry and end tiles; serialize all uses on the stage stream.
    void bridge(const float* entry,float* end,int n,hipStream_t stream) {
        using namespace hyperloop;
        if (!entry || !end || entry==end || n<1 || n>tile_rows)
            throw std::runtime_error("Hyperloop: invalid bridge tile");
        hyperloop::normalize<<<3*n,256,0,stream>>>(end,gain);
        hyperloop::compress<<<dim3(rank/4,pieces,n),256,0,stream>>>(end,a,parts);
        hyperloop::merge<<<n,rank,0,stream>>>(parts,low);
        hyperloop::correct<<<dim3(wide/4,n),256,0,stream>>>(entry,end,b,low,gate);
        HIP_OK(hipGetLastError());
    }
};
} // namespace nemo
