#pragma once
#include "block.hpp"

namespace nemo::hyperloop {
constexpr int rank=256, pieces=12, chunk=wide/pieces;
static_assert(width==3072 && wide==9216 && chunk==768);

// The offsets below apply only to this exact safetensors image. Hash the
// bytes we consume, not a second read of the path. No link-time dependency.
inline bool pinned(const void* bytes,size_t n,const char* expected) {
    using Hash=unsigned char* (*)(const unsigned char*,size_t,unsigned char*);
    void* lib=dlopen("libcrypto.so.3",RTLD_LOCAL|RTLD_NOW);
    if (!lib) throw std::runtime_error("Hyperloop requires libcrypto.so.3");
    auto sha=reinterpret_cast<Hash>(dlsym(lib,"SHA256"));
    unsigned char digest[32];
    bool ok=sha && sha(static_cast<const unsigned char*>(bytes),n,digest);
    dlclose(lib);
    return ok && !std::memcmp(digest,expected,32);
}

inline std::vector<unsigned char> load(const char* path) {
    constexpr char header[]=
        R"({"gate":{"dtype":"F32","shape":[3,3072],"data_offsets":[0,36864]},)"
        R"("step_scale":{"dtype":"F32","shape":[8,3],"data_offsets":[36864,36960]},)"
        R"("A":{"dtype":"BF16","shape":[9216,256],"data_offsets":[36960,4755552]},)"
        R"("B":{"dtype":"BF16","shape":[256,9216],"data_offsets":[4755552,9474144]},)"
        R"("w_norm":{"dtype":"BF16","shape":[3,3072],"data_offsets":[9474144,9492576]}}  )";
    constexpr uint64_t len=sizeof(header)-1;
    static_assert(len==360);
    std::ifstream in(path?path:"",std::ios::binary);
    std::vector<unsigned char> file(9492944);
    if (!in.read(reinterpret_cast<char*>(file.data()),file.size()) || in.peek()!=EOF || in.bad() ||
        std::memcmp(file.data(),&len,8) || std::memcmp(file.data()+8,header,len))
        throw std::runtime_error("Hyperloop: missing or invalid bridge image");
    if (!pinned(file.data(),file.size(),"\x68\xbb\x3a\xf1\x15\xf2\x67\xb5\xb5\x2b\x15\xa6\x57\x57\xab\xd4"
                                   "\xde\x91\x80\x6c\x0d\x54\xa1\x35\x1b\x19\x2a\x0b\xe2\x65\xef\x12"))
        throw std::runtime_error("Hyperloop: bridge SHA256 mismatch");
    return file;
}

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

    Hyperloop(Layer& global,const char* path) {
        using namespace hyperloop;
        auto file=load(path);
        const auto* data=file.data()+368;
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
