#pragma once
#include "block.hpp"

namespace nemo::engram {
static_assert(width==3072 && wide==9216);
constexpr int dim=6144, weights=width*dim;
static_assert(dim/32*sizeof(QBlock)==24*272);

// Pin the entire safetensors image (including tensor names, offsets, types,
// geometry and clean-room metadata) before interpreting any of its bytes.
extern "C" bool nemo_engram_adapter(const unsigned char*,size_t);
inline std::vector<unsigned char> read_v3(const std::string& root) {
    const auto path=root+"/adapter/nemochonk95b_engram_l1_graft_v3.safetensors";
    std::ifstream in(path,std::ios::binary);
    std::vector<unsigned char> data(75547568);
    if (!in.read(reinterpret_cast<char*>(data.data()),data.size()) || in.peek()!=EOF || in.bad())
        throw std::runtime_error("invalid or missing Engram V3 image: "+path);
    if (!nemo_engram_adapter(data.data(),data.size()))
        throw std::runtime_error("Engram V3 SHA256 mismatch: "+path);
    return data;
}

// All but one scaled BF16 are exactly normal FP16. Remove that one term
// from the matrix and restore in FP32 before rounding k (no half FTZ).
constexpr int fix_row=853, fix_col=4783;
constexpr float fix_weight=0x1.96p-17f;
inline void pack_v3(const unsigned char* src,uint16_t* out,bool key) {
    const int bias=(127-15-(key?19:15))<<7;
    for (int i=0;i<weights;++i) {
        unsigned b=src[2*i] | (unsigned(src[2*i+1])<<8);
        int mag=int(b&0x7fff)-bias;
        if (mag<128 || mag>=31*128) {
            if (!key || i!=fix_row*dim+fix_col || b!=unsigned((127-17-19)*128+75))
                throw std::runtime_error("unexpected Engram V3 weight range");
            out[i]=0;
        } else out[i]=uint16_t((b&0x8000)|(mag<<3));
    }
}

__device__ __forceinline__ float rounded(float v) {
    unsigned u=__float_as_uint(v);
    return __uint_as_float((u+0x7fffu+((u>>16)&1u))&0xffff0000u);
}

__device__ __forceinline__ float sum256(float x,float* tmp) {
    x=plane_detail::reduce_first(x);
    if (!(threadIdx.x%64)) tmp[threadIdx.x/64]=x;
    __syncthreads();
    return (tmp[0]+tmp[1])+(tmp[2]+tmp[3]);
}

// active[0] counts the packed list for w_val. All operations on a Graft
// (including scratch inspection) must be ordered on the stage stream.
__global__ void prepare(const QBlock* rows,const float* gain,float* e,int* active) {
    int t=threadIdx.x, r=blockIdx.x;
    if (!r && !t) active[0]=0;
    rows+=r*(dim/32);
    float a[dim/256], ss=0;
#pragma unroll
    for (int j=0;j<dim/256;++j) {
        int i=j*256+t;
        a[j]=__half2float(rows[i/32].d)*rows[i/32].q[i%32];
        ss=fmaf(a[j],a[j],ss);
    }
    __shared__ float tmp[4];
    float total=sum256(ss,tmp);
    if (!isfinite(total)) __builtin_trap();
    float inv=rsqrtf(total/dim+1e-5f);
#pragma unroll
    for (int j=0;j<dim/256;++j) {
        int i=j*256+t;
        e[r*dim+i]=rounded(a[j]*inv*gain[i]);
    }
}

// Wave64 register tile. A lane owns the same 24 groups of four adjacent
// features in every specialization; row compaction only changes addresses.
using FourH=_Float16 __attribute__((ext_vector_type(4)));
using FourF=float __attribute__((ext_vector_type(4)));
template<bool Value,int Rows,int Cols>
__global__ void project(const FourH* __restrict__ w,const FourF* __restrict__ x,
                        float* __restrict__ k,float* __restrict__ residual,
                        const float* gate,float gamma,float* delta,const int* active,int n) {
    int base=blockIdx.y*Rows, count=Value?active[0]:n;
    if (base>=count) return;
    int col=(blockIdx.x*4+threadIdx.x/64)*Cols;
    int row[Rows];
#pragma unroll
    for (int r=0;r<Rows;++r) {
        int p=base+r<count?base+r:base;
        row[r]=Value?active[1+p]:p;
    }
    float acc[Rows][Cols]={};
#pragma unroll 2
    for (int i=threadIdx.x%64;i<dim/4;i+=64) {
        FourF b[Cols];
#pragma unroll
        for (int c=0;c<Cols;++c) b[c]=__builtin_convertvector(w[(col+c)*(dim/4)+i],FourF);
#pragma unroll
        for (int r=0;r<Rows;++r) {
            FourF a=x[row[r]*(dim/4)+i];
#pragma unroll
            for (int c=0;c<Cols;++c) {
#pragma unroll
                for (int j=0;j<4;++j) acc[r][c]=fmaf(a[j],b[c][j],acc[r][c]);
            }
        }
    }
#pragma unroll
    for (int r=0;r<Rows;++r) {
#pragma unroll
        for (int c=0;c<Cols;++c) {
            float z=plane_detail::reduce_first(acc[r][c]);
            if (!(threadIdx.x%64) && base+r<count) {
                int p=row[r], j=col+c;
                if constexpr (Value) {
#pragma clang fp contract(off)
                    // Add exactly the FP32 delta exposed to the oracle.
                    float d=(gamma*gate[p])*rounded(z*0x1p-15f);
                    float& h=residual[p*wide+2*width+j];
                    h+=d;
                    if (!isfinite(h)) __builtin_trap();
                    delta[p*width+j]=d;
                } else {
                    if (j==fix_row) z=fmaf(x[p*(dim/4)+fix_col/4][fix_col%4],fix_weight,z);
                    k[p*width+j]=rounded(z*0x1p-19f);
                }
            }
        }
    }
}

__global__ void score(const float* residual,const float* k,const float* h_gain,const float* k_gain,
                      float bias,float* raw,float* gate,float* delta,int* active,unsigned long long* stats) {
    int t=threadIdx.x, r=blockIdx.x;
    float h[12], key[12], hh=0, kk=0;
#pragma unroll
    for (int j=0;j<12;++j) {
        int i=j*256+t;
        h[j]=residual[r*wide+2*width+i];
        key[j]=k[r*width+i];
        hh=fmaf(h[j],h[j],hh);
        kk=fmaf(key[j],key[j],kk);
    }
    __shared__ float tmp[3][4];
    hh=sum256(hh,tmp[0]);
    kk=sum256(kk,tmp[1]);
    if (!isfinite(hh) || !isfinite(kk)) __builtin_trap();
    float hi=rsqrtf(hh/width+1e-5f), ki=rsqrtf(kk/width+1e-5f), dot=0;
#pragma unroll
    for (int j=0;j<12;++j) {
        int i=j*256+t;
        dot=fmaf(h[j]*hi*h_gain[i],key[j]*ki*k_gain[i],dot);
    }
    float z=sum256(dot,tmp[2])/sqrtf(float(width))+bias;
    if (!isfinite(z)) __builtin_trap();
    // All-zero (invalid) input yields k=0 and sigmoid(bias)<tau with this pin.
    float g=logistic(z);
    if (!t) {
        raw[r]=g;
        gate[r]=g>=0.705f?g:0.f;
        if (!r) atomicAdd(stats,static_cast<unsigned long long>(gridDim.x));
        if (g>=0.705f) {
            active[1+atomicAdd(active,1)]=r;
            atomicAdd(stats+1,1ull);
        }
    }
    if (g<0.705f) {
#pragma unroll
        for (int j=0;j<12;++j) delta[r*width+j*256+t]=0;
    }
}

struct Graft {
    int capacity;
    float gamma,bias;
    const float* gains;
    const FourH *wk,*wv;
    float *e,*k,*raw,*gate,*delta;
    int* active;
    unsigned long long* counters;

    Graft(Layer& l,const std::string& root,int capacity,int owner=0):capacity(capacity) {
        int gpu;
        HIP_OK(hipGetDevice(&gpu));
        if (gpu!=owner || capacity<=0 || capacity>tile_rows) throw std::runtime_error("invalid Engram GPU or capacity");
        auto image=read_v3(root);
        const auto* data=image.data()+936;
        std::memcpy(&gamma,data,4);
        std::memcpy(&bias,data+4,4);
        auto* norms=l.reserve(49152);
        HIP_OK(hipMemcpy(norms,data+8,49152,hipMemcpyHostToDevice));
        gains=static_cast<const float*>(norms);
        std::vector<uint16_t> packed(weights);
        auto upload=[&](bool key) {
            pack_v3(data+(key?49160:37797896),packed.data(),key);
            auto* p=l.reserve(2*weights);
            HIP_OK(hipMemcpy(p,packed.data(),2*weights,hipMemcpyHostToDevice));
            return static_cast<const FourH*>(p);
        };
        wk=upload(true); wv=upload(false);
        // The entire graft runs between blocks 1 and 2, on the stage
        // stream. No projection or delta survives the next block.
        e=l.workspace(capacity*(dim+2*width));
        k=e+capacity*dim; delta=k+capacity*width;
        raw=l.alloc(capacity); gate=l.alloc(capacity);
        active=static_cast<int*>(l.reserve((capacity+1)*sizeof(int)));
        counters=static_cast<unsigned long long*>(l.reserve(2*sizeof(*counters)));
        HIP_OK(hipMemset(counters,0,2*sizeof(*counters)));
    }

    template<bool Value,int Rows,int Cols>
    void launch(float* residual,int n,hipStream_t stream) {
        dim3 grid(width/(4*Cols),(n+Rows-1)/Rows);
        project<Value,Rows,Cols><<<grid,256,0,stream>>>(Value?wv:wk,reinterpret_cast<const FourF*>(e),
            k,residual,gate,gamma,delta,active,n);
        HIP_OK(hipGetLastError());
    }
    void apply(float* residual,const unsigned char* device_rows,int n,hipStream_t stream) {
        if (!residual || !device_rows || n<=0 || n>capacity)
            throw std::runtime_error("invalid Engram graft batch");
        prepare<<<n,256,0,stream>>>(reinterpret_cast<const QBlock*>(device_rows),gains,e,active);
        HIP_OK(hipGetLastError());
        if (n==1) launch<false,1,1>(residual,n,stream);
        else launch<false,4,4>(residual,n,stream);
        score<<<n,256,0,stream>>>(residual,k,gains+dim,gains+dim+width,bias,raw,gate,delta,active,counters);
        HIP_OK(hipGetLastError());
        if (n==1) launch<true,1,1>(residual,n,stream);
        else launch<true,4,4>(residual,n,stream);
    }
    // Call after the stage fence. Includes speculative evaluations, not just commits.
    std::pair<uint64_t,uint64_t> stats() const {
        unsigned long long host[2];
        HIP_OK(hipMemcpy(host,counters,sizeof(host),hipMemcpyDeviceToHost));
        return {host[0],host[1]};
    }
};
} // namespace nemo::engram
