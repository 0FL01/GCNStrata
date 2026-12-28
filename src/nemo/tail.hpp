#pragma once
#include "block.hpp"

extern "C" const unsigned char nemo_loop_data[];
extern "C" bool nemo_loop_adapter(const unsigned char*,size_t);

namespace nemo::hyperloop {
// Tiny calibration adapter: predict the signed full-loop response amplitude
// directly from entry. No second history; read all of x before correcting it.
__global__ void amplitude(const float* x,const float* w,float* out) {
    int t=threadIdx.x;
    x+=blockIdx.x*width; w+=(blockIdx.x%3)*width;
    float ss=0, dot=0;
#pragma unroll
    for(int i=t;i<width;i+=256) {
        float a=x[i];
        ss=fmaf(a,a,ss);
        dot=fmaf(a,w[i],dot);
    }
    ss=plane_detail::reduce_first(ss);
    dot=plane_detail::reduce_first(dot);
    __shared__ float a[4], b[4];
    if(!(t&63)) { a[t>>6]=ss; b[t>>6]=dot; }
    __syncthreads();
    if(!t) out[blockIdx.x]=(b[0]+b[1]+b[2]+b[3])*rsqrtf((a[0]+a[1]+a[2]+a[3])/width+1e-5f);
}
__global__ void inject(float* x,const float* w,const float* a) {
    const int j=blockIdx.x*256+threadIdx.x, i=blockIdx.y*wide+j;
    a+=3*blockIdx.y;
    const float score=w[2*wide]+a[0]+a[1]+a[2];
    x[i]=fmaf(score,w[wide+j],x[i]);
}
} // namespace nemo::hyperloop

namespace nemo {
struct Tail {
    static constexpr int first=38;
    static_assert(architecture::pattern.substr(64)=="*EMEM-M-" && architecture::cuts[3]<=first);
    static_assert(width==3072 && wide==9216);
    float *scales, *predictor, *scores;

    explicit Tail(Layer& global) {
        // The pinned safetensors image precedes the raw [projection, direction, bias].
        // Only step_scale[8,3] is needed from the bridge (header + gate precede it).
        constexpr size_t bridge=9492944, count=2*wide+1;
        if(!nemo_loop_adapter(nemo_loop_data,bridge+count*sizeof(float)))
            throw std::runtime_error("Hyperloop Lite: adapter SHA256 mismatch");
        scales=global.alloc(8*3);
        predictor=global.alloc(count);
        scores=global.alloc(3*tile_rows);
        HIP_OK(hipMemcpy(scales,nemo_loop_data+368+wide*sizeof(float),8*3*sizeof(float),hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(predictor,nemo_loop_data+bridge,count*sizeof(float),hipMemcpyHostToDevice));
    }
    // Same launches as run(), one block per call: the tail is six of the seven
    // blocks of the last visit, on a GPU with a draft and another visit.
    void open(float* r,int n,hipStream_t s) {
        hyperloop::amplitude<<<3*n,256,0,s>>>(r,predictor,scores);
        hyperloop::inject<<<dim3(wide/256,n),256,0,s>>>(r,predictor,scores);
        HIP_OK(hipGetLastError());
    }
    // Explicit scaled residual before each subsequent norm, even on single rows.
    void one(std::vector<std::unique_ptr<Block>>& blocks,int i,float* r,int pos,int n,hipStream_t s,Fork* fork) {
        int sub=0;
        for(int j=first-blocks.front()->idx;j<i;++j) {
            const auto& b=*blocks[j];
            sub+=int(bool(b.mixer))+int(bool(b.ffn));
        }
        blocks[i]->run(r,pos,n,s,fork,nullptr,scales+3*sub);
        HIP_OK(hipGetLastError());
    }
    void run(std::vector<std::unique_ptr<Block>>& blocks,float* r,int pos,int n,hipStream_t s,Fork* fork) {
        open(r,n,s);
        for(int i=first-blocks.front()->idx;i<int(blocks.size());++i) one(blocks,i,r,pos,n,s,fork);
    }
};
} // namespace nemo
