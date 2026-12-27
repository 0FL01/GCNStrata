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

    std::array<Seam,8> seams{};
    bool fused=false;

    Tail(Layer& global,const std::vector<std::unique_ptr<Block>>& blocks,float* r) {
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
        const char* mode=std::getenv("NEMO_D19_SEAM");
        if (!mode || std::string_view(mode)=="0") return;
        if (std::string_view(mode)!="1") throw std::runtime_error("invalid NEMO_D19_SEAM");
        // Stage owns one fixed residual buffer. Prepare in exactly the same
        // order as the adapter's eight triples, before any stream uses it.
        auto* tmp=static_cast<Seam*>(global.reserve(sizeof(Seam)*seams.size()));
        size_t sub=0;
        for (const auto& b:blocks) if (b->idx>=first) {
            for (const auto* m:{b->mixer.get(),b->ffn.get()}) if (m) {
                if (sub>=seams.size()) throw std::runtime_error("extra Lite seam");
                prepare_seam<<<1,64>>>(tmp+sub,r,m->write,m->retain,scales+3*sub);
                HIP_OK(hipGetLastError());
                ++sub;
            }
        }
        if (sub!=seams.size()) throw std::runtime_error("missing Lite seam");
        HIP_OK(hipMemcpy(seams.data(),tmp,sizeof(Seam)*sub,hipMemcpyDeviceToHost));
        fused=true;
    }
    void run(std::vector<std::unique_ptr<Block>>& blocks,float* r,int pos,int n,hipStream_t s,Fork* fork) {
        hyperloop::amplitude<<<3*n,256,0,s>>>(r,predictor,scores);
        hyperloop::inject<<<dim3(wide/256,n),256,0,s>>>(r,predictor,scores);
        // Each update still materializes all three streams before the next norm.
        int sub=0;
        for(int i=first-architecture::cuts[3];i<int(blocks.size());++i) {
            auto& b=*blocks[i];
            b.run(r,pos,n,s,n==1?fork:nullptr,nullptr,scales+3*sub,
                  fused && n==1 ? seams.data()+sub : nullptr);
            sub+=int(bool(b.mixer))+int(bool(b.ffn));
        }
        HIP_OK(hipGetLastError());
    }
};
} // namespace nemo
