#pragma once
// Inside nemo. All temporary buffers belong to the draft stream on GPU 0.
namespace project {
static_assert(width==channels);
__device__ float scale(const float* v,float* shared) {
    float ss=0;
    for (int i=threadIdx.x;i<width;i+=256) ss+=v[i]*v[i];
    for (int d=32;d;d>>=1) ss+=__shfl_down(ss,d,64);
    if (!(threadIdx.x%64)) shared[threadIdx.x/64]=ss;
    __syncthreads();
    return sqrtf((shared[0]+shared[1]+shared[2]+shared[3])/width);
}
__global__ void reenter(const float* r,const float* h,float* input) {
    __shared__ float sums[8];
    const float sr=scale(r,sums), sh=scale(h,sums+4);
    for (int i=threadIdx.x;i<width;i+=256) input[i]=r[i]*(sh/(sr+1e-6f));
}
// In collection mode, emit x,y1,y2,z. In inference, compute only x,y.
__global__ void features(const float* r,const float* h,const float* second,const float* teacher,
                         const float* weights,float* out) {
    __shared__ float sums[12];
    const float sr=scale(r,sums)+1e-6f;
    const float sh=(!second || teacher)?scale(h,sums+4)+1e-6f:1.f;
    const float ss=second?scale(second,sums+8)+1e-6f:1.f;
    for (int i=threadIdx.x;i<width;i+=256) {
        const float x=r[i]/sr;
        if (teacher) {
            out[i]=x; out[width+i]=h[i]/sh; out[2*width+i]=second[i]/ss;
            out[3*width+i]=(teacher[i]-r[i])/sr;
        } else {
            const float y=second?second[i]/ss:h[i]/sh;
            out[i]=r[i]+sr*(weights[i]*x+weights[width+i]*y+weights[2*width+i]);
        }
    }
}

struct Chain {
    Config config;
    std::unique_ptr<Collector> collect;
    float *second=nullptr,*weights=nullptr,*saved=nullptr,*rows=nullptr;
    explicit Chain(bool pipe):config(std::getenv("NEMO_PROJECT"),std::getenv("NEMO_PROJECT_PATH"),pipe) {}
    void init(Layer& l) {
        if (config.mode==Mode::Off) return;
        if (config.mode!=Mode::T1) second=l.alloc(width);
        if (config.mode==Mode::Collect) {
            collect=std::make_unique<Collector>();
            saved=l.alloc(2*width); rows=l.alloc(4*width);
        } else {
            weights=l.alloc(3*width);
            if (config.mode!=Mode::Null) {
                Weights host;
                config.load(host);
                HIP_OK(hipMemcpy(weights,host.data(),sizeof(host),hipMemcpyHostToDevice));
            }
        }
    }
    void apply(MTP& m,const float* h,const float* e,hipStream_t stream) {
        if (second) {
            reenter<<<1,256,0,stream>>>(m.r,h,m.x);
            m.project(m.x,e,second,stream);
        }
        if (collect) {
            HIP_OK(hipMemcpyAsync(saved,m.r,width*sizeof(float),hipMemcpyDeviceToDevice,stream));
            HIP_OK(hipMemcpyAsync(saved+width,h,width*sizeof(float),hipMemcpyDeviceToDevice,stream));
        } else {
            // Null pays for all kernels but routes the untouched r to attention.
            float* dst=config.mode==Mode::Null?m.x:m.r;
            features<<<1,256,0,stream>>>(m.r,h,second,nullptr,weights,dst);
        }
        HIP_OK(hipGetLastError());
    }
    void teach(Lookahead& draft,const float* previous,int id) {
        draft.prepare(previous,&id,1);
        auto& m=draft.mtp;
        m.project(draft.h,draft.e,m.r,draft.stream);
        features<<<1,256,0,draft.stream>>>(saved,saved+width,second,m.r,nullptr,rows);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(collect->rows.data(),rows,sizeof(collect->rows),hipMemcpyDeviceToHost,draft.stream));
        HIP_OK(hipStreamSynchronize(draft.stream));
    }
};
} // namespace project
