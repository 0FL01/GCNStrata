#pragma once
#include "block.hpp"

extern "C" const unsigned char nemo_loop_data[];
extern "C" bool nemo_loop_adapter(const unsigned char*,size_t);

#include "hyperloop.hpp"
#include <fstream>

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

    using Blocks=std::vector<std::unique_ptr<Block>>;
    std::string mode;
    std::unique_ptr<Hyperloop> dual;
    float* entry;
    int start=0, remaining=0;
    std::ofstream pairs;
    void capture(const float* out,int pos,int n,hipStream_t stream) {
        if(!remaining || pos+n<=start) return;
        if(pos>start) throw std::runtime_error("tail capture gap");
        int take=std::min(n+pos-start,remaining);
        std::vector<float> rows(size_t(take)*wide*2);
        for(int i=0;i<2;++i)
            HIP_OK(hipMemcpyAsync(rows.data()+i*take*wide,(i?out:entry)+(start-pos)*wide,
                                  size_t(take)*wide*4,hipMemcpyDeviceToHost,stream));
        HIP_OK(hipStreamSynchronize(stream));
        for(int i=0;i<take;++i) for(int j:{i,i+take})
            pairs.write(reinterpret_cast<const char*>(rows.data()+j*wide),wide*4);
        start+=take;remaining-=take;
        if(!remaining) pairs.close();
        if(!pairs) throw std::runtime_error("tail capture failed");
    }
    Tail(Layer& global,Blocks& blocks) {
        if (!std::getenv("NEMO_STATE_TEST") || !std::getenv("NEMO_D17_TAIL"))
            throw std::runtime_error("tail diagnostic only");
        mode=std::getenv("NEMO_D17_TAIL");
        if(mode!="base" && mode!="scale" && mode!="lite" && mode!="inject" && mode!="dual" && mode!="student")
            throw std::runtime_error("wrong tail mode");
        // The pinned safetensors image precedes the raw [projection, direction, bias].
        // Only step_scale[8,3] is needed from the bridge (header + gate precede it).
        constexpr size_t bridge=9492944, count=2*wide+1;
        if(!nemo_loop_adapter(nemo_loop_data,bridge+count*sizeof(float)))
            throw std::runtime_error("Hyperloop Lite: adapter SHA256 mismatch");
        entry=global.alloc(tile_rows*wide);
        if(mode=="dual") {
            dual=std::make_unique<Hyperloop>(global);
            for(auto& b:blocks) if(b->idx>=first) {
                auto& l=b->l;
                if(b->gdp) {l.state(l.states.at(0).count); l.state(l.states.at(1).count);}
                if(b->dsa) {l.cache(l.caches.at(0).count); l.cache(l.caches.at(1).count);}
            }
        }
        scales=global.alloc(8*3);
        predictor=global.alloc(count);
        scores=global.alloc(3*tile_rows);
        HIP_OK(hipMemcpy(scales,nemo_loop_data+368+wide*sizeof(float),8*3*sizeof(float),hipMemcpyHostToDevice));
        if(mode=="student") {
            std::vector<float> w(count);
            auto file=std::getenv("NEMO_D17_STUDENT");
            std::ifstream in(file?file:"",std::ios::binary);
            if(!in.read(reinterpret_cast<char*>(w.data()),count*4) || in.peek()!=EOF || in.bad())
                throw std::runtime_error("invalid predictor");
            HIP_OK(hipMemcpy(predictor,w.data(),count*4,hipMemcpyHostToDevice));
        } else HIP_OK(hipMemcpy(predictor,nemo_loop_data+bridge,count*sizeof(float),hipMemcpyHostToDevice));
    }
    void pass(Blocks& blocks,float* r,int pos,int n,hipStream_t s,Fork* fork,bool second,bool scale) {
        // Unscaled one-row passes can reuse the ordinary D16 pending
        // contract. Never leave a deferred row across a bridge or capture.
        Pending pending;
        int sub=0;
        for(int i=first-architecture::cuts[3];i<int(blocks.size());++i) {
            auto& b=*blocks[i];
            if(dual) {
                int k=second?2:0;
                if(b.gdp) {b.gdp->history=b.l.states[k].ptr; b.gdp->matrix=b.l.states[k+1].ptr;}
                if(b.dsa) {b.dsa->cache=b.l.caches[k].ptr; b.dsa->index=b.l.caches[k+1].ptr;}
            }
            b.run(r,pos,n,s,n==1?fork:nullptr,n==1 && !scale?&pending:nullptr,scale?scales+3*sub:nullptr);
            sub+=int(bool(b.mixer))+int(bool(b.ffn));
        }
        flush(r,pending,s);
        HIP_OK(hipGetLastError());
    }
    void run(Blocks& blocks,float* r,int pos,int n,hipStream_t s,Fork* fork) {
        if(dual || mode=="base") {
            if(dual || remaining) HIP_OK(hipMemcpyAsync(entry,r,n*wide*4,hipMemcpyDeviceToDevice,s));
            pass(blocks,r,pos,n,s,fork,false,false);
            capture(r,pos,n,s);
            if(!dual) return;
            dual->bridge(entry,r,n,s);
        } else if(mode!="scale") {
            hyperloop::amplitude<<<3*n,256,0,s>>>(r,predictor,scores);
            hyperloop::inject<<<dim3(wide/256,n),256,0,s>>>(r,predictor,scores);
        }
        pass(blocks,r,pos,n,s,fork,true,mode!="inject");
    }
};
} // namespace nemo
