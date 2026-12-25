// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude tools/nemo_oracle/hyperloop.hip -ldl -o loop-test
// loop-test MODEL.gguf loop_bridge.safetensors (GPU 3; GGUF only for Layer ownership)
#include "../../src/nemo/hyperloop.hpp"

namespace {
using namespace nemo;
// Independent row-major double reference from original, unscaled BF16 bytes.
void reference(const unsigned char* data,const float* entry,const float* x,double* out) {
    auto weight=[](const unsigned char* p) {
        uint32_t bits=0;
        std::memcpy(reinterpret_cast<unsigned char*>(&bits)+2,p,2);
        float value;
        std::memcpy(&value,&bits,4);
        return double(value);
    };
    double low[256]={};
    for (int base=0;base<wide;base+=width) {
        double ss=0;
        for (int i=base;i<base+width;++i) ss+=double(x[i])*x[i];
        double rms=std::sqrt(ss/width+1e-5);
        for (int i=base;i<base+width;++i) {
            double v=x[i]/rms*weight(data+9474144+i*2);
            for (int k=0;k<256;++k) low[k]+=v*weight(data+36960+2*(i*256+k));
        }
    }
    std::fill_n(out,wide,0.);
    for (int k=0;k<256;++k) for (int i=0;i<wide;++i)
        out[i]+=low[k]*weight(data+4755552+2*(k*wide+i));
    for (int i=0;i<wide;++i) {
        float gate;
        std::memcpy(&gate,data+4*i,4);
        out[i]=entry[i]+gate*out[i];
    }
}
void run(const char* gguf,const char* path) {
    HIP_OK(hipSetDevice(3));
    Model model(gguf);
    Layer global(model,"",tile_rows);
    Hyperloop loop(global,path);
    auto file=hyperloop::load(path);
    const auto* data=file.data()+368;
    float scales[24];
    HIP_OK(hipMemcpy(scales,loop.scales,sizeof scales,hipMemcpyDeviceToHost));
    if (std::memcmp(data+36864,scales,sizeof scales)) throw std::runtime_error("step scales");
    constexpr int n=7, size=n*wide, bytes=size*sizeof(float);
    std::vector<float> entry(size), x(size), batch(size), single(size);
    std::mt19937 rng(37);
    std::uniform_real_distribution<float> uniform(-1,1);
    constexpr float amplitude[]={0.f,0.0007f,0.25f,80.f};
    for (int i=0;i<size;++i) {
        entry[i]=i/wide%2 ? uniform(rng) : 0.f;
        x[i]=uniform(rng)*amplitude[(i/width)%4];
    }
    float *e=global.alloc(size), *r=global.alloc(size);
    HIP_OK(hipMemcpy(e,entry.data(),bytes,hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(r,x.data(),bytes,hipMemcpyHostToDevice));
    loop.bridge(e,r,n,nullptr);
    HIP_OK(hipMemcpy(batch.data(),r,bytes,hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(r,x.data(),bytes,hipMemcpyHostToDevice));
    for (int j=0;j<size;j+=wide) loop.bridge(e+j,r+j,1,nullptr);
    HIP_OK(hipMemcpy(single.data(),r,bytes,hipMemcpyDeviceToHost));
    if (std::memcmp(batch.data(),single.data(),bytes)) throw std::runtime_error("partition mismatch");
    for (int j=0;j<size;j+=wide) {
        double ref[wide], signal=0, error=0;
        reference(data,entry.data()+j,x.data()+j,ref);
        for (int i=0;i<wide;++i) {
            double d=batch[j+i]-ref[i];
            signal+=ref[i]*ref[i];
            error+=d*d;
        }
        double rel=std::sqrt(error/signal);
        std::cout<<"row="<<j/wide<<" relative_l2="<<rel<<'\n';
        if (!(rel<1e-5)) throw std::runtime_error("CPU reference mismatch");
    }
}
} // namespace
int main(int argc,char** argv) try {
    if (argc!=3) throw std::runtime_error("expected MODEL.gguf loop_bridge.safetensors");
    run(argv[1],argv[2]);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
