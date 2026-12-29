#pragma once
// D22 research C1 only. Fixed public DankAttn-Agent v1.0, b157f2b1...;
// no untrusted shapes/offsets. Caller checks the complete file before launch.
namespace dank {
inline bool enabled(){return std::getenv("NEMO_D22_DANK")!=nullptr;}
constexpr int ids[]={34,35,36,38,39,41,43,44}; // 44 = readout, not MTP
// Lane order is the same at each n, including the tail of a cancelled prefill.
template<bool Add,int Shift=0>
__global__ void dot(const float* w,const float* x,float* y,int k,int m){
    const int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    w+=row*k;x+=blockIdx.y*k;y+=blockIdx.y*m;
    float a=0;
    for(int i=lane;i<k;i+=32)a=fmaf(w[i],x[i],a);
    for(int d=16;d;d/=2)a+=__shfl_xor(a,d,64);
    if(!lane)y[row]=Add ? y[row]+(Shift ? ldexpf(a,Shift) : a) : a;
}
struct Op {
    int k=0,r=0;
    float *w=nullptr,*z=nullptr;
    void load(Layer& l,int idx,bool down=false){
        if(!enabled())return;
        if(flex::Writer::enabled() || flex::Writer::shared() || !std::getenv("NEMO_STATE_TEST") ||
           std::string_view(std::getenv("NEMO_STATE_TEST"))!="1")throw std::runtime_error("standalone C1 adapter only");
        constexpr size_t header=2608,bytes=11668016;
        size_t pos=header,start=0;
        for(int b:ids)for(int j=0;j<(b<=39?2:1);++j){
            int n=j?4096:width,rank=b==44?64:32;
            if(idx==b && down==bool(j)){start=pos;k=n;r=rank;}
            pos+=(n+width)*rank*sizeof(float);
        }
        if(!start)return;
        std::ifstream f(std::getenv("NEMO_D22_DANK"),std::ios::binary|std::ios::ate);
        std::vector<float> v(size_t(k+width)*r);size_t n=v.size()*sizeof(float);
        if(pos!=bytes || start+n>bytes || f.tellg()!=std::streamoff(bytes) ||
           !f.seekg(start).read(reinterpret_cast<char*>(v.data()),n) ||
           !std::all_of(v.begin(),v.end(),[](float t){return std::isfinite(t);}))throw std::runtime_error("D22 rank data");
        w=l.alloc(v.size());z=l.alloc(tile_rows*r);
        HIP_OK(hipMemcpy(w,v.data(),n,hipMemcpyHostToDevice));
    }
    void apply(const float* x,float* y,int n,hipStream_t s) const {
        if(!w)return;
        if(n<1||n>tile_rows)throw std::runtime_error("D22 rank extent");
        // B may update x in-place: only A uses the original row, before B.
        dot<false><<<dim3(r/8,n),256,0,s>>>(w,x,z,k,r);
        dot<true><<<dim3(width/8,n),256,0,s>>>(w+k*r,z,y,r,width);
        HIP_OK(hipGetLastError());
    }
    void proof(float* x,float* y,hipStream_t s) const {
        constexpr int n=16;
        std::vector<float> in(n*k),a(n*width),one(width);
        for(int t=0;t<n;t++)for(int j=0;j<k;j++)in[t*k+j]=float((17*j+13*t+7)%251-125)/128.f;
        HIP_OK(hipMemcpy(x,in.data(),4*n*k,hipMemcpyHostToDevice));
        for(int t=0;t<n;t++)HIP_OK(hipMemcpyAsync(y+t*width,x+t*k,width*4,hipMemcpyDeviceToDevice,s));
        apply(x,y,n,s);
        HIP_OK(hipStreamSynchronize(s));HIP_OK(hipMemcpy(a.data(),y,a.size()*4,hipMemcpyDeviceToHost));
        for(int t=0;t<n;t++){
            auto* p=x+t*k;
            apply(p,p,1,s);
            HIP_OK(hipStreamSynchronize(s));HIP_OK(hipMemcpy(one.data(),p,width*4,hipMemcpyDeviceToHost));
            if(std::memcmp(a.data()+t*width,one.data(),width*4))throw std::runtime_error("D22 rank parity");
        }
        std::cout.write(reinterpret_cast<const char*>(a.data()),a.size()*4);
    }
};
}
