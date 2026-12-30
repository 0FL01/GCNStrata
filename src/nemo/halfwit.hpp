#pragma once
// Isolated C1 research graph: commonsensei WSP v5, B3 885bee7e... .
// One shared Down only, scale=1, no routed or MTP module intervention.
namespace wit {
inline bool enabled() { return std::getenv("NEMO_D22_WIT")!=nullptr; }
constexpr int blocks[]={26,27,29,30,31,32,34,35,36,38,39};
// One wave per 512 outputs. Repeat the scalar reduction to avoid a second
// dispatch. Use the same ordered low 32 lanes for every batched/single row.
__global__ void apply_one(const float* w,const float* x,float* y) {
    const int t=threadIdx.x, row=blockIdx.y;
    x+=4096*row; y+=3072*row;
    float a=0;
    #pragma unroll 16
    for(int j=0;j<128;j++) {
        const int i=32*j+(t&31);
        a=fmaf(w[i],x[i],a);
    }
    for(int d=16;d;d/=2)a+=__shfl_xor(a,d,64);
    const float z=__shfl(a,0,64);
    #pragma unroll
    for(int j=0;j<8;++j){
        const int i=512*blockIdx.x+64*j+t;
        // Explicitly round the product before addition, as in the CPU oracle.
        float delta;
        asm("v_mul_f32 %0, %1, %2" : "=v"(delta) : "v"(w[4096+i]), "v"(z));
        y[i]+=delta;
    }
}
struct Op {
    float* w=nullptr;
    void load(Layer& l,int idx){
        if(!enabled())return;
        auto state=std::getenv("NEMO_STATE_TEST");
        if(!state || std::string_view(state)!="1" || bread::enabled() || dank::enabled() ||
           flex::Writer::enabled() || flex::Writer::shared())throw std::runtime_error("WSP requires isolated C1");
        for(int i=0;i<11;++i)if(blocks[i]==idx){
            // Fixed PEFT payload starts at a non-4-aligned byte offset.
            std::ifstream f(std::getenv("NEMO_D22_WIT"),std::ios::binary|std::ios::ate);
            uint16_t u[4096+3072]; float v[4096+3072];
            if(f.tellg()!=std::streamoff(161154) || !f.seekg(3458+i*sizeof u).read(reinterpret_cast<char*>(u),sizeof u))
                throw std::runtime_error("invalid WSP extent");
            for(int j=0;j<7168;++j){
                uint32_t bits=uint32_t(u[j])<<16;
                std::memcpy(&v[j],&bits,4);
                if(!std::isfinite(v[j]))throw std::runtime_error("nonfinite WSP");
            }
            w=l.alloc(7168);
            HIP_OK(hipMemcpy(w,v,sizeof v,hipMemcpyHostToDevice));
            return;
        }
    }
    void apply(const float* x,float* y,int n,hipStream_t s) const {
        if(!w)return;
        // W22 has no SpanMask: it verifies all coefficients, not exposure.
        const auto* mask=bread::SpanMask::current;
        if(mask && mask->count!=n) throw std::logic_error("WSP phase extent");
        for(int i=0,j;i<n;i=j) {
            j=n;
            if(mask){
                for(j=i+1;j<n && mask->active[i]==mask->active[j];j++){}
                if(!mask->active[i])continue;
            }
            apply_one<<<dim3(6,j-i),64,0,s>>>(w,x+i*4096,y+i*3072);
        }
        HIP_OK(hipGetLastError());
    }
    void proof(float* x,float* y,hipStream_t s) const {
        constexpr int n=16;
        std::vector<float> in(n*4096),base(n*3072),a(n*3072),one(3072);
        for(auto* u:{&in,&base})for(int t=0;t<n;t++){
            int cols=int(u->size())/n;
            for(int j=0;j<cols;j++)(*u)[t*cols+j]=float((17*j+13*t+7)%251-125)/128.f;
        }
        HIP_OK(hipMemcpy(x,in.data(),4*n*4096,hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(y,base.data(),4*n*3072,hipMemcpyHostToDevice));
        apply(x,y,n,s);
        HIP_OK(hipStreamSynchronize(s));HIP_OK(hipMemcpy(a.data(),y,a.size()*4,hipMemcpyDeviceToHost));
        for(int t=0;t<n;t++){
            HIP_OK(hipMemcpy(y,base.data()+t*3072,3072*4,hipMemcpyHostToDevice));
            apply(x+t*4096,y,1,s);
            HIP_OK(hipStreamSynchronize(s));HIP_OK(hipMemcpy(one.data(),y,3072*4,hipMemcpyDeviceToHost));
            if(std::memcmp(a.data()+t*3072,one.data(),3072*4))throw std::runtime_error("WSP parity");
        }
        std::cout.write(reinterpret_cast<const char*>(a.data()),a.size()*4);
    }
};
}
