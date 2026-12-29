#pragma once
// Inside nemo. State-test-only D22 donor experiment. Never merge delta into
// the MC Q8 codes: use the same normalized x for a second exact G32 project.
namespace flex {
__global__ void sum(const float* delta,float* y,float inverse) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    y[i]+=delta[i]*inverse;
}
struct Writer {
    int in=0;
    float inverse=0x1p-20f;
    void* weight=nullptr;
    float* tmp=nullptr;
    static constexpr int out=3072;
    static constexpr size_t extent=337575936;
    static bool enabled(){return std::getenv("NEMO_D22_FLEX")!=nullptr;}
    static bool shared(){return std::getenv("NEMO_D22_SHARED")!=nullptr;}
    void load_shared(Layer& l) {
        if(!shared() || l.prefix=="mtp.")return;
        if(!enabled())throw std::runtime_error("shared delta requires mixer and latent");
        constexpr size_t row=size_t(out)*128*34;
        size_t offset=0;int index=0;
        for(auto b:architecture::graph.blocks) {
            if(l.prefix=="blk."+std::to_string(index++)+"." && b.moe) {
                in=4096;inverse=0x1p-25f;
                install(l,std::getenv("NEMO_D22_SHARED"),offset,28*row);
                return;
            }
            if(b.moe)offset+=row;
        }
        throw std::runtime_error("unexpected shared delta layer");
    }
    void load(Layer& l,bool latent=false) {
        if(!enabled() || l.prefix=="mtp.")return;
        auto test=std::getenv("NEMO_STATE_TEST");
        if(!test || std::string_view(test)!="1")throw std::runtime_error("lab-only D22 delta");
        // Fixed layout of index ef79ddb8: WO then latent up per non-dense
        // target block in execution order. No untrusted offsets or scales.
        size_t off=0,base=0; int index=0;
        for(auto b:architecture::graph.blocks) {
            bool here=l.prefix=="blk."+std::to_string(index++)+".";
            if(b.mixer==architecture::Mixer::Dense)continue;
            int k=b.mixer==architecture::Mixer::GDP?1536:4096;
            if(here && !latent){in=k;base=off;}
            off+=size_t(out)*(k/32)*34;
            if(b.moe){
                if(here && latent){in=768;base=off;}
                off+=size_t(out)*24*34;
            }
        }
        if(off!=extent)throw std::runtime_error("D22 delta coverage");
        install(l,std::getenv("NEMO_D22_FLEX"),base,extent);
    }
    void install(Layer& l,const char* path,size_t base,size_t off) {
        size_t n=size_t(out)*(in/32)*34;
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        std::vector<unsigned char> data(n);
        if(!n || base+n>off || f.tellg()!=std::streamoff(extent) ||
           !f.seekg(base).read(reinterpret_cast<char*>(data.data()),n))throw std::runtime_error("bad D22 delta");
        auto packed=q8i::convert(data.data(),n,in,out);
        weight=l.reserve(n);
        HIP_OK(hipMemcpy(weight,packed.data(),n,hipMemcpyHostToDevice));
        tmp=l.alloc(tile_rows*out);
    }
    void apply(const float* x,float* y,int n,hipStream_t s,hipEvent_t done=nullptr) const {
        if(!weight)return;
        if(n<1 || n>tile_rows)throw std::runtime_error("D22 delta size");
        q8i::project(weight,x,tmp,in,out,n,s);
        if(done)publish_kernel(sum,n*out/256,256,s,done,static_cast<const float*>(tmp),y,inverse);
        else sum<<<n*out/256,256,0,s>>>(tmp,y,inverse);
        HIP_OK(hipGetLastError());
    }
    // Synthetic identity of all singleton and panel outputs. No user rows.
    void proof(float* x,float* y,hipStream_t s) const {
        if(!weight)throw std::runtime_error("disabled D22 writer");
        constexpr int rows=16;
        std::vector<float> input(rows*in),a(rows*out),b(out);
        for(int t=0;t<rows;++t)for(int k=0;k<in;++k){
            int j=k%32,g=k/32;
            input[t*in+k]=j==((g+t)&31)?127.f:float((19*g+13*j+7*t)%253-126);
        }
        HIP_OK(hipMemcpy(x,input.data(),input.size()*4,hipMemcpyHostToDevice));
        HIP_OK(hipMemsetAsync(y,0,a.size()*4,s));apply(x,y,rows,s);
        HIP_OK(hipStreamSynchronize(s));HIP_OK(hipMemcpy(a.data(),y,a.size()*4,hipMemcpyDeviceToHost));
        for(int t=0;t<rows;++t){
            HIP_OK(hipMemsetAsync(y,0,b.size()*4,s));apply(x+t*in,y,1,s);
            HIP_OK(hipStreamSynchronize(s));HIP_OK(hipMemcpy(b.data(),y,b.size()*4,hipMemcpyDeviceToHost));
            if(std::memcmp(a.data()+t*out,b.data(),b.size()*4))throw std::runtime_error("D22 singleton drift");
        }
        std::cout.write(reinterpret_cast<const char*>(a.data()),a.size()*4);
    }
};
}
