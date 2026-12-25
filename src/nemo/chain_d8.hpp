#pragma once
// Included inside nemo after hyperloop.hpp. D15 ablation: only step 1 on
// the existing GGUF MTP base, not the donor's full drafter or base delta.
namespace chain_d8 {
using hyperloop::H4;
constexpr int rank=256, waves=8, chunk=2*width/waves;
static_assert(chunk==768 && moe_detail::experts==512);

// Both pinned matrices fit normal half exactly after scaling by 2^14.
// Split each long A row across eight waves; no device-wide merge pass.
__global__ void down(const float* pair,const H4* a,float* low) {
    __shared__ float partial[waves];
    const int wave=threadIdx.x/64, row=blockIdx.x;
    float sum=hyperloop::dot<chunk>(pair+wave*chunk,a+(row*2*width+wave*chunk)/4);
    if (!(threadIdx.x%64)) partial[wave]=sum;
    __syncthreads();
    if (!threadIdx.x) {
        float value=0;
#pragma unroll
        for(int i=0;i<waves;++i) value+=partial[i];
        low[row]=value*0x1p-14f;
    }
}
__global__ void up(const float* low,const H4* b,float* residual) {
    const int row=blockIdx.x*4+threadIdx.x/64;
    float sum=hyperloop::dot<rank>(low,b+row*(rank/4));
    // Unit LoRA scale: the two powers of two only undo storage scaling.
    if (!(threadIdx.x%64)) residual[row]=fmaf(sum,0x1p-14f,residual[row]);
}

struct Step {
    const H4 *a,*b;
    const float *eg,*hg,*out,*bias;
    uint64_t calls=0;
    Step(Layer& l,const std::string& path,const char* digest) {
        std::ifstream in(path,std::ios::binary);
        std::vector<unsigned char> image(37917112);
        if (!in.read(reinterpret_cast<char*>(image.data()),image.size()) || in.peek()!=EOF || in.bad() ||
            !hyperloop::pinned(image.data(),image.size(),digest))
            throw std::runtime_error("NEMO_CHAIN_D8: missing or invalid adapter: "+path);
        // Offsets relative to the payload of these exact SHA-pinned images.
        const auto* data=image.data()+4536;
        auto matrix=[&](int offset,int count) {
            std::vector<uint16_t> halfs(count);
            for(int i=0;i<count;++i) {
                unsigned bits=hyperloop::bf(data+offset+2*i);
                int exp=int((bits>>7)&255)-127+14+15;
                if(exp<1 || exp>30) throw std::runtime_error("D8 matrix exponent");
                halfs[i]=uint16_t((bits&0x8000)|(exp<<10)|((bits&127)<<3));
            }
            auto* p=static_cast<H4*>(l.reserve(count*2));
            HIP_OK(hipMemcpy(p,halfs.data(),count*2,hipMemcpyHostToDevice));
            return p;
        };
        a=matrix(4753408,rank*2*width);
        b=matrix(7899136,width*rank);
        std::array<float,3*width+512> gains;
        for(int i=0;i<3*width;++i) gains[i]=hyperloop::expand(data+9472000+2*i);
        auto* delta=gains.data()+3*width;
        std::memcpy(delta,data+2048,512*sizeof(float));
        const auto* base=static_cast<const float*>(l.model.data(l.prefix+"ffn_exp_probs_b"));
        for(int i=0;i<512;++i) delta[i]+=base[i];
        auto* p=static_cast<float*>(l.reserve(sizeof(gains)));
        HIP_OK(hipMemcpy(p,gains.data(),sizeof(gains),hipMemcpyHostToDevice));
        eg=p; hg=p+width; out=p+2*width; bias=p+3*width;
    }
    void run(MTP& m,const float* h,const float* e,int pos,hipStream_t s,Fork* fork) {
        ++calls;
        mtp_detail::pair_norm<<<2,256,0,s>>>(e,h,eg,hg,m.cat);
        q8(m.proj,m.cat,m.r,2*width,width,s);
        // x is private to this stream and dead until the attention RMS.
        down<<<rank,64*waves,0,s>>>(m.cat,a,m.x);
        up<<<width/4,256,0,s>>>(m.x,b,m.r);
        MoE route=m.moe; // non-owning launch view; never rebind canonical bias
        route.bias=bias;
        m.finish(pos,true,s,fork,route,out);
    }
};
struct Banks {
    Step answer,think;
    Banks(Layer& l,const std::string& dir):
        answer(l,dir+"/m5_d8_step_adapters.safetensors",
            "\x69\xa8\x91\xf2\xf1\xd8\x5a\xbc\xf7\x4b\xe1\x17\x59\x30\x68\xb5"
            "\x30\xd4\x1d\x32\xd9\x8d\xf3\x85\x9e\x6e\x64\x9b\xaf\x99\x3e\xf8"),
        think(l,dir+"/m5_d8_think_step_adapters.safetensors",
            "\xa5\xf4\x13\x65\xe9\x7c\x05\xc9\xa1\xf4\x80\xf1\x42\xb1\xa2\xe4"
            "\xa6\x9b\xbf\x6b\xd8\x0c\x2c\x38\x89\xef\xfd\x2d\x1e\xa2\x82\x5b") {}
};
} // namespace chain_d8
