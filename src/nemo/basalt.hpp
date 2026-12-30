#pragma once
// Isolated quality graph. W2-E R4 #4231 on H5; lab verifies 6c6acfee…
// before starting the process. Physical file order, source_a layer mapping.
namespace basalt {
inline bool enabled(){return std::getenv("NEMO_D22_BASALT")!=nullptr;}
struct Pair {int idx; std::string_view name; int offset,k,m,r; double alpha;};
inline constexpr Pair pairs[]={
// Native block, tensor stem, absolute A byte offset, in, out, rank, alpha; FILE order
{31,"gdp_out",10272,1536,3072,8,8.0},
{32,"gdp_out",84000,1536,3072,8,8.0},
{33,"gdp_out",157728,1536,3072,8,8.0},
{34,"moe_down_proj",231456,3072,768,8,8.0},
{34,"moe_up_proj",292896,768,3072,16,8.0},
{34,"ffn_up_shexp",415776,3072,4096,8,8.0},
{34,"ffn_down_shexp",530464,4096,3072,8,8.0},
{34,"attn_k",645152,3072,256,8,4.0},
{34,"attn_output",698400,4096,3072,8,8.0},
{34,"attn_q",813088,3072,4096,8,8.0},
{34,"attn_v",927776,3072,256,8,8.0},
{35,"moe_down_proj",981024,3072,768,8,8.0},
{35,"moe_up_proj",1042464,768,3072,16,8.0},
{35,"ffn_up_shexp",1165344,3072,4096,8,8.0},
{35,"ffn_down_shexp",1280032,4096,3072,8,8.0},
{35,"gdp_out",1394720,1536,3072,8,8.0},
{36,"moe_down_proj",1468448,3072,768,8,8.0},
{36,"moe_up_proj",1529888,768,3072,16,8.0},
{36,"ffn_up_shexp",1652768,3072,4096,8,8.0},
{36,"ffn_down_shexp",1767456,4096,3072,8,8.0},
{36,"gdp_out",1882144,1536,3072,8,8.0},
{37,"gdp_out",1955872,1536,3072,8,8.0},
{38,"moe_down_proj",2029600,3072,768,8,8.0},
{38,"moe_up_proj",2091040,768,3072,16,8.0},
{38,"ffn_up_shexp",2213920,3072,4096,8,8.0},
{38,"ffn_down_shexp",2328608,4096,3072,8,8.0},
{38,"attn_k",2443296,3072,256,8,4.0},
{38,"attn_output",2496544,4096,3072,8,8.0},
{38,"attn_q",2611232,3072,4096,8,8.0},
{38,"attn_v",2725920,3072,256,8,8.0},
{39,"moe_down_proj",2779168,3072,768,8,8.0},
{39,"moe_up_proj",2840608,768,3072,16,8.0},
{39,"ffn_up_shexp",2963488,3072,4096,8,8.0},
{39,"ffn_down_shexp",3078176,4096,3072,8,8.0},
{39,"gdp_out",3192864,1536,3072,8,8.0},
{41,"ffn_up",3266592,3072,12288,8,6.0},
{41,"ffn_down",3512352,12288,3072,8,6.0},
{40,"gdp_out",3758112,1536,3072,8,8.0},
{43,"ffn_down",3831840,12288,3072,8,4.0},
{42,"gdp_out",4077600,1536,3072,8,8.0},
};
static_assert([]{
    int off=10272;
    for(auto p:pairs){
        if(p.offset!=off || (p.r!=8 && p.r!=16) || p.k>12288 || p.m>12288 || p.m%8)return false;
        off+=2*p.r*(p.k+p.m);
    }
    return std::size(pairs)==40 && off==4151328;
}());
struct Op {
    float *w=nullptr,*z=nullptr;
    int k=0,m=0,r=0;
    void load(Layer& l,Pair p){
        if(w)throw std::runtime_error("duplicate W2-E site");
        k=p.k;m=p.m;r=p.r;
        std::ifstream f(std::getenv("NEMO_D22_BASALT"),std::ios::binary|std::ios::ate);
        std::vector<uint16_t> u((k+m)*r);
        if(f.tellg()!=std::streamoff(4151328) || !f.seekg(p.offset).read(reinterpret_cast<char*>(u.data()),2*u.size()))
            throw std::runtime_error("bad W2-E file");
        const double scale=p.alpha/std::sqrt(double(r));
        std::vector<float> v(u.size());
        for(size_t i=0;i<u.size();++i){
            uint32_t bits=uint32_t(u[i])<<16;
            std::memcpy(&v[i],&bits,4);
            if(i>=size_t(r*k))v[i]=float(double(v[i])*scale);
            if(!std::isfinite(v[i]))throw std::runtime_error("bad W2-E weight");
        }
        w=l.alloc(v.size());z=l.alloc(tile_rows*r);
        HIP_OK(hipMemcpy(w,v.data(),4*v.size(),hipMemcpyHostToDevice));
    }
    void apply(const float* x,float* y,int n,hipStream_t s) const {
        if(!w)return;
        if(n<1||n>tile_rows)throw std::runtime_error("W2-E extent");
        // A span is scoped to the current issuing thread. Do not mask R22,
        // which tests every coefficient with no tokens or live model state.
        const auto* mask=bread::SpanMask::current;
        if(mask && mask->count!=n) throw std::logic_error("W2-E phase extent");
        for(int i=0,end;i<n;i=end){
            end=n;
            if(mask){
                for(end=i+1;end<n && mask->active[end]==mask->active[i];++end){}
                if(!mask->active[i])continue;
            }
            dank::dot<false><<<dim3(r/8,end-i),256,0,s>>>(w,x+i*k,z,k,r);
            dank::dot<true><<<dim3(m/8,end-i),256,0,s>>>(w+r*k,z,y+i*m,r,m);
        }
        HIP_OK(hipGetLastError());
    }
    void proof(float* x,float* y,hipStream_t s) const {
        if(!w)throw std::runtime_error("missing W2-E");
        bread::verify_rows(*this,k,m,x,y,s);
    }
};
}
