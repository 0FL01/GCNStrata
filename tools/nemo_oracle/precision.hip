// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/precision.hip -o precision
// ./precision [H5.gguf overlay.bf16 [trace-dir]]
// Optional trace-dir/<GGUF key>.f32: 256 contiguous input vectors per matrix,
// no header. Otherwise use H5 embedding slices (real data, NOT layer traces).
#include "../../src/nemo/memory.hpp"
#include <set>

namespace {
using nemo::check;
namespace p = nemo::precision;
using Shape = std::pair<int,int>;
using std::vector;
using std::string;

void require(bool ok, const string& why) {
    if (!ok) throw std::runtime_error(why);
}
template<class T, class U> T bits(U x) {
    static_assert(sizeof(T)==sizeof(U));
    T y;
    std::memcpy(&y,&x,sizeof(y));
    return y;
}
float bf(uint16_t u) { return bits<float>(uint32_t(u)<<16); }
float half_value(uint16_t u) { return float(bits<_Float16>(u)); }

template<class T> auto device(size_t count, const T* src=nullptr) {
    T* ptr=nullptr;
    HIP_OK(hipMalloc(&ptr,count*sizeof(T)));
    if (src) HIP_OK(hipMemcpy(ptr,src,count*sizeof(T),hipMemcpyHostToDevice));
    return std::unique_ptr<T,decltype(&hipFree)>(ptr,&hipFree);
}
template<class T> vector<T> readback(const T* ptr, size_t count) {
    vector<T> v(count);
    HIP_OK(hipMemcpy(v.data(),ptr,count*sizeof(T),hipMemcpyDeviceToHost));
    return v;
}

// Exercise both halves of DOT2 with raw weight bits and independently packed
// activation bits. Runtime operands prevent folding away the instruction.
__global__ void denorm(const unsigned* data, float* dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned u=data[i];
    float a=__uint_as_float(data[2048+i]);
    auto one=p::halves(data[4096]);
    dst[2*i]=__builtin_amdgcn_fdot2(p::halves(u),one,0.f,false);
    dst[2*i+1]=__builtin_amdgcn_fdot2(one,p::halves(p::pack_half2(0.f,a)),0.f,false);
}
void test_denorm() {
    vector<unsigned> data(4097);
    data.back()=0x3c003c00;
    for (int i=0;i<2048;++i) {
        data[i]=(i&1023) | ((i>>10)<<15);
        data[2048+i]=bits<unsigned>(half_value(data[i]));
    }
    auto src=device(data.size(),data.data());
    auto dst=device<float>(4096);
    denorm<<<8,256>>>(src.get(),dst.get());
    HIP_OK(hipGetLastError());
    auto v=readback(dst.get(),4096);
    for (int i=0;i<4096;++i)
        require(v[i]==half_value(data[i/2]),"FTZ/DOT2 mismatch at "+std::to_string(i));
    std::puts("DOT2 signed subnormals: both operands OK");
}

__global__ void fused(p::Matrix w, const float* x, float* y, int out) {
    p::fused_3072(w,x+blockIdx.y*3072,y+blockIdx.y*out,out,blockIdx.x*16);
}

struct Error {
    double ss=0, ref=0, peak=0;
    void add(double y, double z) {
        double d=y-z;
        ss+=d*d; ref+=z*z; peak=std::max(peak,std::abs(d));
    }
    double relative() const { return std::sqrt(ss/std::max(ref,1e-100)); }
};

// Separate the errors due to input packing, accumulation and their combination.
// Neither the BF16 decode nor the activation rounding uses the runtime converter.
void reference(const vector<uint16_t>& raw, const vector<float>& x, const vector<float>& y,
               int in, int out, int n, const string& key, const float* dx) {
    const int count=std::min(n,8);
    auto enc=p::encode(dx,in,count,nullptr);
    auto packed=readback(reinterpret_cast<const uint16_t*>(enc.act),count*in);
    auto inv=readback(enc.inv_x,count);
    Error quant, accum, total, fma, conditional_fma;
    vector<float> q(in);
    for (int t=0;t<count;++t) {
        const float* a=x.data()+t*in;
        float m=0;
        for (int i=0;i<in;++i) m=std::max(m,std::abs(a[i]));
        int s=m ? std::clamp(14-std::ilogb(m),-126,126) : 0;
        require(inv[t]==(m ? std::ldexp(1.f,-s) : 0.f),key+" activation scale");
        for (int i=0;i<in;++i) {
            _Float16 h=_Float16(std::ldexp(a[i],s));
            if (bits<uint16_t>(h)!=packed[t*in+i]) throw std::runtime_error(key+" activation RNE");
            q[i]=std::ldexp(float(h),-s);
        }
        int rows=std::min(out,17);
        for (int j=0;j<rows;++j) {
            int r=j*(out-1)/(rows-1);
            double exact=0, rounded=0, l1=0;
            float fp=0, fpq=0;
            for (int i=0;i<in;++i) {
                float w=bf(raw[r*in+i]);
                exact+=double(w)*a[i];
                rounded+=double(w)*q[i];
                l1+=std::abs(double(w)*q[i]);
                fp=std::fma(w,a[i],fp);
                fpq=std::fma(w,q[i],fpq);
            }
            float got=y[t*out+r];
            // Conservative two roundings per DOT2 plus five butterfly adds.
            double bound=(in/32+6)*std::numeric_limits<float>::epsilon()*l1;
            require(std::abs(got-rounded)<=bound,key+" conditional FP64 bound row="+std::to_string(r));
            conditional_fma.add(got,fpq);
            quant.add(rounded,exact); accum.add(got,rounded); total.add(got,exact); fma.add(fp,exact);
        }
    }
    std::printf("%s %dx%d n=%d relL2 quant=%.4g dot2_cond=%.4g total=%.4g fma32=%.4g dot2_vs_fma32_cond=%.4g max_abs=%.4g\n",
                key.c_str(),in,out,n,quant.relative(),accum.relative(),total.relative(),fma.relative(),conditional_fma.relative(),total.peak);
}

constexpr int tokens=nemo::tile_rows+1;
vector<float> inputs(int in, int n, nemo::Model* model, const string& key, const char* traces) {
    vector<float> x(in*n);
    if (traces) {
        std::ifstream f(string(traces)+"/"+key+".f32",std::ios::binary);
        require(bool(f.read(reinterpret_cast<char*>(x.data()),x.size()*4)),key+" short trace");
    } else if (model) {
        auto* src=static_cast<const unsigned char*>(model->data("token_embd.weight"));
        for (int t=0;t<n;++t) for (int i=0;i<in;i+=32) {
            auto* b=src+34*((17+t*97)*96+i/32);
            uint16_t h;
            std::memcpy(&h,b,2);
            for (int j=0;j<32;++j) x[t*in+i+j]=half_value(h)*int8_t(b[2+j]);
        }
    } else {
        std::mt19937 rng(in);
        for (int t=1;t<n;++t) for (int i=0;i<in;++i)
            x[t*in+i]=std::ldexp(float(int(rng()%2000001)-1000000),t%31-35);
        // Largest value in final cell; include FP16 subnormal and tie cases.
        x[2*in-1]=1.f;
        x[in]=0x1p-38f; x[in+1]=-0x1p-39f; x[in+2]=0x1.8p-38f;
    }
    for (float v:x) if (!std::isfinite(v)) throw std::runtime_error(key+" nonfinite input");
    return x;
}

int exercise(const string& key, Shape shape, const vector<uint16_t>& raw, const vector<float>& x) {
    const auto [in,out]=shape;
    int n=int(x.size())/in;
    auto c=p::convert_bf16(raw.data(),raw.size()*2,in,out,key);
    vector<int> exceptions;
    for (int r=0;r<out;++r) {
        for (int i=r*in;i<(r+1)*in;++i) {
            auto h=c.fp16[i];
            if (bits<unsigned>(half_value(h)*c.inv_scales[r])!=bits<unsigned>(bf(raw[i])))
                throw std::runtime_error(key+" inexact BF16 roundtrip index="+std::to_string(i));
            if ((h&32767) && (h&32767)<1024) exceptions.push_back(i);
        }
    }
    auto dw=device(c.fp16.size(),c.fp16.data());
    auto ds=device(c.inv_scales.size(),c.inv_scales.data());
    p::Matrix w{reinterpret_cast<const p::Words*>(dw.get()),ds.get()};
    auto dx=device(x.size(),x.data());
    auto dy=device<float>(n*out);
    for (int i:exceptions) {
        vector<float> unit(in);
        unit[i%in]=1;
        auto du=device(unit.size(),unit.data());
        p::project(w,du.get(),dy.get(),in,out,1,nullptr);
        float got=readback(dy.get()+i/in,1)[0];
        std::printf("%s subnormal row=%d col=%d half=%04x onehot=%a\n",key.c_str(),i/in,i%in,unsigned(c.fp16[i]),got);
        require(got==bf(raw[i]),key+" subnormal onehot");
    }
    HIP_OK(hipMemset(dy.get(),255,n*out*4));
    for (int t=0;t<n;++t) p::project(w,dx.get()+t*in,dy.get()+t*out,in,out,1,nullptr);
    auto y=readback(dy.get(),n*out);
    for (float v:y) if (!std::isfinite(v)) throw std::runtime_error(key+" nonfinite GEMV");
    auto compare=[&](int count, const char* path) {
        auto other=readback(dy.get(),count*out);
        for (int i=0;i<count*out;++i) if (bits<unsigned>(other[i])!=bits<unsigned>(y[i]))
            throw std::runtime_error(key+" "+path+" n="+std::to_string(count)+" index="+std::to_string(i));
    };
    if (in==3072) {
        HIP_OK(hipMemset(dy.get(),255,n*out*4));
        fused<<<dim3((out+15)/16,n),512>>>(w,dx.get(),dy.get(),out);
        HIP_OK(hipGetLastError());
        compare(n,"fused");
    }
    for (int count:{2,3,8,15,16,17,32,33,tokens}) if (count<=n) {
        HIP_OK(hipMemset(dy.get(),255,count*out*4));
        p::project(w,dx.get(),dy.get(),in,out,count,nullptr);
        compare(count,"batch");
    }
    reference(raw,x,y,in,out,n,key,dx.get());
    return int(exceptions.size());
}

std::map<string,Shape> inventory() {
    using namespace nemo::architecture;
    std::map<string,Shape> keys;
    int b=0;
    for (auto block:graph.blocks) {
        string prefix="blk."+std::to_string(b++)+".";
        auto add=[&](const char* name,int in,int out) { keys[prefix+name+".weight"]={in,out}; };
        if (block.mixer==Mixer::GDP) {
            add("gdp_decay",3072,24); add("gdp_beta",3072,72);
        } else if (block.mixer==Mixer::DSA) {
            add("attn_q",3072,4096); add("attn_k",3072,256); add("attn_v",3072,256);
            add("attn_output",4096,3072); add("idx_wq_b",3072,512);
            add("idx_wk",3072,128); add("idx_weights",3072,4);
        }
        if (block.moe) { add("moe_down_proj",3072,768); add("moe_up_proj",768,3072); }
    }
    require(keys.size()==176,"projection inventory");
    return keys;
}
} // namespace

int main(int argc,char** argv) try {
    require(argc==1 || argc==3 || argc==4,"usage: precision [H5.gguf overlay [trace-dir]]");
    test_denorm();
    auto keys=inventory();
    std::set<Shape> seen;
    std::unique_ptr<nemo::Model> model;
    std::ifstream overlay;
    if (argc>1) {
        model=std::make_unique<nemo::Model>(argv[1]);
        overlay.open(argv[2],std::ios::binary|std::ios::ate);
        size_t bytes=32+size_t(2)*3072*262144*2; // output + token_embd sort after blk.*
        for (auto& [key,shape]:keys) {
            auto& dims=model->shape(key);
            require(dims.size()==2 && dims[0]==unsigned(shape.first) && dims[1]==unsigned(shape.second),key+" H5 dimensions");
            bytes+=size_t(shape.first)*shape.second*2;
        }
        require(overlay.tellg()==std::streamoff(bytes),"overlay extent");
        overlay.seekg(32);
    }
    int sub=0, matrices=0;
    for (auto& [key,shape]:keys) {
        bool first=seen.insert(shape).second;
        if (!model && !first) continue;
        auto [in,out]=shape;
        vector<uint16_t> raw(in*out);
        if (model) {
            require(bool(overlay.read(reinterpret_cast<char*>(raw.data()),raw.size()*2)),key+" overlay read");
        } else {
            std::mt19937 rng(out);
            for (auto& u:raw) u=uint16_t((rng()&0x807f)|((114+rng()%14)<<7));
            raw[0]=0x3f80; raw[1]=0x8000;
            // Relative exponents -30,-31,-32 become -15,-16,-17.
            raw[2]=0x30ff; raw[3]=0xb07f; raw[4]=0x2fff;
        }
        auto x=inputs(in,argc==4 ? 256 : first ? tokens : 3,model.get(),key,argc==4 ? argv[3] : nullptr);
        sub+=exercise(key,shape,raw,x);
        ++matrices;
    }
    require(sub==(model ? 3 : 3*matrices),"unexpected subnormal count: "+std::to_string(sub));
    std::printf("PASS source=%s matrices=%d shapes=%zu subnormals=%d\n",
                argc==4 ? "trace" : model ? "embedding" : "synthetic",matrices,seen.size(),sub);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"precision: %s\n",e.what());
    return 1;
}
