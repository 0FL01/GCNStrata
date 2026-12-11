// Single-device differential: serialize the four logical owners. No P2P or model state.
#include "qwen4_head_ep4_weights.hpp"
#include "qwen4_head_ep4_split.cuh"
#include "strata/kernels/qwen4_ep4_experts.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace {
namespace K=strata::kernels;
namespace S=K::qwen4_split32;
using Model=strata::core::head_ep4::Model;
using Profile=strata::core::Qwen4HeadEp4ExpertProfile;
constexpr int T=512,N=2048,Top=8,Slots=T*Top;
void need(bool ok,const std::string& why){if(!ok)throw std::runtime_error(why);}
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Device {
    cudaStream_t stream{};
    std::vector<void*> allocations;
    Device(){ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));}
    ~Device(){
        (void)cudaStreamSynchronize(stream);
        for(auto p:allocations)(void)cudaFree(p);
        (void)cudaStreamDestroy(stream);
    }
    template<class A>A* alloc(size_t n){void* p=nullptr;ck(cudaMalloc(&p,n*sizeof(A)));allocations.push_back(p);return static_cast<A*>(p);}
    template<class A>void copy(A* dst,const A* src,size_t n,cudaMemcpyKind kind){
        ck(cudaMemcpyAsync(dst,src,n*sizeof(A),kind,stream));ck(cudaStreamSynchronize(stream));
    }
    template<class A>void get(A* dst,const A* src,size_t n){copy(dst,src,n,cudaMemcpyDeviceToHost);}
    template<class A>void put(A* dst,const A* src,size_t n){copy(dst,src,n,cudaMemcpyHostToDevice);}
};
struct Fixture {
    std::vector<float> x=std::vector<float>(T*N),prob=std::vector<float>(Slots);
    std::array<int32_t,Slots> ids{};
    explicit Fixture(const std::string& file){
        if(file=="-"){
            uint32_t seed=906;
            for(float& v:x){seed=1664525u*seed+1013904223u;v=float(int(seed>>8)-8388608)/8388608.f;}
            // A hot expert in every row, rotating slots, all 256 experts, nonuniform weights.
            for(int t=0;t<T;++t)for(int j=0;j<Top;++j){const int k=(j+3*t)%Top;
                ids[t*Top+k]=j?1+(t*7+j-1)%255:0;prob[t*Top+k]=float(k+1)/36.f;}
        }else{
            std::ifstream in(file,std::ios::binary);
            auto read=[&](auto& a){need(bool(in.read(reinterpret_cast<char*>(a.data()),a.size()*sizeof(a[0]))),"short frozen fixture");};
            read(x);read(ids);read(prob);need(in.peek()==EOF,"trailing fixture bytes");
        }
        for(float v:x)need(std::isfinite(v),"nonfinite input");
        std::array<bool,256> seen{};
        for(int i=0;i<Slots;++i){need(unsigned(ids[i])<256&&std::isfinite(prob[i])&&prob[i]>=0,"invalid route fixture");
            for(int j=i-i%Top;j<i;++j)need(ids[j]!=ids[i],"duplicate route fixture");
            seen[ids[i]]=true;}
        const int covered=std::count(seen.begin(),seen.end(),true);
        need(file!="-"||covered==256,"synthetic coverage");
        std::printf("{\"kind\":\"fixture\",\"synthetic\":%s,\"experts\":%d}\n",file=="-"?"true":"false",covered);
    }
};
struct Image {
    std::vector<S::Q8> hidden=std::vector<S::Q8>(Slots*4);
    std::vector<float> parts=std::vector<float>(Slots*N),weighted=std::vector<float>(T*N);
};
struct Probe {
    Device d;
    const Fixture& f;
    float *x=d.alloc<float>(T*N),*p=d.alloc<float>(Slots),*out=d.alloc<float>(T*N);
    int32_t* ids=d.alloc<int32_t>(Slots);
    uint8_t* bank=d.alloc<uint8_t>(S::BankBytes);
    S::Scratch s{};
    K::Qwen4EP4ExpertScratch native{};
    std::vector<S::Q8> reference_h=std::vector<S::Q8>(Slots*16);
    std::vector<float> reference=std::vector<float>(Slots*N);
    std::array<Image,4> split;
    std::array<std::vector<float>,4> weighted;
    explicit Probe(const Fixture& frozen):f(frozen){
        d.put(x,f.x.data(),T*N);d.put(p,f.prob.data(),Slots);d.put(ids,f.ids.data(),Slots);
        const auto bytes=K::qwen4_ep4_expert_scratch_bytes(T);
        auto* arena=d.alloc<uint8_t>(bytes);
        need(K::qwen4_ep4_expert_bind(arena,bytes,T,native)&&S::scratch(arena,T,&s)<=bytes,"scratch bind");
    }
    void original(Model& m,int l,int r){
        const auto host=m.layer(l,r,true);const auto& b=host.blobs.back();
        need(!host.phase&&!host.split32&&b.data.size()==64*host.original.bytes&&b.bytes<=S::BankBytes,"native bank");
        d.put(bank,b.data.data(),b.bytes);weighted[r].resize(T*N);
        K::Qwen4EP4ExpertBank whole{bank,b.bytes,host.original,r};
        // Never switch the oracle to MMQ. Native grouped Q8_1 on frozen T8 windows.
        constexpr int entries=8*Top;
        std::vector<float> parts(entries*N);std::vector<S::Q8> h(entries*16);
        // iq_kernels.cu native_expert_grouped: three aligned [entries,512] f32 arrays, then grouped hq.
        constexpr size_t offset=3*entries*512*sizeof(float);
        need(offset+h.size()*sizeof(S::Q8)<=K::native_expert_scratch_bytes(entries,512),"native hq extent");
        const auto* hq=reinterpret_cast<const S::Q8*>(static_cast<uint8_t*>(native.native)+offset);
        for(int t=0;t<T;t+=8){std::string e;
            ck(cudaMemsetAsync(native.parts,0xff,parts.size()*sizeof(float),d.stream));
            ck(cudaMemsetAsync(out,0xff,8*N*sizeof(float),d.stream));
            need(K::qwen4_ep4_experts(whole,native,x+t*N,ids+t*Top,p+t*Top,out,8,nullptr,d.stream,e),e);
            K::Qwen4EP4ExpertPlan plan{};d.get(&plan,native.plan,1);
            need(!plan.counts[2]&&unsigned(plan.counts[1])<=entries,"native plan");
            d.get(parts.data(),native.parts,parts.size());d.get(h.data(),hq,h.size());d.get(weighted[r].data()+t*N,out,8*N);
            bool seen[entries]{};
            for(int j=0;j<plan.counts[1];++j){const int slot=plan.dst[j];
                need(unsigned(slot)<entries&&!seen[slot]&&plan.token[j]==slot/Top,"native scatter");seen[slot]=true;
                std::copy_n(h.data()+j*16,16,reference_h.data()+(t*Top+slot)*16);}
            for(int j=0;j<entries;++j){const int at=t*Top+j;
                need(seen[j]==(f.ids[at]%4==r),"native ownership");
                if(seen[j])std::copy_n(parts.data()+j*N,N,reference.data()+at*N);}
        }
    }
    void produce(int t,int n,int expected){
        ck(cudaMemsetAsync(s.status,0xff,sizeof(int32_t),d.stream));
        ck(cudaMemsetAsync(s.parts,0xff,n*Top*N*sizeof(float),d.stream));
        ck(cudaMemsetAsync(s.hidden,0xff,n*Top*4*sizeof(S::Q8),d.stream));
        ck(cudaMemsetAsync(out,0xff,n*N*sizeof(float),d.stream));
        ck(S::produce(bank,s,x+t*N,ids+t*Top,p+t*Top,out,n,d.stream));
        int32_t status=-1;d.get(&status,s.status,1);need(status==expected,"Split32 route status T="+std::to_string(n));
    }
    template<class A>void exact(const char* stage,const A* actual,const A* expected,int count,int t,int n,int r){
        for(int i=0;i<count;++i)if(std::memcmp(actual+i,expected+i,sizeof(A))){
            std::fprintf(stderr,"crossover %s rank=%d first=%d T=%d index=%d\n",stage,r,t,n,i);
            throw std::runtime_error("Split32 crossover differs from T512");}
    }
    void candidate(Model& m,int l,int r){
        const auto host=m.layer(l,r,true);const auto& b=host.blobs.back();
        need(host.split32&&b.data.size()==S::BankBytes,"Split32 bank");d.put(bank,b.data.data(),b.bytes);
        auto& a=split[r];produce(0,T,0);
        d.get(a.hidden.data(),s.hidden,a.hidden.size());d.get(a.parts.data(),s.parts,a.parts.size());d.get(a.weighted.data(),out,a.weighted.size());
        std::vector<S::Q8> h(9*Top*4);std::vector<float> parts(9*Top*N),w(9*N);
        auto check=[&](int t,int n){produce(t,n,0);
            d.get(h.data(),s.hidden,n*Top*4);d.get(parts.data(),s.parts,n*Top*N);d.get(w.data(),out,n*N);
            exact("hidden",h.data(),a.hidden.data()+t*Top*4,n*Top*4,t,n,r);
            exact("parts",parts.data(),a.parts.data()+t*Top*N,n*Top*N,t,n,r);
            exact("weighted",w.data(),a.weighted.data()+t*N,n*N,t,n,r);};
        for(int t=0;t<T;t+=8)check(t,8);
        for(int n:{1,2,3,9}){check(0,n);check(T-n,n);}
        if(r==2)for(int n:{8,9,T}){
            for(int at:{0,n*Top-1})for(int bad:{-1,256,f.ids[at^1]}){
                d.put(ids+at,&bad,1);produce(0,n,1);d.put(ids+at,&f.ids[at],1);
                // Omitted bulk slots have poisoned parts. Neither path may consume them.
                d.get(w.data(),out+(at/Top)*N,N);
                for(int j=0;j<N;++j)need(std::isfinite(w[j]),"invalid route leaked poisoned parts");
            }
            check(0,std::min(n,9));
        }
        std::printf("{\"kind\":\"crossover\",\"rank\":%d,\"exact\":true,\"invalid_cases\":%d}\n",r,r==2?18:0);
    }
    bool compare(){
        size_t symbols=0,scales=0;
        for(int i=0;i<Slots;++i)for(int g=0;g<16;++g){const auto& a=reference_h[i*16+g];const auto& b=split[g/4].hidden[i*4+g%4];
            scales+=std::memcmp(&a.ds,&b.ds,2)!=0;
            for(int j=0;j<32;++j)symbols+=a.qs[j]!=b.qs[j];}
        std::printf("{\"kind\":\"native_hidden\",\"scale_diffs\":%zu,\"symbol_diffs\":%zu}\n",scales,symbols);
        bool pass=true;
        for(bool down:{true,false}){
            double err=0,energy=0,peak=0,worst=0;int index=0;
            const int rows=down?Slots:T;
            for(int row=0;row<rows;++row){double re=0,rr=0;
                for(int j=0;j<N;++j){int i=row*N+j;
                    auto value=[&](int r){return down?split[r].parts[i]:split[r].weighted[i];};
                    const float got=(value(0)+value(1))+(value(2)+value(3));
                    const float ref=down?reference[i]:(weighted[0][i]+weighted[1][i])+(weighted[2][i]+weighted[3][i]);
                    need(std::isfinite(got)&&std::isfinite(ref),"nonfinite differential");
                    const double delta=double(got)-ref;re+=delta*delta;rr+=double(ref)*ref;
                    if(std::abs(delta)>peak){peak=std::abs(delta);index=i;}}
                err+=re;energy+=rr;worst=std::max(worst,std::sqrt(re/std::max(rr,1e-30)));}
            need(energy>0,"flat reference");const double rel=std::sqrt(err/energy);
            std::printf("{\"kind\":\"native_%s\",\"rel_l2\":%.10g,\"worst_row_rel_l2\":%.10g,\"max_abs\":%.10g,\"max_row\":%d,\"max_col\":%d}\n",
                        down?"down":"weighted",rel,worst,peak,index/N,index%N);
            pass&=rel<=1e-3&&worst<=0.02;
        }
        return pass&&symbols<=Slots*512/10000&&scales<=Slots*16/10000;
    }
};
}
int main(int argc,char** argv){try{
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc==2&&std::string(argv[1])=="--fixture-check"){Fixture f("-");return 0;}
    need(argc>=5,"usage: qwen4_head_ep4_split_compare PACK LAYER FIXTURE_OR_DASH GGUF...");
    size_t end=0;const int l=std::stoi(argv[2],&end);need(!argv[2][end]&&l>=0&&l<40,"layer");
    std::printf("{\"kind\":\"split_compare\",\"layer\":%d,\"native_width\":8,\"bulk_width\":512}\n",l);
    Fixture f(argv[3]);
    const std::vector<std::string> files(argv+4,argv+argc);
    Model original(argv[1],files,Profile::Original),candidate(argv[1],files,Profile::OriginalSplit32);
    need(candidate.layer(l,0,false).split32,"not a Split32 layer");
    ck(cudaSetDevice(0));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,0));
    need(!std::strncmp(prop.gcnArchName,"gfx906",6)&&prop.warpSize==64,"requires gfx906 wave64");
    K::native_mmvq_set_multi_exact(true);Probe probe(f);
    for(int r=0;r<4;++r){probe.original(original,l,r);probe.candidate(candidate,l,r);}
    need(probe.compare(),"native differential outside screening bounds");
    std::printf("{\"kind\":\"complete\",\"layer\":%d,\"screen\":true,\"exchange_tested\":false}\n",l);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"split_compare: %s\n",e.what());return 1;}}
