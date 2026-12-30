#pragma once
// Research only. Fixed rsLoRA file 80c157a3...; the pinned payload contains
// adjacent A,B pairs in lexicographic layer order, not execution order.
namespace bread {
inline bool enabled(){return std::getenv("NEMO_D22_BREAD")!=nullptr;}
// C1 research only. Partition the actual token IDs, never the number of
// rows in a call. A launch scope is local to the submitting worker. GPU
// code consumes only offsets, never a pointer back into that worker.
inline int focused() {
    static const int mode=[] {
        const auto* name=std::getenv("NEMO_D22_FOCUS");
        if(!name)return 0;
        if(enabled() && !std::getenv("NEMO_D22_SECTION")) {
            // Keep the entire prompt, tool payloads and short decisions on
            // D21. Only ordinary rows of an already long thought may enter
            // the full v5 graph. Prefix decisions follow the committed IDs.
            if(std::string_view(name)=="after256")return 3;
            if(std::string_view(name)=="commit")return 5;
            if(std::string_view(name)=="dispatch")return 6;
            if(std::string_view(name)=="inside")return 1;
            if(std::string_view(name)=="outside")return 2;
            // All DSA writes; shared FFN only outside THINK. Distinct from
            // Outside: do not switch the attention basis at reasoning edges.
            if(std::string_view(name)=="continuous")return 4;
        }
        if(!enabled() && (std::getenv("NEMO_D22_WIT") || std::getenv("NEMO_D22_BASALT")) &&
           !std::getenv("NEMO_D22_SECTION") &&
           std::string_view(name)=="after256")return 3;
        throw std::runtime_error("invalid D22 phase");
    }();
    return mode;
}
// Derived entirely from the ID prefix. 1 = opening, 2..257 count
// ordinary thought positions. 258 latches; no separate mutable flag.
// A Helix epoch contains ordinary IDs only, so it may supply >258.
// READY survives a close and ordinary commentary, but not a fresh
// opener. ON survives subsequent calls until EOS. Positive sentinels
// are spaced by more than Helix can add in a 500K ordinary-ID epoch.
constexpr int ready=1<<20, on=1<<22;
inline int next(const ThinkTokens& controls,int parent,int id){
    if(focused()==6){
        if(id==2)return 0;
        if(parent>=on)return on;
        if(id==controls.open)return 1;
        if(id==controls.tools)return parent>=258 ? on : 0;
        if(id==controls.close)return parent>=258 ? ready : 0;
        if(parent>=ready)return ready;
        return parent ? std::min(258,parent+int(id>=1000)) : 0;
    }
    if(focused()!=5)return controls.age(parent,id);
    if(parent>=258)return 258;
    if(id==controls.open)return 1;
    return controls.active(parent!=0,id) ? parent+int(id>=1000) : 0;
}
struct SpanMask {
    static inline thread_local const SpanMask* current=nullptr;
    const SpanMask* prev=nullptr;
    int count;
    bool active[tile_rows];
    SpanMask(int& age,const ThinkTokens& controls,const int* ids,int n) : count(n) {
        if(!focused())return;
        if(n<1 || n>tile_rows)throw std::logic_error("D22 focus extent");
        for(int i=0;i<n;++i){
            age=next(controls,age,ids[i]);
            if(focused()==6){active[i]=age>=on;continue;}
            if(focused()==5){active[i]=age>=258;continue;}
            // The marker is age 1. Leave the first 256 payload rows and
            // non-text controls unchanged. Never change sampling or force exit.
            active[i]=focused()==3 ? age>257 && ids[i]>=1000 : (age!=0)==(focused()==1);
        }
        prev=current;current=this;
    }
    ~SpanMask(){if(focused())current=prev;}
};
inline bool live(bool attention=false){
    return !SpanMask::current || (attention && focused()==4) || SpanMask::current->active[0];
}
enum Key { K,O,Q,V,Up,Down };
struct Pair { int idx,k,m;Key key; size_t off; };
inline const std::vector<Pair>& table(){
    static const auto pairs=[] {
        std::vector<Pair> v;
        int idx=0,hf=0;
        std::array<std::string,44> key;
        for(auto b:architecture::graph.blocks){
            key[idx]=std::to_string(hf);
            if(b.mixer==architecture::Mixer::DSA) {
                v.push_back({idx,width,256,K});v.push_back({idx,4096,width,O});
                v.push_back({idx,width,4096,Q});v.push_back({idx,width,256,V});
            }
            if(b.moe){v.push_back({idx,width,4096,Up});v.push_back({idx,4096,width,Down});}
            ++idx;hf+=1+int(b.moe);
        }
        std::sort(v.begin(),v.end(),[&](auto a,auto b){
            return a.idx==b.idx ? a.key<b.key : key[a.idx]<key[b.idx];
        });
        size_t off=22608;
        for(auto& p:v){p.off=off;off+=64*(p.k+p.m)*sizeof(float);}
        if(off!=145774672 || v.size()!=88)throw std::runtime_error("invalid D22 packing");
        return v;
    }();
    return pairs;
}
// A has just 64 output rows. One wave per two rows, rather than
// pinning eight rows to one CU; keep several input stripes in flight.
// Preserve all lane FMA and reduction order for the 16-row B22 witness.
template<int K>
__global__ void squeeze(const float* __restrict__ w,const float* __restrict__ x,float* __restrict__ z){
    const int row=blockIdx.x*2+threadIdx.x/32,lane=threadIdx.x%32;
    const float* p=w+row*K+lane;
    const float* v=x+lane;
    float a=0;
    #pragma unroll 16
    for(int j=0;j<K/32;++j)a=fmaf(p[j*32],v[j*32],a);
    for(int d=16;d;d/=2)a+=__shfl_xor(a,d,64);
    if(!lane)z[row]=a;
}

// The second contraction has exactly two products per lane. Its inputs
// are written by squeeze, never from a previous token or another op.
template<class Finish=q8i::Plain>
__global__ void expand(const float* __restrict__ w,const float* __restrict__ z,float* y){
    const int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    const float* p=w+row*64+lane;
    float a=fmaf(p[32],z[lane+32],fmaf(p[0],z[lane],0.f));
    for(int d=16;d;d/=2)a+=__shfl_xor(a,d,64);
    if(!lane)y[row]=Finish::out(y[row]+ldexpf(a,4));
}
// Single dispatch, disjoint outputs. A and the Q8 base consume the same
// immutable row. No ordering between CTAs; expand is the joining launch.
template<int K>
__global__ void __launch_bounds__(256) joint(const q8i::I* base, const float* x,
                                              float* y, int m, const float* w, float* z) {
    if (blockIdx.x >= 8) {
        q8i::prefetch_rows<K,4,K/32>(blockIdx.x-8,base,reinterpret_cast<const q8i::F*>(x),y,m);
        return;
    }
    const int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    w+=row*K*32+lane;
    x+=lane;
    float a=0;
    #pragma unroll 16
    for(int j=0;j<K;j++) a=fmaf(w[j*32],x[j*32],a);
    a=q8i::leader_sum<true>(a);
    if (!lane) z[row]=a;
}
template<class Adapter>
void verify_rows(const Adapter& op,int k,int m,float* x,float* y,hipStream_t s) {
    constexpr int n=16;
    std::vector<float> in(n*k),base(n*m),a(n*m),one(m);
    for(auto* u:{&in,&base})for(int t=0;t<n;t++){
        int cols=int(u->size())/n;
        for(int j=0;j<cols;j++)(*u)[t*cols+j]=float((17*j+13*t+7)%251-125)/128.f;
    }
    HIP_OK(hipMemcpy(x,in.data(),4*n*k,hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(y,base.data(),4*n*m,hipMemcpyHostToDevice));
    op.apply(x,y,n,s);
    HIP_OK(hipStreamSynchronize(s));HIP_OK(hipMemcpy(a.data(),y,a.size()*4,hipMemcpyDeviceToHost));
    for(int t=0;t<n;t++){
        HIP_OK(hipMemcpy(y,base.data()+t*m,m*4,hipMemcpyHostToDevice));
        op.apply(x+t*k,y,1,s);
        HIP_OK(hipStreamSynchronize(s));HIP_OK(hipMemcpy(one.data(),y,m*4,hipMemcpyDeviceToHost));
        if(std::memcmp(a.data()+t*m,one.data(),m*4))throw std::runtime_error("D22 pair parity");
    }
    std::cout.write(reinterpret_cast<const char*>(a.data()),a.size()*4);
}
struct Op {
    float *w=nullptr,*z=nullptr;
    bool skipped=false,attention=false;
    int k=0,m=0;
    void load(Layer& l,int idx,Key key){
        if(!enabled())return;
        auto test=std::getenv("NEMO_STATE_TEST");
        if(!test || std::string_view(test)!="1" || dank::enabled() || flex::Writer::enabled() || flex::Writer::shared())
            throw std::runtime_error("D22 rsLoRA: isolated process required");
        for(auto p:table())if(p.idx==idx && p.key==key){
            k=p.k;m=p.m;attention=key<Up;
            // Whole families only. In particular W1 and W2 are either both
            // present or both absent. Probe output for a bypass is the identity.
            if (const char* mask=std::getenv("NEMO_D22_SECTION")) {
                const std::string_view mode(mask);
                if (mode=="early" || mode=="late")
                    skipped=(mode=="late")!=(idx>=architecture::cuts[2]);
                else if (mode=="attn" || mode=="shared")
                    skipped=(mode=="shared")!=(key>=Up);
                else throw std::runtime_error("invalid D22 section");
                if(skipped)return;
            }
            std::ifstream f(std::getenv("NEMO_D22_BREAD"),std::ios::binary|std::ios::ate);
            std::vector<float> v(64*(k+m));
            if(f.tellg()!=std::streamoff(145774672) || !f.seekg(p.off).read(reinterpret_cast<char*>(v.data()),4*v.size()) ||
               !std::all_of(v.begin(),v.end(),[](float t){return std::isfinite(t);}))throw std::runtime_error("invalid D22 weights");
            w=l.alloc(v.size());z=l.alloc(tile_rows*64);
            HIP_OK(hipMemcpy(w,v.data(),4*v.size(),hipMemcpyHostToDevice));
            return;
        }
        throw std::runtime_error("missing D22 pair");
    }
    void apply(const float* x,float* y,int n,hipStream_t s) const {
        if(!w)return;
        if (auto* mask=SpanMask::current; mask && !(attention && focused()==4)) {
            if(n!=mask->count)throw std::logic_error("D22 mask extent");
            for(int i=0,j;i<n;i=j) {
                for(j=i+1;j<n && mask->active[i]==mask->active[j];j++){}
                if(mask->active[i])rows(x+i*k,y+i*m,j-i,s);
            }
        } else rows(x,y,n,s);
    }
    void rows(const float* x,float* y,int n,hipStream_t s) const {
        if(!w)return;
        if(n<1||n>tile_rows)throw std::runtime_error("bad D22 extent");
        if(n==1){
            if(k==3072)squeeze<3072><<<32,64,0,s>>>(w,x,z);
            else if(k==4096)squeeze<4096><<<32,64,0,s>>>(w,x,z);
            else throw std::runtime_error("unexpected Bread input width");
            expand<><<<m/8,256,0,s>>>(w+64*k,z,y);
            HIP_OK(hipGetLastError());
            return;
        }
        dank::dot<false><<<dim3(8,n),256,0,s>>>(w,x,z,k,64);
        dank::dot<true,4><<<dim3(m/8,n),256,0,s>>>(w+64*k,z,y,64,m);
        HIP_OK(hipGetLastError());
    }
    template<int K,class Finish=q8i::Plain>
    void combine(const void* base,const float* x,float* y,hipStream_t s) const {
        static_assert(K==96 || K==128);
        if(k!=K*32 || (K==96 ? m!=4096 : m!=3072))throw std::runtime_error("unexpected joint shape");
        joint<K><<<m/8+8,256,0,s>>>(static_cast<const q8i::I*>(base),x,y,m,w,z);
        expand<Finish><<<m/8,256,0,s>>>(w+64*k,z,y);
        HIP_OK(hipGetLastError());
    }
    void proof(float* x,float* y,hipStream_t s) const {
        if(!w && !skipped)throw std::runtime_error("inactive D22 pair");
        verify_rows(*this,k,m,x,y,s);
    }
};
}
