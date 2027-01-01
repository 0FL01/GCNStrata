#pragma once
// Breadchonk Nano v5, fixed rank 64. One graph per binary, never a runtime switch.
namespace bread {
#ifdef NEMO_BREAD_COMMIT
extern "C" const unsigned char nemo_bread_data[];
inline constexpr bool enabled(){return true;}
#else
inline constexpr bool enabled(){return false;}
#endif

// Require a complete V15 result before arming Commit. No change to a direct
// answer. Spacing keeps ordinary Helix offsets (at most 500K) within a phase.
constexpr int armed=1<<20, thought=2<<20, latched=thought+257;
#ifdef NEMO_R1P
inline constexpr bool feedback=true;
#else
inline constexpr bool feedback=false;
#endif
// One integer travels with every lane, candidate, fill and adopted prefix.
// First latch implies at least 257 ordinary IDs in this THINK. From there
// keep its resettable one-based age (saturating) above the permanent latch.
// Before arming, bit 0 tracks a result; bit 1 only disables deferred paths
// on tool requests, including their first answer. Neither bit opens Commit.
constexpr int linked=latched+258;
inline int next(const ThinkTokens& controls,int parent,int id){
    if(!enabled())return controls.age(parent,id);
    if(feedback) {
        if(parent>=latched)return latched+std::min(258,controls.age(parent-latched,id));
        if(parent<armed) {
            if((parent&1) && id==8)return armed;
            const int tools=(parent&2) | (id==5 ? 2 : 0);
            return tools | int(id==7 || ((parent&1) && id>=1000));
        }
        if(parent==latched-1 && id>=1000)return linked;
    }
    if(parent>=latched)return latched;
    if(parent<armed){
        if(id==7)return 1;
        if(parent && id==8)return armed;
        return parent && id>=1000 ? 1 : 0;
    }
    if(id==controls.open)return thought;
    if(id==controls.close || id==controls.tools || id==2)return armed;
    return parent>=thought ? parent+int(id>=1000) : armed;
}
// After activation the mask is a suffix. All stages walk the same ID prefix.
struct SpanMask {
    static inline thread_local const SpanMask* current=nullptr;
    const SpanMask* prev=current;
    int count,first;
    SpanMask(int& age,const ThinkTokens& controls,const int* ids,int n): count(n),first(n){
        if(!enabled())return;
        for(int i=0;i<n;++i){
            age=next(controls,age,ids[i]);
            if(age>=latched && first==n){
                first=i;
                if(!feedback)break;
            }
        }
        current=this;
    }
    ~SpanMask(){if(enabled())current=prev;}
};
inline bool live(){return SpanMask::current && !SpanMask::current->first;}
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
    float *w=nullptr,*z=nullptr;
    int k=0,m=0;
    void load(Layer& l,int idx,Key key){
#ifdef NEMO_BREAD_COMMIT
        for(auto p:table())if(p.idx==idx && p.key==key){
            k=p.k;m=p.m;
            const size_t words=64*(k+m);
            w=l.alloc(words);z=l.alloc(tile_rows*64);
            HIP_OK(hipMemcpy(w,nemo_bread_data+p.off,4*words,hipMemcpyHostToDevice));
            return;
        }
        throw std::runtime_error("missing Bread pair");
#endif
    }
    void apply(const float* x,float* y,int n,hipStream_t s) const {
        if(!w)return;
        auto* mask=SpanMask::current;
        if(!mask || n!=mask->count)throw std::logic_error("invalid Commit extent");
        int i=mask->first;
        if(i==n)return;
        x+=i*k;y+=i*m;n-=i;
        if(n==1){
            if(k==3072)squeeze<3072><<<32,64,0,s>>>(w,x,z);
            else if(k==4096)squeeze<4096><<<32,64,0,s>>>(w,x,z);
            else throw std::runtime_error("unexpected Bread input width");
            expand<><<<m/8,256,0,s>>>(w+64*k,z,y);
            HIP_OK(hipGetLastError());
            return;
        }
        dot<false><<<dim3(8,n),256,0,s>>>(w,x,z,k,64);
        dot<true,4><<<dim3(m/8,n),256,0,s>>>(w+64*k,z,y,64,m);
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
};
}
