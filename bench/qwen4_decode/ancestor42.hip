// Compile next to the unmodified MICRO2 recurrence extracted with:
// sed -n '/^__device__ .*float micro2_sum(/,/^#endif/{ /^#endif/!p; }' src/kernels/cuda/verify_kernels.cu > micro2.inc
// hipcc -O3 -std=c++20 --offload-arch=gfx906 ancestor42.hip -o recurrence
#include <hip/hip_runtime.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <algorithm>
#include <cstring>
constexpr int S=128, RPG=32, V=4096, Layers=30;
#include "micro2.inc"

// A path bitset includes self. When work is split, each wave reconstructs
// its own path from the same immutable prefix. Only an odd row with a direct
// parent in this pair would need an unpublished delta; mode 1 duplicates that
// dot, mode 2 stays serial for adjacent rows. No cross-CTA polling.
template<int Mode>
__global__ void __launch_bounds__(64) ancestors(const float* __restrict__ state,
    const float* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ y, int first, float* __restrict__ tape, const unsigned* paths) {
    __shared__ float sk[S], sq[S];
    int a = paths[first], b = paths[first+1];
    bool adjacent = (b >> first) & 1;
    bool split = Mode == 1 || (Mode == 2 && !adjacent);
    if (!split && blockIdx.z) return;
    const int head=blockIdx.x, lane=threadIdx.x, c=lane%16, rg=lane/16;
    const int v=head*S + blockIdx.y*16+c;
    float s[RPG];
#pragma unroll
    for(int r=0;r<RPG;r++) s[r]=state[(rg*RPG+r)*V+v];
    unsigned mask = split ? (blockIdx.z ? b : a) : b;
    // Serial case requires a direct parent (benchmarked only by mode 2).
    while (mask) {
        int t = __ffs(mask)-1;
        mask &= mask-1;
        bool emit = split ? !mask : t>=first;
        const float* ht=h+t*8192;
        const float* q=ht+(head%16)*S;
        const float g=__expf(gate[t*32+head]);
        __syncthreads();
#pragma unroll
        for(int i=lane;i<S;i+=64){sk[i]=q[2048+i];if(emit)sq[i]=q[i];}
        __syncthreads();
        float d;
        if(t<first) d=tape[t*V+v];
        else {
            float kv=0;
#pragma unroll
            for(int r=0;r<RPG;r++) kv=fmaf(s[r],sk[rg*RPG+r],kv);
            d=(ht[4096+v]-g*micro2_sum(kv,c))*beta[t*32+head];
            if(emit && rg==0) tape[t*V+v]=d;
        }
        float o=0;
#pragma unroll
        for(int r=0;r<RPG;r++) {
            s[r]=fmaf(g,s[r],sk[rg*RPG+r]*d);
            if(emit)o=fmaf(s[r],sq[rg*RPG+r],o);
        }
        if(emit){float oc=micro2_sum(o,c)*rsqrtf(float(S));if(rg==0)y[t*V+v]=oc;}
    }
}
// Prefetch this pair and all prior keys in a single burst. Only completed
// rows may be read. The first pair always has a direct dependency.
template<bool Root>
__global__ void __launch_bounds__(64) burst(const float* __restrict__ state,
    const float* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ y, int first, float* __restrict__ tape, const unsigned* paths) {
    __shared__ float keys[Root?2:8][S], queries[2][S];
    const int head=blockIdx.x, lane=threadIdx.x, c=lane%16, rg=lane/16;
    const int v=head*S + blockIdx.y*16+c;
    if constexpr(Root) first=0;
    float s[RPG];
#pragma unroll
    for(int r=0;r<RPG;r++) s[r]=state[(rg*RPG+r)*V+v];
#pragma unroll
    for(int t=0;t<(Root?2:8);t++)if(t<first+2){
        const float* k=h+t*8192+(head%16)*S+2048;
        keys[t][lane]=k[lane];keys[t][lane+64]=k[lane+64];
    }
#pragma unroll
    for(int j=0;j<2;j++){
        const float* q=h+(first+j)*8192+(head%16)*S;
        queries[j][lane]=q[lane];queries[j][lane+64]=q[lane+64];
    }
    __syncthreads();
    bool pair=Root || ((paths[first+1]>>first)&1);
    if(!pair || !blockIdx.z) {
        unsigned ancestors = Root?0:(paths[first+blockIdx.z] & ((1u<<first)-1));
        while(ancestors){
            int t=__ffs(ancestors)-1; ancestors&=ancestors-1;
            const float g=__expf(gate[t*32+head]), d=tape[t*V+v];
#pragma unroll
            for(int r=0;r<RPG;r++)s[r]=fmaf(g,s[r],keys[t][rg*RPG+r]*d);
        }
        for(int j=blockIdx.z;j<(pair?2:int(blockIdx.z)+1);j++){
            int t=first+j;
            const float g=__expf(gate[t*32+head]), b=beta[t*32+head], val=h[t*8192+4096+v];
            float kv=0;
#pragma unroll
            for(int r=0;r<RPG;r++)kv=fmaf(s[r],keys[t][rg*RPG+r],kv);
            float d=(val-g*micro2_sum(kv,c))*b;
            if(!rg)tape[t*V+v]=d;
            float o=0;
#pragma unroll
            for(int r=0;r<RPG;r++){
                s[r]=fmaf(g,s[r],keys[t][rg*RPG+r]*d);
                o=fmaf(s[r],queries[j][rg*RPG+r],o);
            }
            float oc=micro2_sum(o,c)*rsqrtf(float(S));if(!rg)y[t*V+v]=oc;
        }
    }
}
#define HIP(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%d: %s\n",__LINE__,hipGetErrorString(e));exit(2);}}while(0)
template<class T>T* device(size_t n){T* p;HIP(hipMalloc(&p,n*sizeof(T)));return p;}
float* rnd(size_t n,float lo,float hi){static std::mt19937 gen(42);std::uniform_real_distribution<float> d(lo,hi);std::vector<float>x(n);for(auto&f:x)f=d(gen);float*p=device<float>(n);HIP(hipMemcpy(p,x.data(),4*n,hipMemcpyHostToDevice));return p;}
using Plan=std::array<unsigned,8>;
struct Bank{float *s,*h,*g,*b,*y,*t;};
void launch(int mode,Bank x,int i,const unsigned*p){
    if(mode==0)gdn_micro2_wave_kernel<<<dim3(32,8),64>>>(x.s,x.h,x.g,x.b,x.y,i);
    if(mode==1)ancestors<1><<<dim3(32,8,2),64>>>(x.s,x.h,x.g,x.b,x.y,i,x.t,p);
    if(mode==3){
        if(i==0)burst<true><<<dim3(32,8),64>>>(x.s,x.h,x.g,x.b,x.y,i,x.t,p);
        else burst<false><<<dim3(32,8,2),64>>>(x.s,x.h,x.g,x.b,x.y,i,x.t,p);
    }
    if(mode==2)ancestors<2><<<dim3(32,8,2),64>>>(x.s,x.h,x.g,x.b,x.y,i,x.t,p);
}
__global__ void gather(float* dst,const float*src,int width,unsigned mask){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=width)return;
    for(int j=0;mask;++j,mask&=mask-1)dst[width*j+i]=src[width*(__ffs(mask)-1)+i];
}
int main(){
    std::vector<Plan> plans;
    for(int root;scanf("%d",&root)==1;){
        if(root!=-1)return 3;
        Plan a{1};for(int i=1;i<8;i++){int p;if(scanf("%d",&p)!=1||p<0||p>=i)return 3;a[i]=a[p]|(1u<<i);}plans.push_back(a);
    }
    if(plans.size()<100)return 3;
    auto* paths=device<unsigned>(plans.size()*8);
    HIP(hipMemcpy(paths,plans.data(),plans.size()*sizeof(Plan),hipMemcpyHostToDevice));
    Bank banks[Layers];
    for(auto&x:banks)x={rnd(128*V,-.15,.15),rnd(16*V,-.14,.14),rnd(256,-.3,0),rnd(256,0,1),device<float>(8*V),device<float>(8*V)};
    Bank ref{nullptr,device<float>(16*V),device<float>(256),device<float>(256),device<float>(8*V),nullptr};
    std::vector<float> gold(8*V),out(8*V);
    std::sort(plans.begin(),plans.end());auto last=std::unique(plans.begin(),plans.end());
    auto* fixture=device<unsigned>(8);int cases=0;
    for(auto it=plans.begin();it!=last;++it){
        auto x=banks[cases++%Layers];ref.s=x.s;HIP(hipMemcpy(fixture,it->data(),sizeof(Plan),hipMemcpyHostToDevice));
        for(int i=0;i<8;i++){
            unsigned m=(*it)[i];int n=__builtin_popcount(m);
            gather<<<32,256>>>(ref.h,x.h,8192,m);
            gather<<<1,256>>>(ref.g,x.g,32,m);gather<<<1,256>>>(ref.b,x.b,32,m);
            if(n==1){HIP(hipMemset(ref.h+8192,0,8192*4));HIP(hipMemset(ref.g+32,0,128));HIP(hipMemset(ref.b+32,0,128));}
            launch(0,ref,std::max(0,n-2),nullptr);
            HIP(hipMemcpy(gold.data()+i*V,ref.y+(n-1)*V,V*4,hipMemcpyDeviceToHost));
        }
        for(int mode:{1,3}){
            HIP(hipMemset(x.y,255,8*V*4));HIP(hipMemset(x.t,255,8*V*4));
            for(int i=0;i<8;i+=2)launch(mode,x,i,fixture);
            HIP(hipMemcpy(out.data(),x.y,8*V*4,hipMemcpyDeviceToHost));
            if(memcmp(out.data(),gold.data(),8*V*4)){fprintf(stderr,"mismatch mode=%d case=%d\n",mode,cases);return 4;}
        }
    }
    printf("PASS paths=%d plans=%zu\n",cases*8,plans.size());
    // Use original unsorted plans on device. Compare on rotating banks.
    hipEvent_t a,b;HIP(hipEventCreate(&a));HIP(hipEventCreate(&b));
    for(int rep=-1;rep<6;rep++)for(int width:{4,6,8})for(int j=0;j<3;j++){
        int mode=rep%2?2-j:j;if(mode==2)mode=3;
        HIP(hipEventRecord(a));
        for(size_t w=0;w<plans.size();w++)for(int i=0;i<width;i+=2)launch(mode,banks[w%Layers],i,paths+8*w);
        HIP(hipGetLastError());HIP(hipEventRecord(b));HIP(hipEventSynchronize(b));float ms;HIP(hipEventElapsedTime(&ms,a,b));
        printf("rep %d width %d mode %d us_per_layer %.4f\n",rep,width,mode,1e3*ms/plans.size());fflush(stdout);
    }
}
