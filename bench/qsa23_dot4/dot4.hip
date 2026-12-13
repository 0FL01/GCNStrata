// Standalone gfx906 component probe. No model, server or selection.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int IDX_DIM=128, IDX_HEADS=4, R=4, SCORE_WARPS=8;
constexpr int kStepCount=4, kStepNKv=1, kStepNBid=2;
#define __shfl_xor_sync(mask,x,n) __shfl_xor(x,n,32)
#include "fp.inc"
#undef __shfl_xor_sync

// One logical half-wave per vector. FP32 scale, ties to even, signed bytes.
__global__ void pack(const float4* x, int* words, float* scale, int first, int end) {
    int i=first*32+blockIdx.x*256+threadIdx.x;
    if (i>=end*32) return;
    float4 v=x[i];
    float m=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    for (int j=16;j;j/=2) m=fmaxf(m,__shfl_xor(m,j,32));
    float s=m/127.f;
    if (!(i&31)) scale[i/32]=s;
    unsigned w=0;
    const float a[]={v.x,v.y,v.z,v.w};
#pragma unroll
    for(int j=0;j<4;j++) w|=(unsigned(s ? __float2int_rn(a[j]/s) : 0)&255u)<<(8*j);
    words[i]=int(w);
}

// 32 queries x 128 keys. Transpose 32 packed words into swizzled LDS once;
// each lane forms an 8x8 outer product per word, no cross-lane reductions.
__global__ void __launch_bounds__(256) screen(const int* __restrict__ q, const int* __restrict__ k,
        const float* __restrict__ qs, const float* __restrict__ ks, const int* st, int n, float* out) {
    __shared__ __align__(16) int Q[32][128], K[32][128];
    int t=threadIdx.x, r=t/32, d=t%32;
    int a=blockIdx.y*128, b=blockIdx.x*128;
#pragma unroll
    for(int i=0;i<128;i+=8) {
        Q[d][(r+i)^((d&15)*8)]=q[(a+r+i)*32+d];
        K[d][(r+i)^((d&15)*8)]=b+r+i<n-1 ? k[(b+r+i)*32+d] : 0;
    }
    __syncthreads();
    int y=t/16*8, x=t%16*8;
    int acc[8][8]={};
#pragma unroll 2
    for(int l=0;l<32;l++) {
        int u[8],v[8];
#pragma unroll
        for(int i=0;i<8;i++) { u[i]=Q[l][(y^((l&15)*8))+i]; v[i]=K[l][(x^((l&15)*8))+i]; }
#pragma unroll
        for(int i=0;i<8;i++)
#pragma unroll
            for(int j=0;j<8;j++) acc[i][j]=__builtin_amdgcn_sdot4(u[i],v[j],acc[i][j],false);
    }
#pragma unroll
    for(int i=0;i<2;i++) {
        int row=(a+y)/4+i;
#pragma unroll
        for(int j=0;j<8;j++) {
            int col=b+x+j;
            if(col>=st[4*row+2]) continue;
            float z=0;
#pragma unroll
            for(int h=0;h<4;h++) z+=fmaxf(0.f,float(acc[4*i+h][j])*qs[row*4+h]*ks[col]);
            out[row*n+col]=z;
        }
    }
}

// Oracle gather: captured winning complete blocks only. Tail already scored.
__global__ void refine(const float4* k, const float4* q, const int* ids, float* out) {
    int i=blockIdx.x*8+threadIdx.x/32, l=threadIdx.x%32;
    int b=ids[i];
    if(b<0) return;
    float4 v=k[32*b+l];
    float z=0;
#pragma unroll
    for(int h=0;h<4;h++) {
        float4 w=q[((i/520)*4+h)*32+l];
        float d=v.x*w.x+v.y*w.y+v.z*w.z+v.w*w.w;
        for(int j=16;j;j/=2) d+=__shfl_xor(d,j,32);
        z+=fmaxf(0.f,d);
    }
    if(!l) out[i]=z;
}

static void check(bool good,const char* why) {
    if(!good) throw std::runtime_error(why);
}
static void gpu(hipError_t e) { check(e==hipSuccess,hipGetErrorString(e)); }

template<class T> static std::vector<T> load(std::string path,int count,int spare=0) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    check(f.tellg()==std::streamoff(count*sizeof(T)),path.c_str());
    std::vector<T> v(count);
    f.seekg(0);
    check(bool(f.read(reinterpret_cast<char*>(v.data()),count*sizeof(T))),path.c_str());
    std::fill(v.end()-spare,v.end(),T{});
    for(auto x:v) check(std::isfinite(x) && std::abs(double(x))<1e12,path.c_str());
    return v;
}
template<class T> static T* alloc(int n) {
    T* p=nullptr;
    gpu(hipMalloc(&p,n*sizeof(T)));
    return p;
}
template<class T> static T* upload(const std::vector<T>& x) {
    T* p=alloc<T>(x.size());
    gpu(hipMemcpy(p,x.data(),sizeof(T)*x.size(),hipMemcpyHostToDevice));
    return p;
}

static float scale(const float* v) {
    float a=0;
    for(int i=0;i<128;i++) a=std::max(a,std::abs(v[i]));
    return a/127.f;
}
static float cpu(const float* q,const float* k,bool quant) {
    float z=0,sk=scale(k);
    for(int h=0;h<4;h++,q+=128) {
        float sq=scale(q),d=0;
        int sum=0;
        for(int j=0;j<128;j++) {
            if(!quant) d=std::fma(q[j],k[j],d);
            else if(sk && sq) sum+=int(std::nearbyint(q[j]/sq))*int(std::nearbyint(k[j]/sk));
        }
        z+=std::max(0.f,quant ? sum*sq*sk : d);
    }
    return z;
}

static float tolerance(const float* query,const float* key,float want) {
    return 1e-5f*want+1e-6f+0.001f*scale(key)*127*127*
        (scale(query)+scale(query+128)+scale(query+256)+scale(query+384));
}

int main(int argc,char** argv) try {
    check(argc==2,"usage: dot4 DATA/start.layer");
    std::string dir=std::string(argv[1])+"/";
    auto s=load<int>(dir+"steps.i32",1024);
    auto cells=load<int>(dir+"ids.i32",256*2051);
    std::vector<int> winners(256*520,-1);
    int pairs=0,kept=0;
    check(s[0]>=4096 && s[0]<400000,"start");
    for(int i=0;i<256;i++) {
        int* r=s.data()+4*i;
        check(r[0]==s[0]+i && r[1]==r[0]+1 && r[2]==r[1]/4 && r[3]==2051,"step contract");
        pairs+=r[2];
        int prev=-1,m=0;
        for(int j=0;j<2051;j++) {
            int c=cells[i*2051+j];
            check(c>prev && c<r[1],"cell order/range");
            if((prev<0 || c/4!=prev/4) && c/4<r[2]) {
                check(m<520,"winner overflow");
                winners[i*520+m++]=c/4;
            }
            prev=c;
        }
        kept+=m;
    }
    int n=s[1022]+1, first=s[0]/4;
    auto keys=load<float>(dir+"pooled.f32",n*128,128);
    auto queries=load<float>(dir+"q_idx.f32",1024*128);
    auto dead=load<float>(dir+"idx_dead.f32",128);
    hipDeviceProp_t prop{};
    gpu(hipGetDeviceProperties(&prop,0));
    check(std::string(prop.gcnArchName).substr(0,6)=="gfx906","expected gfx906");
    auto k=upload(keys), q=upload(queries), d=upload(dead);
    auto st=upload(s), ids=upload(winners);
    auto kw=alloc<int>(32*n), qw=alloc<int>(32*1024);
    auto ks=alloc<float>(n), qs=alloc<float>(1024);
    auto out=alloc<float>(256*n), sparse=alloc<float>(256*520);
    const char* names[]={"key_full","key_delta","query","warp","thread","simt","dot4","oracle_refine","hot","cold"};
    auto run=[&](int arm) {
        if(arm==0 || arm==1 || arm>=8) {
            int start=(arm==0 || arm==9)?0:first;
            pack<<<(n-1-start+7)/8,256>>>((float4*)k,kw,ks,start,n-1);
        }
        if(arm==2 || arm>=8) pack<<<128,256>>>((float4*)q,qw,qs,0,1024);
        if(arm==3) block_scores_kernel<<<dim3((n+7)/8,256),256>>>(k,d,q,st,n,out);
        if(arm==4) block_scores_thread_kernel<<<dim3((n+511)/512,4),256>>>(k,q,st,256,n,n,out);
        if(arm==5) block_scores_simt_kernel<32,64,32,4><<<dim3((n+63)/64,8),256>>>(k,q,st,256,n,n,out);
        if(arm==6 || arm>=8) screen<<<dim3((n+127)/128,8),256>>>(qw,kw,qs,ks,st,n,out);
        if(arm==4 || arm==5 || arm==6 || arm>=8) block_scores_tail_kernel<<<256,32>>>(d,q,st,n,out);
        if(arm==7) refine<<<256*65,256>>>((float4*)k,(float4*)q,ids,sparse);
        gpu(hipGetLastError());
    };
    hipEvent_t start,end;
    gpu(hipEventCreate(&start)); gpu(hipEventCreate(&end));
    std::vector<float> times[10];
    for(int a=0;a<10;a++) {
        gpu(hipMemset(out,255,n*256*sizeof(float)));
        run(a);
        if(a<3) continue;
        if(a==7) {
            std::vector<float> z(winners.size());
            gpu(hipMemcpy(z.data(),sparse,z.size()*4,hipMemcpyDeviceToHost));
            for(int i=0;i<256;i++) {
                int b=winners[i*520];
                check(b>=0,"no winners");
                float want=cpu(queries.data()+512*i,keys.data()+128*b,false);
                check(std::abs(z[i*520]-want)<=tolerance(queries.data()+512*i,keys.data()+128*b,want),"oracle score");
            }
            continue;
        }
        std::vector<float> scores(n*256);
        gpu(hipMemcpy(scores.data(),out,scores.size()*4,hipMemcpyDeviceToHost));
        for(int i=0;i<256;i++) {
            int count=s[i*4+2];
            for(int j=0;j<n;j++) {
                float x=scores[i*n+j];
                check(j<=count ? std::isfinite(x) && x>=0 : std::isnan(x),"score mask");
            }
            for(int j:{0,(i*7919)%count,count-1,count}) {
                const float* key=j==count ? dead.data() : keys.data()+128*j;
                const float* query=queries.data()+512*i;
                bool coarse=a>=6 && j<count;
                float want=cpu(query,key,coarse);
                if(j==count && s[i*4+1]%4) want+=1e9f;
                float tol=coarse ? 2e-6f*want+1e-8f : tolerance(query,key,want);
                check(std::abs(scores[i*n+j]-want)<=tol,"sample score mismatch");
            }
        }
    }
    for(int round=0;round<12;round++) for(int i=0;i<10;i++) {
        int a=round%2 ? 9-i : i;
        gpu(hipEventRecord(start));
        for(int j=0;j<4;j++) run(a);
        gpu(hipEventRecord(end)); gpu(hipEventSynchronize(end));
        float ms;
        gpu(hipEventElapsedTime(&ms,start,end));
        times[a].push_back(ms*250);
    }
    printf("{\"frame\":\"%s\",\"pairs\":%d,\"winner_pairs\":%d,\"samples_us\":{",argv[1],pairs,kept);
    for(int a=0;a<10;a++) {
        printf("%s\"%s\":[",a?",":"",names[a]);
        for(int i=0;i<12;i++) printf("%s%.3f",i?",":"",times[a][i]);
        printf("]");
    }
    printf("},\"median_us\":{");
    float med[10];
    for(int a=0;a<10;a++) {
        auto& v=times[a];
        std::sort(v.begin(),v.end());
        med[a]=(v[5]+v[6])/2;
        printf("%s\"%s\":%.3f",a?",":"",names[a],med[a]);
    }
    printf("},\"hot_plus_oracle_us\":%.3f,\"thread_budget_us\":%.3f,\"simt_budget_us\":%.3f}\n",
           med[8]+med[7],med[4]-med[8]-med[7],med[5]-med[8]-med[7]);
    return 0;
} catch(const std::exception& e) { fprintf(stderr,"dot4: %s\n",e.what()); return 1; }
