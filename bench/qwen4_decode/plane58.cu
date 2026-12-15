// Arithmetic screen only. Actual Swift L16 and 256 pre-validated pairs.
// Direct versus one scale per row. No deployment, no second-bank proposal.
#include "ep_common.cuh"
#include <cuda_fp16.h>
#include <hip/hip_runtime.h>
namespace {
using namespace qwen4_ep_bench;
constexpr int N=2048,H=512,Words=N*H*3,Rows=2*H+N,E=16;
struct Record { int ids[E]; unsigned char xq[4608]; };
static_assert(sizeof(Record)==4672);
__device__ float decode(const unsigned char* q,int i,int step) {
    auto p=q+(i/32)*step;
    return __half2float(*reinterpret_cast<const half*>(p))*float((int8_t)p[step-32+i%32]);
}
// Block reductions, exactly 256 threads.
template<bool Max> __device__ float reduce(float x) {
    __shared__ float part[8];
    const int t=threadIdx.x;
    for(int s=16;s;s/=2){float y=__shfl_xor(x,s,32);x=Max?fmaxf(x,y):x+y;}
    if(!(t&31))part[t>>5]=x;
    __syncthreads(); x=part[t&7]; __syncthreads();
    for(int s=4;s;s/=2){float y=__shfl_xor(x,s,8);x=Max?fmaxf(x,y):x+y;}
    return x;
}
__device__ int code(float v,float d,int limit){
    int a=d>0?__float2int_rn(v/d):0;
    return min(limit,max(-limit,a));
}
template<int K,bool Four> __global__ void pack(const unsigned char* raw,unsigned char* w,float* scale) {
    constexpr int L=Four?7:127;
    int t=threadIdx.x, r=blockIdx.x, e=blockIdx.y;
    int start=e*Words+(K==N?0:2*N*H)+r*K;
    float a=0, v[K/256];
    for(int j=0;j<K/256;j++) { v[j]=decode(raw,start+t+256*j,34);a=fmaxf(a,fabsf(v[j])); }
    float d=reduce<true>(a)*(Four?.8f:1.f)/L;
    if constexpr(Four) for(int it=0;it<4;++it){
        float xy=0,xx=0;
        for(float z:v){float q=code(z,d,L);xy+=q*z;xx+=q*q;}
        float u=reduce<false>(xy);d=u/fmaxf(1,reduce<false>(xx));
    }
    if(t==0)scale[e*Rows+(K==N?0:2*H)+r]=d;
    for(int j=0;j<K/256;++j){int q=code(v[j],d,L),i=start+t+256*j;
        if constexpr(Four){int b=__shfl_xor(q,1,32);if(!(t&1))w[i/2]=(q&15)|((b&15)<<4);}
        else w[i]=q;
    }
}
// Store 8 signed high then 8 signed low nibbles per 8 inputs, in separate planes.
template<int K,bool Four> __global__ void prepare(const void* src,unsigned* dst,float* scales) {
    int t=threadIdx.x,r=blockIdx.x;
    float a=0,v[K/256];
    for(int j=0;j<K/256;j++){
        int i=r*K+t+256*j;
        v[j]=K==N?decode((const unsigned char*)src,i,36):((const float*)src)[i];
        a=fmaxf(a,fabsf(v[j]));
    }
    constexpr int L=Four?119:127;
    float d=reduce<true>(a)/L;
    if(!t)scales[r]=d;
    for(int j=0;j<K/256;++j){
        int q=code(v[j],d,L),i=r*K+t+256*j;
        if constexpr(Four){
            int h=(q+8)>>4,l=q-16*h;
            unsigned u=(h&15)<<(4*(t&7)),b=(l&15)<<(4*(t&7));
            for(int s=1;s<8;s*=2){u|=__shfl_xor(u,s,8);b|=__shfl_xor(b,s,8);}
            if(!(t&7)){int k=r*(K/4)+(i%K)/8;dst[k]=u;dst[k+K/8]=b;}
        }else ((int8_t*)dst)[i]=q;
    }
}
__device__ int dot8(unsigned w,unsigned x,int s){
    asm("v_dot8_i32_i4 %0, %1, %2, %0" : "+v"(s) : "v"(w),"v"(x));return s;
}
template<int K,int L,bool Four> __device__ int mv(const uint4* weight,const unsigned* x){
    const int lane=threadIdx.x%L;
    int s=0,b=0;
    #pragma unroll
    for(int j=0;j<K/(Four?32:16)/L;++j){
        int i=j*L+lane;
        uint4 w=weight[i],u=((const uint4*)x)[i];
        if constexpr(Four){
            uint4 v=((const uint4*)(x+K/8))[i];
#define STEP(c) s=dot8(w.c,u.c,s); b=dot8(w.c,v.c,b)
            STEP(x);STEP(y);STEP(z);STEP(w);
#undef STEP
        }else{
#define STEP(c) s=__builtin_amdgcn_sdot4(w.c,u.c,s,false)
            STEP(x);STEP(y);STEP(z);STEP(w);
#undef STEP
        }
    }
    if constexpr(Four)s=16*s+b;
    for(int d=L/2;d;d/=2)s+=__shfl_xor(s,d,L);
    return s;
}
template<int K,int L,bool Four> __global__ void product(const int* ids,const uint4* bank,const float* ws,const unsigned* input,const float* xs,float* out){
    constexpr int div=Four?32:16;
    int entry=blockIdx.y,e=ids[entry],r=blockIdx.x*(256/L)+threadIdx.x/L;
    int xr=K==N?entry/8:entry;
    auto x=input+xr*(K/4);
    auto w=bank+(e*Words+(K==N?0:2*N*H)+r*K)/div;
    auto s=ws+e*Rows+(K==N?0:2*H)+r;
    int a=mv<K,L,Four>(w,x);
    if constexpr(K==N){
        int b=mv<K,L,Four>(w+N*H/div,x);
        if(threadIdx.x%L==0){float g=a*s[0]*xs[xr],u=b*s[H]*xs[xr];out[entry*H+r]=g/(1.f+__expf(-g))*u;}
    }else if(threadIdx.x%L==0)out[entry*N+r]=a*s[0]*xs[xr];
}
}
int main(int argc,char** argv)try{
    if(argc!=4||std::string(argv[3])!="native")fail("expected shard capture native");
    constexpr int C=256;
    std::ifstream f(argv[2],std::ios::binary);
    std::vector<Record> rec(C);std::vector<int> routes(C*E);std::vector<uint8_t> in(C*4608);
    if(!f.read((char*)rec.data(),sizeof(Record)*C)||f.peek()!=EOF)fail("extent");
    for(int i=0;i<C;i++){
        bool seen[2][256]={};
        for(int j=0;j<E;++j){int e=rec[i].ids[j];if(unsigned(e)>=256||seen[j/8][e])fail("route");seen[j/8][e]=true;routes[i*E+j]=e;}
        std::memcpy(in.data()+4608*i,rec[i].xq,4608);
    }
    On device(0);cudaStream_t s;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");
    Weights wt(argv[1],16);if(wt.layout.gu_type!=8||wt.layout.d_type!=8||wt.layout.bytes!=Words/32*34)fail("format");
    Buffer raw,w,ws,src,res,off,ids,xq,x,xs,h,hq,hs,y,work,err;
    raw.init(0,wt.blobs.size());raw.put(wt.blobs);w.init(0,Words*256);ws.init(0,Rows*256*4);
    std::vector<const uint8_t*> p;std::vector<int> slots;std::vector<unsigned long long> offsets;
    for(int i=0;i<256;++i){slots.push_back(i);offsets.push_back(i*wt.layout.bytes);p.push_back(raw.data+offsets.back());}
    src.init(0,256*8);src.put(p);res.init(0,256*4);res.put(slots);off.init(0,256*8);off.put(offsets);
    ids.init(0,C*E*4);ids.put(routes);xq.init(0,in.size());xq.put(in);x.init(0,C*2*N);xs.init(0,C*2*4);
    h.init(0,C*E*H*4);hq.init(0,C*E*H);hs.init(0,C*E*4);y.init(0,C*E*N*4);
    work.init(0,K::native_expert_scratch_bytes(E,H));err.init(0,4);ck(cudaMemset(err.data,0,4),"clear");ck(cudaDeviceSynchronize(),"ready");
    hipEvent_t begin,end;ck(hipEventCreate(&begin),"begin");ck(hipEventCreate(&end),"end");
    std::vector<uint8_t> gold;
    auto run=[&]<bool Four>(){
        pack<N,Four><<<dim3(2*H,256),256,0,s>>>(raw.data,w.data,ws.as<float>());
        pack<H,Four><<<dim3(N,256),256,0,s>>>(raw.data,w.data,ws.as<float>());
        prepare<N,Four><<<2*C,256,0,s>>>(xq.data,x.as<unsigned>(),xs.as<float>());
        ck(cudaStreamSynchronize(s),"pack");
        Graph graph[4];std::vector<uint8_t> ref;
        for(int mode=0;mode<4;++mode)graph[mode].make(0,s,[&]{
            for(int i=0;i<C;++i){
                auto routes=ids.as<int>()+i*E;auto out=y.as<float>()+i*E*N;
                if(!mode){K::native_qwen4_direct512(8,routes,2,res.as<int>(),256,raw.data,off.as<unsigned long long>(),wt.layout.bytes,xq.data+i*4608,work.data,out,err.as<unsigned>(),s,src.as<const uint8_t*>());continue;}
                auto call=[&]<int L,int D>(){
                    product<N,L,Four><<<dim3(H*L/256,E),256,0,s>>>(routes,w.as<uint4>(),ws.as<float>(),x.as<unsigned>()+i*2*N/4,xs.as<float>()+2*i,h.as<float>()+i*E*H);
                    prepare<H,Four><<<E,256,0,s>>>(h.as<float>()+i*E*H,hq.as<unsigned>()+i*E*H/4,hs.as<float>()+i*E);
                    product<H,D,Four><<<dim3(N*D/256,E),256,0,s>>>(routes,w.as<uint4>(),ws.as<float>(),hq.as<unsigned>()+i*E*H/4,hs.as<float>()+i*E,out);
                };
                if(mode==1)call.template operator()<32,16>();else if(mode==2)call.template operator()<64,16>();else call.template operator()<32,8>();
            }
        });
        for(int rep=-1;rep<4;++rep)for(int j=0;j<4;++j){
            int m=rep>=0&&rep%2?3-j:j;
            if(m)for(auto b:{&h,&hq,&hs})ck(cudaMemsetAsync(b->data,0xff,b->bytes,s),"poison");
            ck(cudaMemsetAsync(y.data,0xff,y.bytes,s),"poison");
            ck(hipEventRecord(begin,s),"start");ck(cudaGraphLaunch(graph[m].exec,s),"launch");ck(hipEventRecord(end,s),"stop");ck(cudaStreamSynchronize(s),"sync");
            float ms;ck(hipEventElapsedTime(&ms,begin,end),"time");
            auto got=y.get();if(err.get()[0])fail("direct fault");
            if(!m&&gold.empty())gold=got;
            if(m&&ref.empty())ref=got;
            if(got!=(m?ref:gold))fail("repeat or geometry mismatch");
            double a=0,b=0;for(size_t k=0;k<got.size();k+=4){float u,v;std::memcpy(&u,gold.data()+k,4);std::memcpy(&v,got.data()+k,4);a+=(u-v)*(u-v);b+=u*u;}
            if(!(b>0)||!std::isfinite(a+b))fail("nonfinite");
            printf("W%d mode=%d rep=%d us=%.4f rel=%.6f\n",Four?4:8,m,rep,1000*ms/C,sqrt(a/b));fflush(stdout);
        }
        // Independent scalar dot/SiLU/Down, decoding the packed device images.
        // Check every hidden neuron and every output of sixteen disjoint entries.
        auto wb=w.get(),sb=ws.get(),xb=x.get(),dx=xs.get(),hb=h.get(),qb=hq.get(),dh=hs.get();
        auto val=[](const auto& buf,int k){float f;std::memcpy(&f,buf.data()+4*k,4);return f;};
        auto nib=[](const auto& buf,int k){int a=(buf[k/2]>>(4*(k%2)))&15;return (a^8)-8;};
        auto test=[&](int entry,int row,bool down){
            int k=down?H:N, e=routes[entry],b=e*Words+(down?2*N*H:0)+row*k;
            int xr=down?entry:entry/8,idx=e*Rows+(down?2*H:0)+row;
            auto& in=down?qb:xb;
            int acc=0;
            for(int j=0;j<k;j++){
                int p=Four?2*xr*k+j:xr*k+j;
                int a=Four?16*nib(in,p)+nib(in,p+k):int(int8_t(in[p]));
                int c=Four?nib(wb,b+j):int(int8_t(wb[b+j]));
                if constexpr(Four)if(abs(a)>119||abs(c)>7)fail("packed range");
                acc+=a*c;
            }
            return acc*val(sb,idx)*val(down?dh:dx,xr);
        };
        for(int i=0;i<16;++i){
            int entry=i*257;
            for(int j=0;j<H;++j){
                double g=test(entry,j,false),u=test(entry,H+j,false),z=g/(1+std::exp(-g))*u;
                if(std::abs(z-val(hb,entry*H+j))>1.e-6+1.e-5*std::abs(z))fail("GU reference");
            }
            for(int j=0;j<N;++j)if(test(entry,j,true)!=val(ref,entry*N+j))fail("Down reference");
        }
        printf("SCALAR W%d PASS\n",Four?4:8);
    };
    run.template operator()<true>();run.template operator()<false>();
    for(auto b:{&raw,&w,&ws,&src,&res,&off,&ids,&xq,&x,&xs,&h,&hq,&hs,&y,&work,&err})b->check();
    ck(hipEventDestroy(begin),"free");ck(hipEventDestroy(end),"free");ck(cudaStreamDestroy(s),"destroy");puts("SEQUENCE PASS");return 0;
}catch(const std::exception& e){puts(e.what());return 1;}
