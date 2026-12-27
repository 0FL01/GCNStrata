// D19. Measure the actual link cost of a TP exchange, NOT an inference timing.
// A piecewise producer writes its 1/G shard. Each peer consumes all G pieces
// before producing the next. Include one launch per dependency in the clock.
// No dynamic inter-CTA waits: one stripe per group, unique coherent slots, finite
// waits even on device loss. Validate every read in *every* generation.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <algorithm>
#include <atomic>

namespace {
using U=unsigned;
constexpr int maxw=4*3072, steps=192, guard=50000000;
using Clock=std::chrono::steady_clock;
#define OK(op) do{auto status=(op); if(status!=hipSuccess){fprintf(stderr,"HIP line %d: %s\n",__LINE__,hipGetErrorString(status));std::abort();}}while(0)

__device__ U value(int epoch,int i){return (epoch+1)*283395197u+unsigned(i)*234567u;}
struct alignas(128) Signal {U ready;};
// A stream-ordered one-shot collective. One stripe per group, independent
// writers and no dependency on another group on the same GPU. Include real
// HBM input and output buffers; every consumer has to materialise a full row.
// A bounded wait invalidates the run instead of assuming dispatch progress.
struct alignas(128) Row {
    U data[maxw];
    Signal gate[4][32];
};
constexpr int ways=128;
__global__ void stripe(Row* box,const uint4* src,uint4* dst,int n,int rank,int peers,U* error) {
    int i=blockIdx.x*ways+threadIdx.x;
    int span=n/(4*peers);
    uint4* body=reinterpret_cast<uint4*>(box->data);
    if(i<span)body[rank*span+i]=src[i];
    __threadfence_system(); __syncthreads();
    if(!threadIdx.x) __hip_atomic_store(&box->gate[rank][blockIdx.x].ready,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    const auto deadline=clock64()+guard;
    bool good=true;
    if(int(threadIdx.x)<peers && int(threadIdx.x)!=rank) {
        while(!__hip_atomic_load(&box->gate[threadIdx.x][blockIdx.x].ready,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)){
            if(clock64()>deadline){good=false;atomicOr(error,1u);break;}
        }
    }
    if(__syncthreads_or(!good)) return;
    if(i<span) {
        for(int p=0;p<peers;++p)dst[p*span+i]=p==rank?src[i]:body[p*span+i];
    }
}
__global__ void pattern(U* out,int n,int rank,int peers) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n/peers)out[blockIdx.y*maxw+i]=value(blockIdx.y,rank*(n/peers)+i);
}
__global__ void verify(const U* in,int n,U* bad) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n && in[blockIdx.y*maxw+i]!=value(blockIdx.y,i)) atomicOr(bad,2u);
}
struct Card { hipStream_t stream; hipEvent_t edge[steps]; U *bad,*src,*dst; };
}
int main(){
    int count=0; OK(hipGetDeviceCount(&count)); if(count!=4)return 2;
    Card gpu[4];
    for(int d=0;d<4;++d){
        OK(hipSetDevice(d));hipDeviceProp_t prop{};OK(hipGetDeviceProperties(&prop,d));
        if(strncmp(prop.gcnArchName,"gfx906",6))return 2;
        auto& g=gpu[d];OK(hipStreamCreateWithFlags(&g.stream,hipStreamNonBlocking));
        for(auto& e:g.edge)OK(hipEventCreateWithFlags(&e,hipEventDisableTiming));
        OK(hipMalloc(&g.src,steps*maxw*4)); OK(hipMalloc(&g.dst,steps*maxw*4));
        OK(hipMalloc(&g.bad,sizeof(U)));OK(hipMemset(g.bad,0,sizeof(U)));
    }
    Row* slots=nullptr; OK(hipHostMalloc(&slots,steps*sizeof(Row),hipHostMallocPortable|hipHostMallocCoherent));
    for(int G:{2,4})for(int n:{0,1536,3072,6144,7680,maxw}){
        for(int d=0;d<G;d++){
            OK(hipSetDevice(d));auto& g=gpu[d];
            pattern<<<dim3(maxw/256,steps),256,0,g.stream>>>(g.src,n,d,G); OK(hipGetLastError());
            OK(hipStreamSynchronize(g.stream));
        }
        std::vector<double> points;
        for(int p=0;p<6;++p){
            memset(slots,0,steps*sizeof(Row));
            for(int d=0;d<G;++d){OK(hipSetDevice(d));OK(hipMemset(gpu[d].dst,0,steps*maxw*4));OK(hipDeviceSynchronize());}
            std::atomic<int> workers{0};std::atomic<bool> go{false};
            std::vector<std::thread> tasks;
            for(int d=0;d<G;++d)tasks.emplace_back([&,d]{
                OK(hipSetDevice(d));auto& g=gpu[d];++workers;
                while(!go.load())std::this_thread::yield();
                const int groups=std::max(1,(n/(4*G)+ways-1)/ways);
                for(int i=0;i<steps;++i){
                    stripe<<<groups,ways,0,g.stream>>>(slots+i,reinterpret_cast<uint4*>(g.src+i*maxw),
                            reinterpret_cast<uint4*>(g.dst+i*maxw),n,d,G,g.bad);
                    OK(hipGetLastError());
                }
                OK(hipStreamSynchronize(g.stream));
            });
            while(workers!=G)std::this_thread::yield();
            auto t=Clock::now();go=true;
            for(auto& task:tasks)task.join();
            if(p)points.push_back(std::chrono::duration<double,std::micro>(Clock::now()-t).count()/steps);
            for(int d=0;d<G;++d){
                U bad;OK(hipSetDevice(d));
                verify<<<dim3(maxw/256,steps),256,0,gpu[d].stream>>>(gpu[d].dst,n,gpu[d].bad);
                OK(hipGetLastError());OK(hipStreamSynchronize(gpu[d].stream));OK(hipMemcpy(&bad,gpu[d].bad,sizeof(U),hipMemcpyDeviceToHost));
                if(bad){printf("fabric error gpu=%d span=%d words=%d bad=%u\n",d,ways,n,bad);return 1;}
            }
        }
        std::sort(points.begin(),points.end());
        printf("fabric gpu=%d words=%d span=%d us=%.3f min=%.3f max=%.3f epochs=%d valid=1\n",G,n,ways,points[2],points[0],points[4],steps);fflush(stdout);
    }
    OK(hipHostFree(slots));
    for(int d=0;d<4;++d){OK(hipSetDevice(d));auto& g=gpu[d]; for(auto& e:g.edge)OK(hipEventDestroy(e));OK(hipFree(g.src));OK(hipFree(g.dst));OK(hipFree(g.bad));OK(hipStreamDestroy(g.stream));}
}
