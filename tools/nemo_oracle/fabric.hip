// D19. Measure the actual link cost of a TP exchange, NOT an inference timing.
// A piecewise producer writes its 1/G shard. Each peer consumes all G pieces
// before producing the next. Include one launch per dependency in the clock.
// No dynamic inter-CTA waits: one group per GPU, unique coherent slots, finite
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
constexpr int maxw=4*3072, block=512, steps=192, guard=50000000;
using Clock=std::chrono::steady_clock;
#define OK(op) do{auto status=(op); if(status!=hipSuccess){fprintf(stderr,"HIP line %d: %s\n",__LINE__,hipGetErrorString(status));std::abort();}}while(0)

__device__ U value(int epoch,int i){return (epoch+1)*283395197u+unsigned(i)*234567u;}
struct alignas(128) Signal {U ready;};
struct Slot {Signal fence[4]; U buf[maxw];};

__device__ void publish(Slot* slot,int n,int d,int G,int i) {
    for(int j=threadIdx.x+d*(n/G);j<(d+1)*(n/G);j+=block)slot[i].buf[j]=value(i,j);
}
__device__ void check(Slot* slot,int n,int d,int G,int i,U* err){
    // Receivers use local registers for their own stripe.
    for(int j=threadIdx.x;j<n;j+=block)if(j/(n/G)!=d && slot[i].buf[j]!=value(i,j)) atomicOr(err,2u);
}
__global__ void send(Slot* slot,int n,int d,int G,int i){publish(slot,n,d,G,i);}
__global__ void gather(Slot* slot,int n,int d,int G,int i,U* err){check(slot,n,d,G,i,err);}
__global__ void rendezvous(Slot* slot,int n,int d,int G,int start,int count,U* err){
    for(int i=start;i<start+count;++i){
        publish(slot,n,d,G,i);
        __threadfence_system(); __syncthreads();
        if(!threadIdx.x) __hip_atomic_store(&slot[i].fence[d].ready,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        const int lane=threadIdx.x/64;
        if(lane<G && lane!=d){
            // Bounded wait for a peer on another GPU; propagate failures
            // to subsequent epochs so a late enqueue cannot stall the lab.
            const auto deadline=clock64()+guard;
            while(!__hip_atomic_load(&slot[i].fence[lane].ready,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)){
                if(clock64()>deadline){atomicOr(err,1u);break;}
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        check(slot,n,d,G,i,err);
        __syncthreads();
        if(__syncthreads_or(*err!=0)) return;
    }
}
struct Card { hipStream_t stream; hipEvent_t edge[steps]; U* bad; };
}
int main(){
    int count=0; OK(hipGetDeviceCount(&count)); if(count!=4)return 2;
    Card gpu[4];
    for(int d=0;d<4;++d){
        OK(hipSetDevice(d));hipDeviceProp_t prop{};OK(hipGetDeviceProperties(&prop,d));
        if(strncmp(prop.gcnArchName,"gfx906",6))return 2;
        auto& g=gpu[d];OK(hipStreamCreateWithFlags(&g.stream,hipStreamNonBlocking));
        for(auto& e:g.edge)OK(hipEventCreateWithFlags(&e,hipEventDisableTiming));
        OK(hipMalloc(&g.bad,sizeof(U)));OK(hipMemset(g.bad,0,sizeof(U)));
    }
    Slot* slots=nullptr; OK(hipHostMalloc(&slots,steps*sizeof(Slot),hipHostMallocPortable|hipHostMallocCoherent));
    for(int G:{2,4})for(int n:{0,1536,3072,7680,maxw})for(int span:{0,1,steps}){
        std::vector<double> points;
        for(int p=0;p<6;++p){
            memset(slots,0,steps*sizeof(Slot));
            std::atomic<int> workers{0};std::atomic<bool> go{false};
            std::vector<std::thread> tasks;
            if(span)for(int d=0;d<G;++d)tasks.emplace_back([&,d]{
                OK(hipSetDevice(d));auto& g=gpu[d];++workers;
                while(!go.load())std::this_thread::yield();
                for(int i=0;i<steps;i+=span){
                    rendezvous<<<1,block,0,g.stream>>>(slots,n,d,G,i,span,g.bad);
                    OK(hipGetLastError());
                }
                OK(hipStreamSynchronize(g.stream));
            });
            if(span)while(workers!=G)std::this_thread::yield();
            auto t=Clock::now();go=true;
            if(!span){
                for(int i=0;i<steps;++i){
                    for(int d=0;d<G;++d){
                        OK(hipSetDevice(d));auto& g=gpu[d];
                        send<<<1,block,0,g.stream>>>(slots,n,d,G,i);OK(hipGetLastError());
                        OK(hipEventRecord(g.edge[i],g.stream));
                    }
                    for(int d=0;d<G;++d){
                        OK(hipSetDevice(d));auto& g=gpu[d];
                        for(int peer=0;peer<G;++peer)if(peer!=d)OK(hipStreamWaitEvent(g.stream,gpu[peer].edge[i],0));
                        gather<<<1,block,0,g.stream>>>(slots,n,d,G,i,g.bad);OK(hipGetLastError());
                    }
                }
                for(int d=0;d<G;++d){OK(hipSetDevice(d));OK(hipStreamSynchronize(gpu[d].stream));}
            }
            for(auto& task:tasks)task.join();
            if(p)points.push_back(std::chrono::duration<double,std::micro>(Clock::now()-t).count()/steps);
            for(int d=0;d<G;++d){
                U bad;OK(hipSetDevice(d));OK(hipMemcpy(&bad,gpu[d].bad,sizeof(U),hipMemcpyDeviceToHost));
                if(bad){printf("fabric error gpu=%d span=%d words=%d bad=%u\n",d,span,n,bad);return 1;}
            }
        }
        std::sort(points.begin(),points.end());
        printf("fabric gpu=%d words=%d span=%d us=%.3f min=%.3f max=%.3f epochs=%d valid=1\n",G,n,span,points[2],points[0],points[4],steps);fflush(stdout);
    }
    OK(hipHostFree(slots));
    for(int d=0;d<4;++d){OK(hipSetDevice(d));auto& g=gpu[d]; for(auto& e:g.edge)OK(hipEventDestroy(e));OK(hipFree(g.bad));OK(hipStreamDestroy(g.stream));}
}
