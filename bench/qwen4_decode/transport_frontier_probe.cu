// Temporary architectural probe: the real 80-exchange schedule, not a model benchmark.
// Build with HIP gfx906 and the existing qwen4_ep4_exchange.cu. No runtime dispatch.
#include "strata/core/qwen4_ep4_exchange.hpp"
#include <cuda_runtime.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int Ranks=4,Phases=80,Threads=256,Stride=16,MaxChunks=16;
constexpr unsigned long long WaitNs=200000000ull;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
void ck(hipError_t x,const char* why){if(x!=hipSuccess)throw std::runtime_error(std::string(why)+": "+hipGetErrorString(x));}
template<class T> struct Peers {T* p[Ranks]{};};
unsigned mask_at(int phase){return phase%8==6?6u:15u;}
float payload(int seed,int phase,int rank,int word){return float((seed*47+phase*101+rank*313+word*17+(word/256)*29)%8192-4096);}

// Exactly one CTA owns each disjoint chunk, including its flags and error word.
// There is no CTA-to-CTA spin dependency. At most16 CTAs occupy a 60-CU card.
// The host checks both physical CU count and HIP's residency query before use.
//
// Two slots are safe ONLY because each phase is a separate kernel in the same
// ordered stream. Before rank r can overwrite slot(p) in phase(p+2), its full
// kernel(p+1) has finished. Its chunk acquire(p+1) observed every producer's
// publication(p+1), which follows completion of that producer's entire kernel(p).
// Thus every reader of slot(p) has completed. This does not claim safety for a
// persistent multi-phase kernel with only these per-chunk barriers.
// Destination order is a scheduling ablation only. Mailbox ownership, release,
// readiness acquisition, rank-sum arithmetic, and two-slot lifetime are unchanged.
// Each offset visits every destination exactly once; the rank+chunk variant also
// staggers simultaneous CTAs. No claim is made that PCIe serializes this order.
template<bool Pull,int DestinationOrder=0> __global__ __launch_bounds__(Threads) void chunk_exchange(
    const float* input,float* output,Peers<float> storage,Peers<unsigned> flags,
    Peers<unsigned> errors,const unsigned* control,int words,int chunks,int rank,
    int phase,unsigned mask,int omit_rank,int omit_phase,int error_poll_stride) {
    const int chunk=blockIdx.x,slot=phase&1;
    const int begin=words*chunk/chunks,end=words*(chunk+1)/chunks;
    __shared__ unsigned failed;
    if(threadIdx.x==0)failed=
        reinterpret_cast<const volatile unsigned*>(errors.p[rank])[chunk]|
        reinterpret_cast<const volatile unsigned*>(control)[1];
    __syncthreads();if(failed)return;
    const unsigned epoch=*reinterpret_cast<const volatile unsigned*>(control)+unsigned(phase)+1u;
    if(mask&(1u<<rank)) {
        for(int i=begin+int(threadIdx.x);i<end;i+=Threads) {
            const float value=input[i];
            if constexpr(Pull)reinterpret_cast<volatile float*>(storage.p[rank])[size_t(slot)*words+i]=value;
            else for(int offset=0;offset<Ranks;++offset) {
                const int d=DestinationOrder==0?offset:(rank+(DestinationOrder==2?chunk:0)+offset)&3;
                reinterpret_cast<volatile float*>(storage.p[d])[(size_t(slot)*Ranks+rank)*words+i]=value;
            }
        }
    }
    // Every writing lane releases its stores; the leader publishes only after
    // the local CTA rendezvous. Both source/inbox and flags are uncached VRAM.
    __threadfence_system();__syncthreads();
    if(threadIdx.x==0) {
        if(!(rank==omit_rank&&phase==omit_phase)) {
            const size_t at=(size_t(slot)*Ranks*chunks+rank*chunks+chunk)*Stride;
            for(int offset=0;offset<Ranks;++offset) {
                const int d=DestinationOrder==0?offset:(rank+(DestinationOrder==2?chunk:0)+offset)&3;
                reinterpret_cast<volatile unsigned*>(flags.p[d])[at]=epoch;
            }
            __threadfence_system();
        }
        const auto started=wall_clock64();unsigned polls=0;
        for(;;) {
            bool ready=true;
            for(int d=0;d<Ranks;++d) {
                const size_t at=(size_t(slot)*Ranks*chunks+d*chunks+chunk)*Stride;
                const unsigned seen=reinterpret_cast<const volatile unsigned*>(flags.p[rank])[at];
                if(seen>epoch){failed=8;break;}
                ready=ready&&seen==epoch;
            }
            if(failed||ready)break;
            // Ready flags are local UC reads on every iteration. Amortize
            // remote cancel/error polls; keep the local timeout unconditional.
            if((polls++&unsigned(error_poll_stride-1))==0) {
                if(reinterpret_cast<const volatile unsigned*>(control)[1]){failed=4;break;}
                for(int d=0;d<Ranks;++d)
                    if(reinterpret_cast<const volatile unsigned*>(errors.p[d])[chunk]){failed=16;break;}
            }
            if(failed)break;
            if((wall_clock64()-started)*40ull>WaitNs){failed=1;break;}
            __nanosleep(100);
        }
        if(failed)reinterpret_cast<volatile unsigned*>(errors.p[rank])[chunk]=failed;
        __threadfence_system();
    }
    __syncthreads();if(failed)return;
    // Post-acquire system fence + CTA rendezvous before uncached volatile reads.
    __threadfence_system();__syncthreads();
    for(int i=begin+int(threadIdx.x);i<end;i+=Threads) {
        float p[4]={0.f,0.f,0.f,0.f};
        for(int d=0;d<Ranks;++d)if(mask&(1u<<d)) {
            if constexpr(Pull)p[d]=reinterpret_cast<const volatile float*>(storage.p[d])[size_t(slot)*words+i];
            else p[d]=reinterpret_cast<const volatile float*>(storage.p[rank])[(size_t(slot)*Ranks+d)*words+i];
        }
        output[i]=__fadd_rn(__fadd_rn(p[0],p[1]),__fadd_rn(p[2],p[3]));
    }
}

// Whole-word reduce-scatter followed by owner broadcast, fused per chunk.
// Contributions travel only to owner=chunk%4. That owner sums in the original
// fixed rank order and broadcasts its reduced chunk to UC result mailboxes.
// Consumers copy their local UC mailbox to the ordinary cached caller output.
// This local copy avoids relying on remote writes invalidating caller caches.
// For mask15 remote payload/rank is1.5W rather than3W; mask6 gives1.125W/rank.
// Contribution and result flags are separate; both use monotonic slot epochs.
__global__ __launch_bounds__(Threads) void chunk_scatter(
    const float* input,float* output,Peers<float> storage,Peers<unsigned> flags,
    Peers<unsigned> errors,const unsigned* control,int words,int chunks,int rank,
    int phase,unsigned mask,int omit_rank,int omit_phase,int error_poll_stride) {
    const int chunk=blockIdx.x,owner=chunk%Ranks,slot=phase&1;
    const int begin=words*chunk/chunks,end=words*(chunk+1)/chunks;
    __shared__ unsigned failed;
    if(threadIdx.x==0)failed=reinterpret_cast<const volatile unsigned*>(errors.p[rank])[chunk]|
        reinterpret_cast<const volatile unsigned*>(control)[1];
    __syncthreads();if(failed)return;
    const unsigned epoch=*reinterpret_cast<const volatile unsigned*>(control)+unsigned(phase)+1u;
    if(mask&(1u<<rank))for(int i=begin+int(threadIdx.x);i<end;i+=Threads)
        reinterpret_cast<volatile float*>(storage.p[owner])[(size_t(slot)*Ranks+rank)*words+i]=input[i];
    __threadfence_system();__syncthreads();
    if(threadIdx.x==0) {
        if(!(rank==omit_rank&&phase==omit_phase)) {
            const size_t at=(size_t(slot)*Ranks*chunks+rank*chunks+chunk)*Stride;
            reinterpret_cast<volatile unsigned*>(flags.p[owner])[at]=epoch;
            __threadfence_system();
        }
        if(rank==owner) {
            const auto started=wall_clock64();unsigned polls=0;
            for(;;) {
                bool ready=true;
                for(int d=0;d<Ranks;++d) {
                    const size_t at=(size_t(slot)*Ranks*chunks+d*chunks+chunk)*Stride;
                    const unsigned seen=reinterpret_cast<const volatile unsigned*>(flags.p[rank])[at];
                    if(seen>epoch){failed=8;break;}ready=ready&&seen==epoch;
                }
                if(failed||ready)break;
                if((polls++&unsigned(error_poll_stride-1))==0) {
                    if(reinterpret_cast<const volatile unsigned*>(control)[1]){failed=4;break;}
                    for(int d=0;d<Ranks;++d)if(reinterpret_cast<const volatile unsigned*>(errors.p[d])[chunk]){failed=16;break;}
                }
                if(failed)break;
                if((wall_clock64()-started)*40ull>WaitNs){failed=1;break;}
                __nanosleep(100);
            }
            if(failed)reinterpret_cast<volatile unsigned*>(errors.p[rank])[chunk]=failed;
            __threadfence_system();
        }
    }
    __syncthreads();if(failed)return;
    __threadfence_system();__syncthreads();
    if(rank==owner) {
        for(int i=begin+int(threadIdx.x);i<end;i+=Threads) {
            float p[4]={};for(int d=0;d<Ranks;++d)if(mask&(1u<<d))
                p[d]=reinterpret_cast<const volatile float*>(storage.p[rank])[(size_t(slot)*Ranks+d)*words+i];
            const float value=__fadd_rn(__fadd_rn(p[0],p[1]),__fadd_rn(p[2],p[3]));
            for(int d=0;d<Ranks;++d)reinterpret_cast<volatile float*>(storage.p[d])[(size_t(2)*Ranks+slot)*words+i]=value;
        }
        __threadfence_system();__syncthreads();
        if(threadIdx.x==0) {
            const size_t at=(size_t(2)*Ranks*chunks+slot*chunks+chunk)*Stride;
            for(int d=0;d<Ranks;++d)reinterpret_cast<volatile unsigned*>(flags.p[d])[at]=epoch;
            __threadfence_system();
        }
    }
    if(threadIdx.x==0) {
        const auto started=wall_clock64();unsigned polls=0;const size_t at=(size_t(2)*Ranks*chunks+slot*chunks+chunk)*Stride;
        for(;;) {
            const unsigned seen=reinterpret_cast<const volatile unsigned*>(flags.p[rank])[at];
            if(seen>epoch){failed=8;break;}if(seen==epoch)break;
            if((polls++&unsigned(error_poll_stride-1))==0) {
                if(reinterpret_cast<const volatile unsigned*>(control)[1]){failed=4;break;}
                for(int d=0;d<Ranks;++d)if(reinterpret_cast<const volatile unsigned*>(errors.p[d])[chunk]){failed=16;break;}
            }
            if(failed)break;
            if((wall_clock64()-started)*40ull>WaitNs){failed=1;break;}
            __nanosleep(100);
        }
        if(failed)reinterpret_cast<volatile unsigned*>(errors.p[rank])[chunk]=failed;
        __threadfence_system();
    }
    __syncthreads();if(failed)return;
    __threadfence_system();__syncthreads();
    for(int i=begin+int(threadIdx.x);i<end;i+=Threads)
        output[i]=reinterpret_cast<const volatile float*>(storage.p[rank])[(size_t(2)*Ranks+slot)*words+i];
}

struct Sample {double body_us=0,host_us=0;};
struct Probe {
    int mode,t,words,chunks,error_poll_stride,omit_rank=-1,omit_phase=-1;
    unsigned epoch=0;
    std::array<hipStream_t,Ranks> stream{};
    std::array<hipGraph_t,Ranks> graph{};
    std::array<hipGraphExec_t,Ranks> exec{};
    std::array<hipEvent_t,Ranks> start{},end{};
    Peers<float> storage;
    Peers<unsigned> flags,errors;
    std::array<float*,Ranks> input{},output{};
    std::array<unsigned*,Ranks> device_control{};
    unsigned* control=nullptr;
    std::unique_ptr<strata::core::Qwen4EP4Exchange> baseline;
    explicit Probe(int m,int tokens,int width,int c,int poll_stride,int omit=-1,int phase=-1):
        mode(m),t(tokens),words(tokens*width),chunks(c),error_poll_stride(poll_stride),omit_rank(omit),omit_phase(phase) {
        need(chunks>=1&&chunks<=MaxChunks&&words%chunks==0,"bounded integral chunks");
        need(error_poll_stride>=1&&error_poll_stride<=256&&!(error_poll_stride&(error_poll_stride-1)),"power-of-two error poll stride");
        ck(hipHostMalloc(reinterpret_cast<void**>(&control),64,hipHostMallocMapped|hipHostMallocPortable|hipHostMallocCoherent),"control");
        std::fill(control,control+16,0u);
        for(int d=0;d<Ranks;++d) {
            ck(hipSetDevice(d),"select");hipDeviceProp_t prop{};ck(hipGetDeviceProperties(&prop,d),"properties");
            need(std::string(prop.gcnArchName).find("gfx906")==0&&prop.multiProcessorCount>=chunks,"gfx906 resident CTA budget");
            int active=0;
            if(mode==1)ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,chunk_exchange<false,0>,Threads,0),"push residency");
            if(mode==4)ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,chunk_exchange<false,1>,Threads,0),"push cyclic residency");
            if(mode==5)ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,chunk_exchange<false,2>,Threads,0),"push rank-chunk residency");
            if(mode==2)ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,chunk_exchange<true>,Threads,0),"pull residency");
            if(mode==3)ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,chunk_scatter,Threads,0),"scatter residency");
            if(mode)need(active>=1&&active*prop.multiProcessorCount>=chunks,"all transport CTAs resident");
            ck(hipStreamCreateWithFlags(&stream[d],hipStreamNonBlocking),"stream");
            ck(hipEventCreate(&start[d]),"start event");ck(hipEventCreate(&end[d]),"end event");
            ck(hipHostGetDevicePointer(reinterpret_cast<void**>(&device_control[d]),control,0),"control alias");
            for(int peer=0;peer<Ranks;++peer)if(peer!=d) {
                int can=0;ck(hipDeviceCanAccessPeer(&can,d,peer),"peer query");need(can,"direct peers");
                const auto e=hipDeviceEnablePeerAccess(peer,0);
                if(e==hipErrorPeerAccessAlreadyEnabled)(void)hipGetLastError();else ck(e,"peer enable");
            }
            ck(hipMalloc(reinterpret_cast<void**>(&input[d]),size_t(Phases)*words*4),"input");
            ck(hipMalloc(reinterpret_cast<void**>(&output[d]),size_t(Phases)*words*4),"output");
            if(mode) {
                const size_t data_words=size_t(2)*words*(mode==3?Ranks+1:mode==2?1:Ranks);
                ck(hipExtMallocWithFlags(reinterpret_cast<void**>(&storage.p[d]),data_words*4,hipDeviceMallocUncached),"uncached data");
                const size_t flag_words=size_t(2)*(Ranks+(mode==3?1:0))*chunks*Stride;
                ck(hipExtMallocWithFlags(reinterpret_cast<void**>(&flags.p[d]),(flag_words+chunks)*4,hipDeviceMallocUncached),"uncached flags and errors");
                errors.p[d]=flags.p[d]+flag_words;
                ck(hipMemset(storage.p[d],0,data_words*4),"data clear");
                ck(hipMemset(flags.p[d],0,flag_words*4),"flags clear");ck(hipMemset(errors.p[d],0,chunks*4),"errors clear");
            }
            ck(hipDeviceSynchronize(),"allocation join");
        }
        if(!mode) {
            baseline=std::make_unique<strata::core::Qwen4EP4Exchange>();std::array<void*,Ranks> ss{};
            for(int d=0;d<Ranks;++d)ss[d]=stream[d];std::string e;
            need(baseline->init(ss,words/2048,Phases,e),e.c_str());
        }
        for(int d=0;d<Ranks;++d) {
            ck(hipSetDevice(d),"capture device");ck(hipStreamBeginCapture(stream[d],hipStreamCaptureModeThreadLocal),"capture begin");
            for(int p=0;p<Phases;++p) {
                auto* x=input[d]+size_t(p)*words;auto* y=output[d]+size_t(p)*words;
                if(!mode){std::string e;need(baseline->record(d,p,words/2048,mask_at(p),x,y,e),e.c_str());}
                else if(mode==1)chunk_exchange<false><<<chunks,Threads,0,stream[d]>>>(x,y,storage,flags,errors,device_control[d],words,chunks,d,p,mask_at(p),omit_rank,omit_phase,error_poll_stride);
                else if(mode==4)chunk_exchange<false,1><<<chunks,Threads,0,stream[d]>>>(x,y,storage,flags,errors,device_control[d],words,chunks,d,p,mask_at(p),omit_rank,omit_phase,error_poll_stride);
                else if(mode==5)chunk_exchange<false,2><<<chunks,Threads,0,stream[d]>>>(x,y,storage,flags,errors,device_control[d],words,chunks,d,p,mask_at(p),omit_rank,omit_phase,error_poll_stride);
                else if(mode==2)chunk_exchange<true><<<chunks,Threads,0,stream[d]>>>(x,y,storage,flags,errors,device_control[d],words,chunks,d,p,mask_at(p),omit_rank,omit_phase,error_poll_stride);
                else chunk_scatter<<<chunks,Threads,0,stream[d]>>>(x,y,storage,flags,errors,device_control[d],words,chunks,d,p,mask_at(p),omit_rank,omit_phase,error_poll_stride);
            }
            ck(hipStreamEndCapture(stream[d],&graph[d]),"capture end");
            ck(hipGraphInstantiate(&exec[d],graph[d],nullptr,nullptr,0),"graph instantiate");
        }
        if(!mode){std::string e;need(baseline->seal(e),e.c_str());}
    }
    ~Probe() {
        if(control)__atomic_store_n(control+1,1u,__ATOMIC_SEQ_CST);
        bool joined=true;
        for(int d=0;d<Ranks;++d){if(hipSetDevice(d)!=hipSuccess||hipStreamSynchronize(stream[d])!=hipSuccess)joined=false;}
        if(!joined){std::fputs("transport: common drain failed; retain peer allocations until exit\n",stderr);return;}
        for(int d=0;d<Ranks;++d){(void)hipSetDevice(d);if(exec[d])(void)hipGraphExecDestroy(exec[d]);if(graph[d])(void)hipGraphDestroy(graph[d]);}
        baseline.reset();
        for(int d=0;d<Ranks;++d) {
            (void)hipSetDevice(d);for(void* p:{static_cast<void*>(input[d]),static_cast<void*>(output[d]),static_cast<void*>(storage.p[d]),static_cast<void*>(flags.p[d])})if(p)(void)hipFree(p);
            if(start[d])(void)hipEventDestroy(start[d]);if(end[d])(void)hipEventDestroy(end[d]);if(stream[d])(void)hipStreamDestroy(stream[d]);
        }
        if(control)(void)hipHostFree(control);
    }
    void bind(int seed) {
        std::vector<float> x(size_t(Phases)*words);
        for(int d=0;d<Ranks;++d) {
            for(int p=0;p<Phases;++p)for(int i=0;i<words;++i)x[size_t(p)*words+i]=payload(seed,p,d,i);
            ck(hipSetDevice(d),"bind device");ck(hipMemcpy(input[d],x.data(),x.size()*4,hipMemcpyHostToDevice),"input bind");
            ck(hipMemset(output[d],0xff,x.size()*4),"poison outputs");
        }
    }
    bool run(Sample& sample,bool cancellation=false) {
        const auto before=std::chrono::steady_clock::now();std::string error;
        if(!mode)need(baseline->begin(error),error.c_str());
        else {
            for(int d=0;d<Ranks;++d){ck(hipSetDevice(d),"begin device");ck(hipStreamSynchronize(stream[d]),"begin drain");}
            need(epoch<0xffff0000u,"epoch exhaustion");control[0]=epoch;epoch+=Phases;__atomic_thread_fence(__ATOMIC_SEQ_CST);
        }
        for(int d=0;d<Ranks;++d) {
            ck(hipSetDevice(d),"run device");ck(hipEventRecord(start[d],stream[d]),"start");
            ck(hipGraphLaunch(exec[d],stream[d]),"launch");ck(hipEventRecord(end[d],stream[d]),"end");
        }
        std::thread cancel;
        if(cancellation)cancel=std::thread([&]{std::this_thread::sleep_for(std::chrono::milliseconds(10));__atomic_store_n(control+1,1u,__ATOMIC_SEQ_CST);});
        bool okay=true;
        if(!mode)okay=baseline->finish(error);
        else {
            for(int d=0;d<Ranks;++d){ck(hipSetDevice(d),"finish device");ck(hipStreamSynchronize(stream[d]),"finish drain");}
            const unsigned expected=control[0]+Phases;
            for(int d=0;d<Ranks;++d) {
                ck(hipSetDevice(d),"witness device");const size_t flag_words=size_t(Ranks+(mode==3?2:0))*chunks*Stride;
                std::vector<unsigned> f(flag_words+chunks);
                ck(hipMemcpy(f.data(),flags.p[d]+size_t((Phases-1)&1)*Ranks*chunks*Stride,f.size()*4,hipMemcpyDeviceToHost),"final witness");
                if(mode==3)for(int c=0;c<chunks;++c)okay=okay&&f[(size_t(Ranks+((Phases-1)&1))*chunks+c)*Stride]==expected;
                else for(int r=0;r<Ranks;++r)for(int c=0;c<chunks;++c)okay=okay&&f[(r*chunks+c)*Stride]==expected;
                for(int c=0;c<chunks;++c)okay=okay&&f[flag_words+c]==0;
            }
            okay=okay&&!__atomic_load_n(control+1,__ATOMIC_ACQUIRE);
        }
        if(cancel.joinable())cancel.join();
        sample.host_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-before).count();
        for(int d=0;d<Ranks;++d){ck(hipSetDevice(d),"event device");float ms=0;ck(hipEventElapsedTime(&ms,start[d],end[d]),"elapsed");sample.body_us=std::max(sample.body_us,double(ms)*1000.);}
        return okay;
    }
    void verify(int seed) {
        std::vector<float> got(size_t(Phases)*words);
        for(int d=0;d<Ranks;++d) {
            ck(hipSetDevice(d),"verify device");ck(hipMemcpy(got.data(),output[d],got.size()*4,hipMemcpyDeviceToHost),"all-phase outputs");
            for(int p=0;p<Phases;++p)for(int i=0;i<words;++i) {
                float x[4]={};for(int r=0;r<Ranks;++r)if(mask_at(p)&(1u<<r))x[r]=payload(seed,p,r,i);
                const float expected=(x[0]+x[1])+(x[2]+x[3]);
                if(got[size_t(p)*words+i]!=expected)throw std::runtime_error("own payload differs rank="+std::to_string(d)+" phase="+std::to_string(p)+" word="+std::to_string(i));
            }
        }
    }
};
const char* name(int m){return m==0?"current-four-node":m==1?"chunk-push":m==2?"chunk-pull":m==3?"chunk-reduce-scatter":m==4?"chunk-push-cyclic-rank":"chunk-push-cyclic-rank-chunk";}
double percentile(std::vector<double> a,double q){std::sort(a.begin(),a.end());return a[std::min(a.size()-1,size_t(q*double(a.size()-1)))];}
}
int main(int argc,char** argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        const int cycles=argc>1?std::stoi(argv[1]):8,width=argc>2?std::stoi(argv[2]):2048,chunks=argc>3?std::stoi(argv[3]):8;
        const int error_poll_stride=argc>4?std::stoi(argv[4]):1;
        need(cycles>=3&&cycles<=64&&(width==2048||width==8192)&&chunks>=1&&chunks<=MaxChunks&&error_poll_stride>=1&&error_poll_stride<=256&&!(error_poll_stride&(error_poll_stride-1)),"usage: probe [cycles3..64] [row_width2048|8192] [chunks1..16] [error_poll_stride power-of-two1..256]");
        std::printf("{\"kind\":\"control_policy\",\"error_poll_stride\":%d,\"local_ready_each_iteration\":true,\"timeout_each_iteration\":true,\"initial_cancel_each_phase\":true}\n",error_poll_stride);
        int count=0;ck(hipGetDeviceCount(&count),"device count");need(count==4,"exactly four exclusive devices");
        std::printf("{\"kind\":\"identity\",\"phases\":80,\"row_width\":%d,\"chunks\":%d,\"threads\":256,\"all4_barrier\":true,\"qsa_mask6_phases\":10,\"two_slots\":true,\"separate_kernel_each_phase\":true,\"full_model_claim\":false,\"production_dispatch_changed\":false}\n",width,chunks);
        for(int d=0;d<Ranks;++d) {
            ck(hipSetDevice(d),"inventory device");hipDeviceProp_t prop{};ck(hipGetDeviceProperties(&prop,d),"inventory properties");
            int push=0,pull=0,scatter=0,cyclic=0,rank_chunk=0;ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&push,chunk_exchange<false>,Threads,0),"inventory push occupancy");
            ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&pull,chunk_exchange<true>,Threads,0),"inventory pull occupancy");
            ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&scatter,chunk_scatter,Threads,0),"inventory scatter occupancy");
            ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&cyclic,chunk_exchange<false,1>,Threads,0),"inventory cyclic occupancy");
            ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&rank_chunk,chunk_exchange<false,2>,Threads,0),"inventory rank-chunk occupancy");
            std::printf("{\"kind\":\"cyclic_occupancy\",\"rank\":%d,\"cyclic_blocks_per_CU\":%d,\"rank_chunk_blocks_per_CU\":%d}\n",d,cyclic,rank_chunk);
            std::printf("{\"kind\":\"gpu\",\"rank\":%d,\"name\":\"%s\",\"arch\":\"%s\",\"CU\":%d,\"HBM_bytes\":%zu,\"push_max_resident_blocks_per_CU\":%d,\"pull_max_resident_blocks_per_CU\":%d,\"scatter_max_resident_blocks_per_CU\":%d}\n",d,prop.name,prop.gcnArchName,prop.multiProcessorCount,prop.totalGlobalMem,push,pull,scatter);
        }
        for(int t:{2,3,8}) {
            std::array<std::unique_ptr<Probe>,6> p;for(int m=0;m<6;++m)p[m]=std::make_unique<Probe>(m,t,width,chunks,error_poll_stride);
            for(int m=0;m<6;++m){for(int seed:{19,71,19}){p[m]->bind(seed);Sample s;need(p[m]->run(s),"own complete window");p[m]->verify(seed);}std::printf("{\"kind\":\"own_payload_gate\",\"mode\":\"%s\",\"T\":%d,\"AB_A_rebind\":true,\"all80_phases_all4_ranks_all_words\":true,\"monotonic_epoch\":true}\n",name(m),t);}
            std::array<std::vector<double>,6> body,host;
            for(int cycle=0;cycle<cycles;++cycle)for(int m:{0,1,4,5,2,3,3,2,5,4,1,0}) {
                Sample s;need(p[m]->run(s),"timed complete window");body[m].push_back(s.body_us);host[m].push_back(s.host_us);
                std::printf("{\"kind\":\"sample\",\"T\":%d,\"cycle\":%d,\"mode\":\"%s\",\"body_us\":%.6f,\"complete_host_us\":%.6f}\n",t,cycle,name(m),s.body_us,s.host_us);
            }
            for(int m=0;m<6;++m){p[m]->verify(19);std::printf("{\"kind\":\"cost\",\"mode\":\"%s\",\"T\":%d,\"samples\":%zu,\"body_p50_us\":%.6f,\"body_p95_us\":%.6f,\"host_p50_us\":%.6f,\"host_p95_us\":%.6f}\n",name(m),t,body[m].size(),percentile(body[m],.5),percentile(body[m],.95),percentile(host[m],.5),percentile(host[m],.95));}
        }
        for(int m:{1,2,3,4,5}) {
            for(bool cancel:{false,true}) {
                Probe broken(m,3,width,chunks,error_poll_stride,3,20);broken.bind(23);Sample s;
                need(!broken.run(s,cancel),"omitted-rank publication must reject");need(s.host_us<1500000.,"fault drain bounded to1.5s");
                std::printf("{\"kind\":\"fault_gate\",\"mode\":\"%s\",\"rank\":3,\"phase\":20,\"cancel\":%s,\"common_drain_before_free\":true,\"complete_host_us\":%.6f}\n",name(m),cancel?"true":"false",s.host_us);
            }
            Probe restored(m,3,width,chunks,error_poll_stride);restored.bind(91);Sample s;need(restored.run(s),"recreated arena must work");restored.verify(91);
            std::printf("{\"kind\":\"recreate_gate\",\"mode\":\"%s\",\"fresh_arena_payload_exact\":true}\n",name(m));
        }
        std::puts("{\"kind\":\"closure\",\"status\":\"PASS_TRANSPORT_FRONTIER\",\"model_compute\":false,\"AgentOps_qualified\":false}");
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"transport_frontier_probe: %s\n",e.what());return 1;}
}
