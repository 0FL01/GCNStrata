#include "strata/core/qwen4_ep4_exchange.hpp"
#include <cuda_runtime.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <limits>
#include <vector>

namespace strata::core {
namespace {
constexpr int Ranks=4, Width=2048, FlagStride=16;
constexpr int PushChunks=8,PushThreads=256;
constexpr unsigned long long WaitNs=5000000000ull;
struct Targets { uint32_t* at[Ranks]{}; };
bool check(cudaError_t value,const char* operation,std::string& error) {
    if(value==cudaSuccess)return true;
    error=std::string("EP4 exchange ")+operation+": "+cudaGetErrorString(value);return false;
}
bool reject(const char* why,std::string& error) {error=std::string("EP4 exchange: ")+why;return false;}
__global__ void publish(const uint32_t* input,Targets destination,int words) {
    for(int i=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);i<words;i+=int(gridDim.x)*int(blockDim.x)) {
        const uint32_t value=input[i];
        for(int d=0;d<Ranks;++d)reinterpret_cast<volatile uint32_t*>(destination.at[d])[i]=value;
    }
    // Every sending CTA releases its writes before the later signal kernel.
    __threadfence_system();
}
__global__ void signal(Targets destination,const uint32_t* control,int phase) {
    const uint32_t expected=*reinterpret_cast<const volatile uint32_t*>(control)+uint32_t(phase)+1u;
    __threadfence_system();
    for(int d=0;d<Ranks;++d)*reinterpret_cast<volatile uint32_t*>(destination.at[d])=expected;
    __threadfence_system();
}
__global__ void acquire(Targets source,uint32_t* control,int rank,int phase) {
    const uint32_t expected=*reinterpret_cast<const volatile uint32_t*>(control)+uint32_t(phase)+1u;
    const auto started=wall_clock64();
    uint32_t failure=0;
    for(;;) {
        if(*reinterpret_cast<const volatile uint32_t*>(control+1)){failure=4;break;}
        bool ready=true;
        for(int d=0;d<Ranks;++d) {
            const uint32_t seen=*reinterpret_cast<const volatile uint32_t*>(source.at[d]);
            if(seen>expected){failure=8;break;}
            ready=ready&&seen==expected;
        }
        if(failure||ready)break;
        if((wall_clock64()-started)*40ull>WaitNs){failure=1;break;}
        __nanosleep(100);
    }
    if(failure)*reinterpret_cast<volatile uint32_t*>(control+2+rank)=failure;
    __threadfence_system();
}
__global__ void reduce(const uint32_t* inbox,float* output,int words,size_t pitch,unsigned mask,
                       const uint32_t* control,int rank) {
    if(*reinterpret_cast<const volatile uint32_t*>(control+2+rank))return;
    for(int i=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);i<words;i+=int(gridDim.x)*int(blockDim.x)) {
        float p[4]={0.f,0.f,0.f,0.f};
        for(int d=0;d<Ranks;++d)if(mask&(1u<<d))
            p[d]=__uint_as_float(reinterpret_cast<const volatile uint32_t*>(inbox)[size_t(d)*pitch+size_t(i)]);
        output[i]=__fadd_rn(__fadd_rn(p[0],p[1]),__fadd_rn(p[2],p[3]));
    }
}
}
namespace {
// Every chunk has one CTA on each rank; no CTA waits on another CTA on the
// same card. The admission query below guarantees capacity for all8 CTAs.
// Each phase remains a separate ordered kernel. Before slot(p) can be reused
// in p+2, kernel(p+1) acquired publications from every rank. Each publication
// followed that rank's entire kernel(p), so every old reader has completed.
__global__ __launch_bounds__(PushThreads) void chunk_push(
    const uint32_t* input,Targets data,Targets sent,Targets seen,Targets errors,
    const uint32_t* inbox,float* output,uint32_t* control,int rank,int phase,
    int words,size_t pitch,unsigned mask) {
    const int chunk=blockIdx.x,begin=words*chunk/PushChunks,end=words*(chunk+1)/PushChunks;
    __shared__ uint32_t failure;
    if(threadIdx.x==0)failure=reinterpret_cast<const volatile uint32_t*>(errors.at[rank])[chunk]|
        reinterpret_cast<const volatile uint32_t*>(control)[1];
    __syncthreads();if(failure)return;
    const uint32_t expected=*reinterpret_cast<const volatile uint32_t*>(control)+uint32_t(phase)+1u;
    if(mask&(1u<<rank))for(int i=begin+int(threadIdx.x);i<end;i+=PushThreads) {
        const uint32_t value=input[i];
        for(int d=0;d<Ranks;++d)reinterpret_cast<volatile uint32_t*>(data.at[d])[i]=value;
    }
    __threadfence_system();__syncthreads();
    if(threadIdx.x==0) {
        for(int d=0;d<Ranks;++d)reinterpret_cast<volatile uint32_t*>(sent.at[d])[chunk*FlagStride]=expected;
        __threadfence_system();const auto started=wall_clock64();
        for(;;) {
            bool ready=true;
            for(int d=0;d<Ranks;++d) {
                const uint32_t value=reinterpret_cast<const volatile uint32_t*>(seen.at[d])[chunk*FlagStride];
                if(value>expected){failure=8;break;}ready=ready&&value==expected;
            }
            if(failure||ready)break;
            if(reinterpret_cast<const volatile uint32_t*>(control)[1]){failure=4;break;}
            for(int d=0;d<Ranks;++d)if(reinterpret_cast<const volatile uint32_t*>(errors.at[d])[chunk]){failure=16;break;}
            if(failure)break;
            if((wall_clock64()-started)*40ull>WaitNs){failure=1;break;}
            __nanosleep(100);
        }
        if(failure)reinterpret_cast<volatile uint32_t*>(errors.at[rank])[chunk]=failure;
        __threadfence_system();
    }
    __syncthreads();if(failure)return;
    __threadfence_system();__syncthreads();
    for(int i=begin+int(threadIdx.x);i<end;i+=PushThreads) {
        float p[4]={0.f,0.f,0.f,0.f};
        for(int d=0;d<Ranks;++d)if(mask&(1u<<d))
            p[d]=__uint_as_float(reinterpret_cast<const volatile uint32_t*>(inbox)[size_t(d)*pitch+i]);
        output[i]=__fadd_rn(__fadd_rn(p[0],p[1]),__fadd_rn(p[2],p[3]));
    }
}
}
struct Qwen4EP4Exchange::Impl {
    std::array<cudaStream_t,4> stream{};
    std::array<uint32_t*,4> inbox{},ready{};
    std::array<uint32_t*,4> device_control{};
    std::array<int,4> next_phase{};
    std::vector<unsigned> phase_mask;
    uint32_t* control=nullptr; // mapped: base epoch, cancel, per-rank failure
    int capacity=0,phases=0,tokens=0;
    uint64_t generation=0;
    bool flight=false,initialized=false,sealed=false,bulk_dma=false,chunked=false;
    size_t ready_words=size_t(2)*Ranks*FlagStride;
    std::atomic<bool> failed{false};
    ~Impl() {
        if(control){__atomic_store_n(control+1,1u,__ATOMIC_SEQ_CST);std::atomic_thread_fence(std::memory_order_seq_cst);}
        bool joined=true;
        // These allocations are peer destinations. Drain EVERY sender before
        // freeing ANY recipient, including on partial initialization/failure.
        for(int d=0;d<Ranks;++d) {
            if(cudaSetDevice(d)!=cudaSuccess){joined=false;continue;}
            if(stream[d]&&cudaStreamSynchronize(stream[d])!=cudaSuccess)joined=false;
        }
        if(!joined) {
            std::fprintf(stderr,"EP4 exchange: common drain failed; peer-visible allocations retained until process exit\n");
            return;
        }
        for(int d=0;d<Ranks;++d) {
            if(cudaSetDevice(d)!=cudaSuccess)continue;
            if(inbox[d])(void)cudaFree(inbox[d]);
            if(ready[d])(void)cudaFree(ready[d]);
        }
        if(control)(void)cudaFreeHost(control);
    }
};
Qwen4EP4Exchange::Qwen4EP4Exchange()=default;
Qwen4EP4Exchange::~Qwen4EP4Exchange()=default;
bool Qwen4EP4Exchange::init(const std::array<void*,4>& streams,int capacity,int phases,std::string& error,bool bulk_dma,Transport transport) {
    if(p_)return reject("already initialized",error);
    bool phase_admitted=phases>=2&&phases<=82&&!(phases&1);
#if defined(STRATA_NEURON_SHARD_PROBE)
    // Component probe: exactly one MoE output reduction; product admission is unchanged.
    phase_admitted=phase_admitted||phases==1;
#endif
    if(capacity<1||capacity>512||!phase_admitted)return reject("capacity/phase admission",error);
    if(transport!=Transport::Baseline&&transport!=Transport::ChunkPush8)return reject("unknown transport",error);
    for(void* s:streams)if(!s)return reject("all four ordered streams required",error);
    auto p=std::make_unique<Impl>();p->capacity=capacity;p->phases=phases;p->bulk_dma=bulk_dma;p->phase_mask.assign(size_t(phases),~0u);
    p->chunked=transport==Transport::ChunkPush8&&capacity<=8;
    if(p->chunked)p->ready_words=size_t(2)*Ranks*PushChunks*FlagStride+PushChunks;
    int count=0;if(!check(cudaGetDeviceCount(&count),"device count",error)||count!=4)return reject("exactly four visible devices required",error);
    if(!check(hipHostMalloc(reinterpret_cast<void**>(&p->control),64,
                           hipHostMallocMapped|hipHostMallocPortable|hipHostMallocCoherent),"coherent control allocation",error))return false;
    for(int i=0;i<16;++i)p->control[i]=0;
    for(int d=0;d<Ranks;++d) {
        if(!check(cudaSetDevice(d),"select device",error))return false;
        p->stream[d]=reinterpret_cast<cudaStream_t>(streams[d]);
        if(p->chunked) {
            hipDeviceProp_t prop{};int resident=0;
            if(!check(hipGetDeviceProperties(&prop,d),"chunk device properties",error)||
               !check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&resident,chunk_push,PushThreads,0),"chunk residency",error))return false;
            if(std::string(prop.gcnArchName).find("gfx906")!=0||resident<1||prop.multiProcessorCount<PushChunks)
                return reject("all8 chunk CTAs must fit on exclusive gfx906",error);
        }
        if(!check(hipHostGetDevicePointer(reinterpret_cast<void**>(&p->device_control[d]),p->control,0),"control device alias",error))return false;
        for(int peer=0;peer<Ranks;++peer)if(peer!=d) {
            int can=0;if(!check(cudaDeviceCanAccessPeer(&can,d,peer),"peer access query",error)||!can)return reject("direct peer access required",error);
            const auto e=cudaDeviceEnablePeerAccess(peer,0);
            if(e==cudaErrorPeerAccessAlreadyEnabled)(void)cudaGetLastError();else if(!check(e,"peer access enable",error))return false;
        }
        if(!check(hipExtMallocWithFlags(reinterpret_cast<void**>(&p->inbox[d]),inbox_bytes(capacity),hipDeviceMallocUncached),"uncached inbox",error)||
           !check(hipExtMallocWithFlags(reinterpret_cast<void**>(&p->ready[d]),p->ready_words*4,hipDeviceMallocUncached),"uncached ready",error)||
           !check(cudaMemset(p->inbox[d],0,inbox_bytes(capacity)),"inbox clear",error)||
           !check(cudaMemset(p->ready[d],0,p->ready_words*4),"ready clear",error)||
           !check(cudaDeviceSynchronize(),"default-to-ordered initialization join",error))return false;
    }
    p->initialized=true;p_=std::move(p);return true;
}
bool Qwen4EP4Exchange::record(int rank,int phase,int tokens,unsigned mask,const float* partial,float* output,std::string& error) {
    const auto bad=[&](const char* why){if(p_)p_->failed=true;return reject(why,error);};
    if(!p_||!p_->initialized||p_->failed||p_->sealed||p_->flight||rank<0||rank>=Ranks||phase<0||phase>=p_->phases||
       tokens<1||tokens>p_->capacity||(mask&~15u)||!output||((mask&(1u<<rank))&&!partial)||partial==output)return bad("record admission");
    auto& p=*p_;if(!check(cudaSetDevice(rank),"record device",error)){p.failed=true;return false;}
    cudaStreamCaptureStatus capture=cudaStreamCaptureStatusNone;
    if(!check(cudaStreamIsCapturing(p.stream[rank],&capture),"capture status",error)){p.failed=true;return false;}
    if(capture!=cudaStreamCaptureStatusActive)return bad("record requires an active graph capture");
    if(phase!=p.next_phase[rank]||(p.tokens&&p.tokens!=tokens)||
       (p.phase_mask[size_t(phase)]!=~0u&&p.phase_mask[size_t(phase)]!=mask))return bad("inconsistent or incomplete capture schedule");
    p.tokens=tokens;p.phase_mask[size_t(phase)]=mask;
    const int slot=phase&1,words=tokens*Width;
    const size_t pitch=size_t(p.capacity)*Width,slot_words=Ranks*pitch;
    Targets data{},sent{},seen{},errors{};const int chunks=p.chunked?PushChunks:1;
    for(int d=0;d<Ranks;++d) {
        data.at[d]=p.inbox[d]+size_t(slot)*slot_words+size_t(rank)*pitch;
        sent.at[d]=p.ready[d]+(slot*Ranks+rank)*chunks*FlagStride;
        seen.at[d]=p.ready[rank]+(slot*Ranks+d)*chunks*FlagStride;
        if(p.chunked)errors.at[d]=p.ready[d]+size_t(2)*Ranks*PushChunks*FlagStride;
    }
    const int blocks=std::min(64,(words+255)/256);
    if(p.chunked) {
        chunk_push<<<PushChunks,PushThreads,0,p.stream[rank]>>>(reinterpret_cast<const uint32_t*>(partial),data,sent,seen,errors,
            p.inbox[rank]+size_t(slot)*slot_words,output,p.device_control[rank],rank,phase,words,pitch,mask);
    }else {
    if(mask&(1u<<rank)) {
        if(p.bulk_dma&&tokens>8) {
            // PeerAsync bypassed capture on the pinned HIP implementation.
            // Ordinary D2D copies on the source stream produce graph nodes;
            // the caller admits their exact inventory before any replay.
            for(int d=0;d<Ranks;++d)if(!check(cudaMemcpyAsync(data.at[d],partial,
                    size_t(words)*sizeof(uint32_t),cudaMemcpyDeviceToDevice,p.stream[rank]),
                    "captured bulk publish",error)){p.failed=true;return false;}
        } else publish<<<blocks,256,0,p.stream[rank]>>>(reinterpret_cast<const uint32_t*>(partial),data,words);
    }
    signal<<<1,1,0,p.stream[rank]>>>(sent,p.device_control[rank],phase);
    acquire<<<1,1,0,p.stream[rank]>>>(seen,p.device_control[rank],rank,phase);
    reduce<<<blocks,256,0,p.stream[rank]>>>(p.inbox[rank]+size_t(slot)*slot_words,output,words,pitch,mask,p.device_control[rank],rank);
    }
    if(!check(cudaGetLastError(),"phase launch",error)){p.failed=true;return false;}
    ++p.next_phase[rank];return true;
}
bool Qwen4EP4Exchange::seal(std::string& error) {
    if(!p_||p_->failed||p_->sealed||p_->flight)return reject("seal admission",error);
    auto& p=*p_;
    for(int d=0;d<Ranks;++d) {
        if(p.next_phase[d]!=p.phases){p.failed=true;return reject("incomplete phase capture",error);}
        if(!check(cudaSetDevice(d),"seal device",error)){p.failed=true;return false;}
        cudaStreamCaptureStatus capture=cudaStreamCaptureStatusNone;
        if(!check(cudaStreamIsCapturing(p.stream[d],&capture),"seal capture status",error)){p.failed=true;return false;}
        if(capture!=cudaStreamCaptureStatusNone){p.failed=true;return reject("seal requires ended graph captures",error);}
    }
    p.sealed=true;return true;
}
bool Qwen4EP4Exchange::begin(std::string& error) {
    if(!p_||!p_->initialized||p_->failed||!p_->sealed||p_->flight)return reject("begin requires sealed schedule and drained previous replay",error);
    auto& p=*p_;
    // Epoch values are NEVER recycled, including after RESET. The last legal
    // generation must leave room for every phase's +1 in uint32 arithmetic.
    if(p.generation>=uint64_t(std::numeric_limits<uint32_t>::max())/uint64_t(p.phases)){p.failed=true;return reject("epoch exhausted; recreate drained arena",error);}
    const uint64_t base=p.generation*uint64_t(p.phases);
    for(int d=0;d<Ranks;++d) {
        if(!check(cudaSetDevice(d),"begin device",error)||!check(cudaStreamSynchronize(p.stream[d]),"begin drain",error)){p.failed=true;return false;}
    }
    if(p.failed.load(std::memory_order_acquire))return reject("cancelled during begin drain",error);
    // Cancellation is terminal for this arena. Never clear its atomic host
    // word in begin(): a concurrent cancel must not be lost between the
    // initial admission and graph submission. GPU polling remains coherent.
    for(int i=2;i<6;++i)p.control[i]=0;
    p.control[0]=uint32_t(base);std::atomic_thread_fence(std::memory_order_seq_cst);
    ++p.generation;p.flight=true;return true;
}
bool Qwen4EP4Exchange::finish(std::string& error) {
    if(!p_||!p_->flight)return reject("finish without replay",error);
    auto& p=*p_;bool ok=true;
    for(int d=0;d<Ranks;++d) {
        if(!check(cudaSetDevice(d),"finish device",error)){ok=false;continue;}
        if(!check(cudaStreamSynchronize(p.stream[d]),"finish drain",error))ok=false;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);p.flight=false;
    for(int d=0;d<Ranks;++d)if(p.control[2+d]){error="EP4 exchange rank "+std::to_string(d)+" failure "+std::to_string(p.control[2+d]);ok=false;}
    const uint32_t expected=p.control[0]+uint32_t(p.phases);
    if(ok)for(int d=0;d<Ranks;++d) {
        if(!check(cudaSetDevice(d),"final witness device",error)){ok=false;continue;}
        if(p.chunked) {
            constexpr size_t flag_words=size_t(Ranks)*PushChunks*FlagStride;
            // Read the complete ready arena once. Error offsets are absolute,
            // independent of which payload slot contains the final phase.
            std::array<uint32_t,2*flag_words+PushChunks> values{};
            if(!check(cudaMemcpy(values.data(),p.ready[d],sizeof values,cudaMemcpyDeviceToHost),"final epoch witness",error)){ok=false;continue;}
            const size_t final_slot=size_t((p.phases-1)&1)*flag_words;
            for(int producer=0;producer<Ranks;++producer)for(int c=0;c<PushChunks;++c)
                if(values[final_slot+(producer*PushChunks+c)*FlagStride]!=expected){error="EP4 exchange: final phase not executed in this generation";ok=false;}
            for(int c=0;c<PushChunks;++c)if(values[2*flag_words+c]) {
                error="EP4 exchange rank "+std::to_string(d)+" chunk "+std::to_string(c)+" failure "+std::to_string(values[2*flag_words+c]);ok=false;
            }
        }else {
            std::array<uint32_t,Ranks*FlagStride> values{};
            if(!check(cudaMemcpy(values.data(),p.ready[d]+((p.phases-1)&1)*Ranks*FlagStride,sizeof values,cudaMemcpyDeviceToHost),"final epoch witness",error)){ok=false;continue;}
            for(int producer=0;producer<Ranks;++producer)if(values[producer*FlagStride]!=expected){error="EP4 exchange: final phase not executed in this generation";ok=false;}
        }
    }
    if(!ok||__atomic_load_n(p.control+1,__ATOMIC_ACQUIRE)||p.failed.load(std::memory_order_acquire)){p.failed=true;if(ok){error="EP4 exchange: cancelled replay";ok=false;}}
    return ok;
}
void Qwen4EP4Exchange::cancel(){if(p_){p_->failed.store(true,std::memory_order_release);if(p_->control){__atomic_store_n(p_->control+1,1u,__ATOMIC_SEQ_CST);std::atomic_thread_fence(std::memory_order_seq_cst);}}}
uint64_t Qwen4EP4Exchange::generation()const{return p_?p_->generation:0;}
size_t Qwen4EP4Exchange::resident_bytes_per_rank()const{return p_?inbox_bytes(p_->capacity)+p_->ready_words*4:0;}
}
