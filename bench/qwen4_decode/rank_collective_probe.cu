#include "../../src/kernels/cuda/qwen4_rank_collective.cuh"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace RC = strata::kernels::qwen4_rank_collective;
constexpr int Guard=64, Phases=2, Pitch=RC::MaxFullWords+2*Guard, FlagPitch=64;
constexpr uint32_t Poison=0xcab5a17eu, Canary=0x9e3779b9u;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
void check(cudaError_t x,const char* why){if(x!=cudaSuccess)throw std::runtime_error(std::string(why)+": "+cudaGetErrorString(x));}
struct Card {
    uint32_t *source=nullptr,*wire=nullptr,*output=nullptr,*flags=nullptr,*control=nullptr;
    cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
};
struct World {
    std::array<Card,4> card{};uint32_t* host=nullptr;unsigned epoch=0;
    World(){
        int n=0;check(cudaGetDeviceCount(&n),"device count");need(n==4,"exactly4 GPUs required");
        check(hipHostMalloc((void**)&host,64,hipHostMallocMapped|hipHostMallocPortable|hipHostMallocCoherent),"coherent control");
        std::memset(host,0,64);
        for(int d=0;d<4;++d){
            check(cudaSetDevice(d),"device");cudaDeviceProp p{};check(cudaGetDeviceProperties(&p,d),"properties");
            need(!std::strncmp(p.gcnArchName,"gfx906",6)&&p.warpSize==64,"gfx906 wave64 required");
            for(int peer=0;peer<4;++peer)if(peer!=d){int access=0;check(cudaDeviceCanAccessPeer(&access,d,peer),"peer query");need(access,"peer access");
                auto e=cudaDeviceEnablePeerAccess(peer,0);if(e==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else check(e,"peer enable");}
            auto& c=card[d];check(cudaStreamCreateWithFlags(&c.stream,cudaStreamNonBlocking),"stream");
            check(cudaMalloc((void**)&c.source,Phases*Pitch*4),"source");
            check(hipExtMallocWithFlags((void**)&c.wire,Phases*Pitch*4,hipDeviceMallocUncached),"uncached wire");
            check(cudaMalloc((void**)&c.output,Phases*Pitch*4),"cached output");
            check(hipExtMallocWithFlags((void**)&c.flags,Phases*FlagPitch*4,hipDeviceMallocUncached),"uncached flags");
            check(cudaHostGetDevicePointer((void**)&c.control,host,0),"control mapping");
        }
    }
    ~World(){
        if(host){host[1]=1;std::atomic_thread_fence(std::memory_order_seq_cst);}
        for(int d=0;d<4;++d){cudaSetDevice(d);auto& c=card[d];if(c.stream)cudaStreamSynchronize(c.stream);
            if(c.exec)cudaGraphExecDestroy(c.exec);if(c.graph)cudaGraphDestroy(c.graph);
            for(auto p:{c.source,c.wire,c.output,c.flags})if(p)cudaFree(p);
            if(c.stream)cudaStreamDestroy(c.stream);}
        if(host)cudaFreeHost(host);
    }
    void drain(){for(int d=0;d<4;++d){check(cudaSetDevice(d),"drain device");check(cudaStreamSynchronize(card[d].stream),"drain");}}
    void reset(unsigned cancel=0,unsigned error=0){drain();host[0]=++epoch;host[1]=cancel;host[2]=error;std::atomic_thread_fence(std::memory_order_seq_cst);}
    void clear_graph(){drain();for(int d=0;d<4;++d){check(cudaSetDevice(d),"graph device");auto& c=card[d];
        if(c.exec)check(cudaGraphExecDestroy(c.exec),"destroy exec");if(c.graph)check(cudaGraphDestroy(c.graph),"destroy graph");c.exec=nullptr;c.graph=nullptr;}}
};
// CPU oracle independently spells out the original maps; it does not call
// the candidate device offset helper.
int position(RC::Layout p,int i){
    if(p.kind==RC::Kind::Columns){int n=p.columns/4;return(i/n)*p.columns+p.rank*n+i%n;}
    if(p.kind==RC::Kind::LinearQ81)return(i/36)*144+p.rank*36+i%36;
    const int block=(i%288)/9, head=(block*32)/128, lane=(block*32)%128;
    const int global_head=p.rank*4+head%4+(head/4)*16;
    return(i/288)*1152+((global_head*128+lane)/32)*9+i%9;
}
uint32_t value(int round,int phase,int rank,int word){
    uint32_t x=uint32_t(round+3)*0x31415927u^uint32_t(phase+9)*0x9e3779b9u^uint32_t(rank+17)*0x85ebca6bu^uint32_t(word+1);
    x^=x>>13;x*=0xc2b2ae35u;x^=x>>16;return x;
}
using HostRows=std::array<std::vector<uint32_t>,4>;
HostRows prepare(World& w,RC::Layout shape,int round,unsigned flags=0){
    HostRows inputs;
    for(int d=0;d<4;++d){
        auto& c=w.card[d];check(cudaSetDevice(d),"prepare device");auto p=shape;p.rank=d;
        inputs[d].assign(Phases*Pitch,Canary);std::vector<uint32_t> empty(Phases*Pitch,Canary),flag(Phases*FlagPitch,Canary);
        for(int phase=0;phase<Phases;++phase){
            for(int i=0;i<RC::MaxFullWords;++i){inputs[d][phase*Pitch+Guard+i]=Poison;empty[phase*Pitch+Guard+i]=Poison;}
            for(int i=0;i<RC::local_words(p);++i){int at=p.kind==RC::Kind::Columns?position(p,i):i;
                inputs[d][phase*Pitch+Guard+at]=value(round,phase,d,i);}
            for(int peer=0;peer<4;++peer)flag[phase*FlagPitch+peer*16]=flags;
        }
        check(cudaMemcpy(c.source,inputs[d].data(),inputs[d].size()*4,cudaMemcpyHostToDevice),"input upload");
        check(cudaMemcpy(c.wire,empty.data(),empty.size()*4,cudaMemcpyHostToDevice),"wire poison");
        check(cudaMemcpy(c.output,empty.data(),empty.size()*4,cudaMemcpyHostToDevice),"output poison");
        check(cudaMemcpy(c.flags,flag.data(),flag.size()*4,cudaMemcpyHostToDevice),"flags poison");
    }
    return inputs;
}
__global__ void bounded_delay(){if(threadIdx.x)return;const auto first=wall_clock64();while((wall_clock64()-first)*40ull<200000ull)__nanosleep(100);}
void record(World& w,int d,RC::Layout shape,bool publish=true,unsigned long long budget=RC::WaitNs){
    auto& c=w.card[d];shape.rank=d;
    for(int phase=0;phase<Phases;++phase){
        RC::Pointers destinations{},sent{},seen{};
        for(int peer=0;peer<4;++peer){destinations.at[peer]=w.card[peer].wire+phase*Pitch+Guard;
            sent.at[peer]=w.card[peer].flags+phase*FlagPitch+d*16;
            seen.at[peer]=c.flags+phase*FlagPitch+peer*16;}
        if(publish)need(RC::publish(c.source+phase*Pitch+Guard,destinations,sent,c.control,shape,c.stream),"publish admission");
        // This lets faster ranks publish phase1 while rank3 still reads0.
        if(d==3&&phase==0)bounded_delay<<<1,64,0,c.stream>>>();
        need(RC::receive(c.output+phase*Pitch+Guard,c.wire+phase*Pitch+Guard,seen,c.control,
                         RC::full_words(shape),c.stream,budget),"receive admission");
    }
}
unsigned long long verify(World& w,RC::Layout shape,int round,const HostRows& inputs,bool success,unsigned flags){
    w.drain();unsigned long long words=0;
    std::vector<uint32_t> expected(Phases*Pitch,Canary);
    for(int phase=0;phase<Phases;++phase){
        for(int i=0;i<RC::MaxFullWords;++i)expected[phase*Pitch+Guard+i]=Poison;
        if(success)for(int peer=0;peer<4;++peer){auto p=shape;p.rank=peer;
            for(int i=0;i<RC::local_words(p);++i)expected[phase*Pitch+Guard+position(p,i)]=value(round,phase,peer,i);}
    }
    for(int d=0;d<4;++d){check(cudaSetDevice(d),"verify device");auto& c=w.card[d];std::vector<uint32_t> got(Phases*Pitch);
        check(cudaMemcpy(got.data(),c.source,got.size()*4,cudaMemcpyDeviceToHost),"source read");need(got==inputs[d],"source modified");words+=got.size();
        check(cudaMemcpy(got.data(),c.output,got.size()*4,cudaMemcpyDeviceToHost),"output read");need(got==expected,"cached output, inactive tail or guard mismatch");words+=got.size();
        check(cudaMemcpy(got.data(),c.wire,got.size()*4,cudaMemcpyDeviceToHost),"wire read");need(got==expected,"inbox or guard mismatch");words+=got.size();
        std::vector<uint32_t> f(Phases*FlagPitch);check(cudaMemcpy(f.data(),c.flags,f.size()*4,cudaMemcpyDeviceToHost),"flag read");
        for(int phase=0;phase<Phases;++phase)for(int i=0;i<FlagPitch;++i){uint32_t want=i%16==0?flags:Canary;need(f[phase*FlagPitch+i]==want,"flag or guard mismatch");++words;}
    }
    return words;
}
int main(){try{
    World world;unsigned cases=0;unsigned long long words=0;
    for(int T=1;T<=8;++T)for(int type=0;type<5;++type){
        RC::Layout shape{type<2?RC::Kind::Columns:type==2?RC::Kind::GdnQ81:RC::Kind::LinearQ81,
                         type==4?T*8:T,type==0?256:type==1?2048:type==2?4096:512,0};
        need(RC::valid(shape),"oracle shape");world.clear_graph();
        // Eager plus A/B/A retained-graph payloads, with fresh monotonically
        // increasing epochs, old flags, and distinct phase inboxes.
        for(int round:{0,1,2,1}){
            world.reset();auto inputs=prepare(world,shape,round,world.epoch-1);
            if(round==0){for(int d:{3,2,1,0}){check(cudaSetDevice(d),"eager device");record(world,d,shape);}}
            else{
                if(!world.card[0].exec)for(int d=0;d<4;++d){check(cudaSetDevice(d),"capture device");auto& c=world.card[d];
                    check(cudaStreamBeginCapture(c.stream,cudaStreamCaptureModeThreadLocal),"capture begin");record(world,d,shape);
                    check(cudaStreamEndCapture(c.stream,&c.graph),"capture end");
                    check(cudaGraphInstantiate(&c.exec,c.graph,nullptr,nullptr,0),"instantiate");}
                for(int d:{2,0,3,1}){check(cudaSetDevice(d),"launch device");check(cudaGraphLaunch(world.card[d].exec,world.card[d].stream),"graph launch");}
            }
            words+=verify(world,shape,round,inputs,true,world.epoch);need(world.host[2]==0,"valid collective failed");++cases;
        }
        std::printf("{\"kind\":\"layout\",\"T\":%d,\"type\":%d,\"cases\":4,\"graph_A_B_A\":true,\"guards\":true,\"phase_lifetime\":true}\n",T,type);
    }
    world.clear_graph();const RC::Layout shape{RC::Kind::Columns,8,2048,0};
    for(int mode=0;mode<5;++mode){
        world.reset(mode==0?1:0,mode==1?16:0);
        unsigned flag=mode==2?world.epoch+1:world.epoch-1;
        auto inputs=prepare(world,shape,7,flag);
        for(int d=0;d<4;++d){check(cudaSetDevice(d),"failure device");record(world,d,shape,mode<2,mode==3?1000000ull:RC::WaitNs);}
        if(mode==4){std::this_thread::sleep_for(std::chrono::milliseconds(1));world.host[1]=1;std::atomic_thread_fence(std::memory_order_seq_cst);}
        words+=verify(world,shape,7,inputs,false,flag);
        need(world.host[2]==(mode==0||mode==4?4u:mode==1?16u:mode==2?8u:1u),"failure reason");++cases;
    }
    world.reset();auto input=prepare(world,shape,9,world.epoch-1);
    for(int d:{3,2,1,0}){check(cudaSetDevice(d),"reset device");record(world,d,shape);}
    words+=verify(world,shape,9,input,true,world.epoch);need(world.host[2]==0,"reset after failure");++cases;
    std::printf("{\"status\":\"PASS\",\"cases\":%u,\"compared_words\":%llu,\"gpus\":4,\"cancel_future_stale_and_reset\":true,\"transport_only\":true,\"TG_claim\":false}\n",cases,words);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"collective oracle failed: %s\n",e.what());return 1;}}
