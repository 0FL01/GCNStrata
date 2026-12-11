// Actual-weight selective Q8 front/head discriminator. Stage-local graphs;
// original row arithmetic, no per-layer host launch. Component only, not TG.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace {
constexpr int N=2048, Ranks=4, Phases=11, Stride=16;
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
void ck(cudaError_t e,const char* op) { if(e!=cudaSuccess)fail(std::string(op)+": "+cudaGetErrorString(e)); }
struct On { int old; explicit On(int d){ck(cudaGetDevice(&old),"device");ck(cudaSetDevice(d),"set device");}~On(){cudaSetDevice(old);} };
std::vector<std::string> split(const char* text) {
    std::vector<std::string> out;std::istringstream s(text);std::string item;
    while(std::getline(s,item,',')){if(item.empty())fail("empty list element");out.push_back(item);}
    if(out.empty()||std::strlen(text)==0||text[std::strlen(text)-1]==',')fail("empty list");return out;
}
int number(const char* text,int lo,int hi){char* end=nullptr;long n=std::strtol(text,&end,10);if(!text[0]||!end||*end||n<lo||n>hi)fail("integer range");return int(n);}
struct Buffer {
    int device=-1;size_t bytes=0;uint8_t *base=nullptr,*data=nullptr;
    ~Buffer(){if(base){On on(device);cudaFree(base);}}
    void init(int d,size_t n,bool uncached=false){if(base||!n)fail("buffer extent");device=d;bytes=n;On on(d);
        ck(uncached?hipExtMallocWithFlags((void**)&base,n+512,hipDeviceMallocUncached):cudaMalloc((void**)&base,n+512),"buffer");
        data=base+256;ck(cudaMemset(base,0xa7,n+512),"guards");}
    template<class T>T* as()const{return reinterpret_cast<T*>(data);}
    void put(const void* ptr,size_t n){if(n!=bytes)fail("upload extent");On on(device);ck(cudaMemcpy(data,ptr,n,cudaMemcpyHostToDevice),"upload");}
    std::vector<uint8_t> get()const{On on(device);std::vector<uint8_t> out(bytes);ck(cudaMemcpy(out.data(),data,bytes,cudaMemcpyDeviceToHost),"readback");return out;}
    void check()const{On on(device);std::array<uint8_t,512> v{};ck(cudaMemcpy(v.data(),base,256,cudaMemcpyDeviceToHost),"guard front");ck(cudaMemcpy(v.data()+256,data+bytes,256,cudaMemcpyDeviceToHost),"guard end");for(auto x:v)if(x!=0xa7)fail("canary changed");}
};
struct Frame {
    std::array<int64_t,17> h{};std::vector<float>x;std::vector<int32_t>tokens;
    Frame(const std::string& path,int layer,int T){std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)fail("capture open");auto bytes=f.tellg();f.seekg(0);char magic[8]{};
        if(!f.read(magic,8)||std::memcmp(magic,"Q4MOCAP1",8)||!f.read(reinterpret_cast<char*>(h.data()),sizeof(h)))fail("capture header");
        const int full=int(h[5]);if(h[0]!=1||h[4]!=layer||full<T||full>8||h[6]!=N||h[7]!=8||h[11]!=1||!(h[12]&65536)||h[13]!=256||h[14]!=512||h[16]<1||bytes!=std::streamoff(144+size_t(full)*24648))fail("capture geometry/extent");
        x.resize(T*N);if(!f.read(reinterpret_cast<char*>(x.data()),x.size()*4))fail("capture X");for(float v:x)if(!std::isfinite(v))fail("capture nonfinite");
        tokens.resize(full);f.seekg(bytes-std::streamoff(full*4));if(!f.read(reinterpret_cast<char*>(tokens.data()),full*4))fail("capture tokens");}
};
struct Matrix { std::string name;int rows=0;bool selected=false;const void* host=nullptr;Buffer full,out,observed;std::array<Buffer,3>quarter;std::vector<uint8_t>expected;std::array<std::vector<uint8_t>,2>known;size_t offset=0; };
struct Phase { int layer=0;Buffer x;std::vector<std::unique_ptr<Matrix>> mats;size_t words=0;std::array<std::vector<float>,2> input; };
struct Return {
    const uint32_t* source=nullptr;uint32_t* output[3]{};size_t offset[3]{};int rows[3]{},count=0,T=0,rank=0;
};
struct Consume { const uint32_t* source[3]{};uint32_t* output[3]{};size_t words[3]{};int count=0; };
// Ordinary owner-side cached reads before and after production. No host readback,
// memset or explicit cache flush occurs between the producer and this consumer.
__global__ void consume_rows(Consume p){
    for(int m=0;m<p.count;++m)for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<p.words[m];i+=size_t(gridDim.x)*blockDim.x)p.output[m][i]=p.source[m][i];
}
__global__ void return_rows(Return p){
    for(int m=0;m<p.count;++m){const int quarter=p.rows[m]/4;const size_t total=size_t(p.T)*quarter;
        for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<total;i+=size_t(gridDim.x)*blockDim.x){const int t=int(i/quarter),row=int(i%quarter);
            reinterpret_cast<volatile uint32_t*>(p.output[m])[size_t(t)*p.rows[m]+p.rank*quarter+row]=p.source[p.offset[m]+i];}}
    __threadfence_system();
}
__global__ void signal_one(uint32_t* flag,const uint32_t* control){if(threadIdx.x)return;__threadfence_system();*reinterpret_cast<volatile uint32_t*>(flag)=*reinterpret_cast<const volatile uint32_t*>(control);__threadfence_system();}
__global__ void wait_one(const volatile uint32_t* flag,uint32_t* control){if(threadIdx.x)return;const uint32_t epoch=*reinterpret_cast<volatile uint32_t*>(control);const auto start=wall_clock64();
    while(*flag!=epoch){if(*reinterpret_cast<volatile uint32_t*>(control+1)||*reinterpret_cast<volatile uint32_t*>(control+2))return;
        if(*flag>epoch||(wall_clock64()-start)*40ull>5000000000ull){*reinterpret_cast<volatile uint32_t*>(control+2)=1;__threadfence_system();return;}__nanosleep(100);}__threadfence_system();}
struct Rank {int device=-1;cudaStream_t stream=nullptr;cudaEvent_t done=nullptr;uint32_t* control=nullptr;Buffer q,ready,done_flags,compact,staged;std::array<cudaGraphExec_t,3> graph{};};
struct World {
    int owner,T,threshold,nphase=10;bool uncached_output;uint32_t *host=nullptr,epoch=0;std::array<Rank,4>rank;std::vector<std::unique_ptr<Phase>>phase;
    cudaEvent_t begin=nullptr,end=nullptr;size_t output_words=0;
    World(const strata::GgufModel& model,const std::vector<std::string>& A,const std::vector<std::string>& B,int device,int width,int minimum,bool head,bool uncached):owner(device),T(width),threshold(minimum),uncached_output(uncached){
        if(A.size()!=10||B.size()!=10||head&&owner!=3)fail("one complete owner stage required");
        std::array<std::vector<int32_t>,2> markers;std::array<int64_t,2>pos{-1,-1};
        for(int p=0;p<10+(head?1:0);++p){auto q=std::make_unique<Phase>();q->layer=owner*10+std::min(p,9);
            for(int v=0;v<2;++v){Frame frame((v?B:A)[std::min(p,9)],q->layer,T);
                if(p==0){markers[v]=frame.tokens;pos[v]=frame.h[9];}else if(markers[v]!=frame.tokens||pos[v]!=frame.h[9])fail("mixed window capture");q->input[v]=std::move(frame.x);}
            if(!std::memcmp(q->input[0].data(),q->input[1].data(),size_t(T)*N*4))fail("actual A/B phase input must change");q->x.init(owner,size_t(T)*N*4);q->x.put(q->input[0].data(),q->x.bytes);
            std::vector<std::pair<std::string,int>>names;
            if(p==10)names={{"output.weight",248320}};
            else{const std::string prefix="blk."+std::to_string(q->layer)+".";
                if(model.find(prefix+"attn_qkv.weight"))names={{prefix+"attn_qkv.weight",8192},{prefix+"attn_gate.weight",4096}};
                else names={{prefix+"attn_q.weight",8192},{prefix+"attn_k.weight",512},{prefix+"attn_v.weight",512}};}
            for(const auto& [name,rows]:names){auto m=std::make_unique<Matrix>();m->name=name;m->rows=rows;m->selected=rows>=threshold;
                size_t shard=0;auto* tensor=model.find(name,&shard);if(!tensor||tensor->type!=8||tensor->shape!=std::vector<uint64_t>{N,uint64_t(rows)})fail("actual Q8 tensor geometry");
                const auto& file=model.shard(shard);const size_t bytes=size_t(N/32)*34*rows;
                if(tensor->offset>file.file_size()-file.data_start()||bytes>file.file_size()-file.data_start()-tensor->offset)fail("tensor bounds");
                m->host=file.tensor_data(*tensor);m->full.init(owner,bytes);m->full.put(m->host,bytes);m->out.init(owner,size_t(T)*rows*4,uncached_output);m->observed.init(owner,size_t(T)*rows*4);
                if(m->selected){m->offset=q->words;q->words+=size_t(T)*rows/4;for(int r=1;r<4;++r){m->quarter[r-1].init((owner+r)%4,bytes/4);m->quarter[r-1].put(static_cast<const uint8_t*>(m->host)+r*bytes/4,bytes/4);}}
                output_words+=size_t(T)*rows;q->mats.push_back(std::move(m));}phase.push_back(std::move(q));}
        if(pos[0]==pos[1]&&markers[0]==markers[1])fail("A and B must be distinct actual windows");nphase=int(phase.size());
        size_t max_words=0;for(const auto& p:phase)max_words=std::max(max_words,p->words);
        {On on(owner);ck(hipHostMalloc((void**)&host,64,hipHostMallocMapped|hipHostMallocPortable|hipHostMallocCoherent),"control");std::memset(host,0,64);ck(cudaEventCreate(&begin),"begin event");ck(cudaEventCreate(&end),"end event");}
        for(int r=0;r<4;++r){auto& k=rank[r];k.device=(owner+r)%4;On on(k.device);cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,k.device),"properties");if(prop.warpSize!=64||std::strncmp(prop.gcnArchName,"gfx906",6))fail("gfx906 required");
            for(int peer=0;peer<4;++peer)if(peer!=k.device){int access=0;ck(cudaDeviceCanAccessPeer(&access,k.device,peer),"P2P");if(!access)fail("P2P topology");auto rc=cudaDeviceEnablePeerAccess(peer,0);if(rc==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else ck(rc,"enable P2P");}
            ck(cudaStreamCreateWithFlags(&k.stream,cudaStreamNonBlocking),"stream");ck(cudaEventCreateWithFlags(&k.done,cudaEventDisableTiming),"done event");ck(cudaHostGetDevicePointer((void**)&k.control,host,0),"mapped control");
            k.q.init(k.device,K::native_q8_1_bytes(N,T),true);k.ready.init(k.device,Phases*Stride*4,true);k.done_flags.init(owner,Phases*Stride*4,true);k.compact.init(k.device,max_words*4);k.staged.init(owner,max_words*4,true);
            ck(cudaMemset(k.ready.data,0,k.ready.bytes),"ready clear");{On own(owner);ck(cudaMemset(k.done_flags.data,0,k.done_flags.bytes),"done clear");}}
        for(int r=0;r<4;++r){On on(rank[r].device);ck(cudaDeviceSynchronize(),"setup completion");}
        prove_weights();for(int mode=0;mode<3;++mode)for(int r=0;r<(mode?4:1);++r)capture(mode,r);
    }
    ~World(){if(host){*reinterpret_cast<volatile uint32_t*>(host+1)=1;std::atomic_thread_fence(std::memory_order_seq_cst);}for(auto& r:rank)if(r.stream){On on(r.device);cudaStreamSynchronize(r.stream);for(auto g:r.graph)if(g)cudaGraphExecDestroy(g);if(r.done)cudaEventDestroy(r.done);cudaStreamDestroy(r.stream);}if(host){On on(owner);if(begin)cudaEventDestroy(begin);if(end)cudaEventDestroy(end);cudaFreeHost(host);}}
    void prove_weights(){for(const auto& p:phase)for(const auto& m:p->mats){if(std::memcmp(m->full.get().data(),m->host,m->full.bytes))fail("full weight proof");m->full.check();for(int r=1;r<4;++r)if(m->selected){auto& b=m->quarter[r-1];if(std::memcmp(b.get().data(),static_cast<const uint8_t*>(m->host)+r*b.bytes,b.bytes))fail("quarter weight proof");b.check();}}}
    Return ret(int ph,int r,bool staging){Return a{};a.source=(staging?rank[r].staged:rank[r].compact).as<uint32_t>();a.T=T;a.rank=r;for(const auto& m:phase[ph]->mats)if(m->selected){int j=a.count++;a.output[j]=m->out.as<uint32_t>();a.offset[j]=m->offset;a.rows[j]=m->rows;}return a;}
    Consume consumer(int ph){Consume a{};for(const auto& m:phase[ph]->mats){int j=a.count++;a.source[j]=m->out.as<uint32_t>();a.output[j]=m->observed.as<uint32_t>();a.words[j]=size_t(T)*m->rows;}return a;}
    void capture(int mode,int r){auto& k=rank[r];On on(k.device);ck(cudaStreamBeginCapture(k.stream,cudaStreamCaptureModeThreadLocal),"capture");
        for(int ph=0;ph<nphase;++ph){auto& p=*phase[ph];if(r==0){consume_rows<<<128,256,0,k.stream>>>(consumer(ph));K::native_quantize_q8_1(p.x.as<float>(),k.q.data,N,T,k.stream);
                if(mode){for(int peer=1;peer<4;++peer){ck(cudaMemcpyAsync(rank[peer].q.data,k.q.data,k.q.bytes,cudaMemcpyDeviceToDevice,k.stream),"captured input DMA");signal_one<<<1,64,0,k.stream>>>(rank[peer].ready.as<uint32_t>()+ph*Stride,k.control);}}
                for(auto& m:p.mats){if(mode&&m->selected){if(!K::native_qwen4_q8_rows(m->full.data,k.q.data,m->out.as<float>(),N,m->rows/4,m->rows,T,k.stream))fail("owner row admission");}
                    else K::native_q8_0_mmvq(m->full.data,k.q.data,m->out.as<float>(),N,m->rows,T,k.stream);}
                if(mode)for(int peer=1;peer<4;++peer){wait_one<<<1,64,0,k.stream>>>(rank[peer].done_flags.as<uint32_t>()+ph*Stride,k.control);if(mode==1)return_rows<<<128,256,0,k.stream>>>(ret(ph,peer,true));}consume_rows<<<128,256,0,k.stream>>>(consumer(ph));
            }else{wait_one<<<1,64,0,k.stream>>>(k.ready.as<uint32_t>()+ph*Stride,k.control);
                for(auto& m:p.mats)if(m->selected&&!K::native_qwen4_q8_rows(m->quarter[r-1].data,k.q.data,k.compact.as<float>()+m->offset,N,m->rows/4,m->rows/4,T,k.stream))fail("peer row admission");
                if(mode==1)ck(cudaMemcpyAsync(k.staged.data,k.compact.data,p.words*4,cudaMemcpyDeviceToDevice,k.stream),"captured return DMA");
                else return_rows<<<128,256,0,k.stream>>>(ret(ph,r,false));
                signal_one<<<1,64,0,k.stream>>>(k.done_flags.as<uint32_t>()+ph*Stride,k.control);}}
        ck(cudaGetLastError(),"capture kernels");cudaGraph_t graph=nullptr;ck(cudaStreamEndCapture(k.stream,&graph),"capture end");
        size_t n=0;ck(hipGraphGetNodes(graph,nullptr,&n),"graph inventory");std::vector<hipGraphNode_t>nodes(n);ck(hipGraphGetNodes(graph,nodes.data(),&n),"graph nodes");int copies=0;
        for(auto node:nodes){hipGraphNodeType type;ck(hipGraphNodeGetType(node,&type),"node type");copies+=type==hipGraphNodeTypeMemcpy;}
        const int want=mode?(r==0?3*nphase:(mode==1?nphase:0)):0;if(copies!=want)fail("captured DMA inventory");
        ck(cudaGraphInstantiate(&k.graph[mode],graph,nullptr,nullptr,0),"instantiate");ck(cudaGraphDestroy(graph),"destroy graph definition");ck(cudaGraphUpload(k.graph[mode],k.stream),"upload graph");ck(cudaStreamSynchronize(k.stream),"upload completion");
        std::printf("{\"kind\":\"graph\",\"mode\":%d,\"logical_rank\":%d,\"physical_device\":%d,\"nodes\":%zu,\"memcpy_nodes\":%d}\n",mode,r,k.device,n,copies);}
    void input(int which){for(auto& p:phase)p->x.put(p->input[which].data(),p->x.bytes);}
    std::pair<double,double>run(int mode){if(host[1]||host[2]||epoch==UINT32_MAX)fail("failed/exhausted epoch");*reinterpret_cast<volatile uint32_t*>(host)=++epoch;std::atomic_thread_fence(std::memory_order_seq_cst);auto start=std::chrono::steady_clock::now();
        {On on(owner);ck(cudaEventRecord(begin,rank[0].stream),"measure begin");}
        if(mode)for(int r=3;r>=1;--r){On on(rank[r].device);ck(cudaGraphLaunch(rank[r].graph[mode],rank[r].stream),"peer stage launch");ck(cudaEventRecord(rank[r].done,rank[r].stream),"peer completion");}
        {On on(owner);ck(cudaGraphLaunch(rank[0].graph[mode],rank[0].stream),"owner stage launch");ck(cudaEventRecord(end,rank[0].stream),"measure end");ck(cudaEventSynchronize(end),"owner stage completion");}
        if(mode)for(int r=1;r<4;++r){On on(rank[r].device);ck(cudaEventSynchronize(rank[r].done),"foreign stage drain");}
        if(host[2])fail("bounded peer wait failed");float ms=0;{On on(owner);ck(cudaEventElapsedTime(&ms,begin,end),"measure");}
        return{ms,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()};}
    void poison(){On on(owner);for(auto& p:phase)for(auto& m:p->mats)ck(cudaMemset(m->out.data,0x6b,m->out.bytes),"poison");ck(cudaDeviceSynchronize(),"poison completion");}
    void prove(int which){input(which);poison();run(0);for(auto& p:phase)for(auto& m:p->mats){m->expected=m->out.get();if(m->observed.get()!=m->expected)fail("local device consumer mismatch");if(!m->known[which].empty()&&m->known[which]!=m->expected)fail("local repeated-epoch output changed");if(m->selected&&!m->known[1-which].empty())for(int r=0;r<4;++r){bool changed=false;for(int t=0;t<T;++t){const size_t off=(size_t(t)*m->rows+r*m->rows/4)*4;changed|=std::memcmp(m->known[1-which].data()+off,m->expected.data()+off,size_t(m->rows))!=0;}if(!changed)fail("every selected A/B output quarter must change");}m->known[which]=m->expected;}
        for(int mode=1;mode<3;++mode){poison();run(mode);for(auto& p:phase)for(auto& m:p->mats){if(m->observed.get()!=m->expected)fail("device consumer fullword mismatch");if(m->out.get()!=m->expected)fail("fullword phase output mismatch");m->out.check();m->observed.check();}}
        for(auto& p:phase){if(std::memcmp(p->x.get().data(),p->input[which].data(),p->x.bytes))fail("activation mutation");p->x.check();}
        for(auto& r:rank){r.q.check();r.ready.check();r.done_flags.check();r.compact.check();r.staged.check();}
        std::printf("{\"kind\":\"parity\",\"input\":%d,\"compared_words\":%zu,\"status\":\"PASS\"}\n",which,output_words*2);}
};
} // namespace
int main(int argc,char**argv){std::setvbuf(stdout,nullptr,_IONBF,0);try{
    if(argc!=10){std::fprintf(stderr,"usage: selective_tp_probe target.gguf captures_A_csv captures_B_csv owner T minimum_rows include_head uncached_output repetitions\n");return 2;}
    const int owner=number(argv[4],0,3),T=number(argv[5],1,8),minimum=number(argv[6],4096,8192),head=number(argv[7],0,1),uncached=number(argv[8],0,1),reps=number(argv[9],2,50);
    if(minimum!=4096&&minimum!=8192)fail("selected threshold");if(!std::getenv("STRATA_Q4_Q8_POLICY")||std::strcmp(std::getenv("STRATA_Q4_Q8_POLICY"),"1"))fail("qualified Q8 policy required");
    int count=0;ck(cudaGetDeviceCount(&count),"devices");if(count!=4)fail("exactly four devices required");strata::GgufModel model(split(argv[1]));World w(model,split(argv[2]),split(argv[3]),owner,T,minimum,head!=0,uncached!=0);
    std::printf("{\"kind\":\"identity\",\"owner\":%d,\"T\":%d,\"minimum_rows\":%d,\"head\":%d,\"uncached_output\":%d,\"phases\":%d,\"words_per_stage\":%zu,\"device_consumer\":\"same-graph cached full-row pre-read and post-join read before host access\",\"activation_scope\":\"actual normalized MoE rows reused as component input to actual dense front/head matrices; not a full-model causal activation replay\"}\n",owner,T,minimum,head,uncached,w.nphase,w.output_words);
    w.prove(0);w.prove(1);w.prove(0);for(int m=0;m<3;++m)w.run(m);
    for(int pair=1;pair<=2;++pair){std::array<double,3>gpu{},wall{};std::array<int,3>n{};for(int it=0;it<reps;++it)for(int m:{0,pair,pair,0}){auto v=w.run(m);gpu[m]+=v.first;wall[m]+=v.second;++n[m];}
        std::printf("{\"kind\":\"timing\",\"mode\":%d,\"paired_samples\":%d,\"local_gpu_ms\":%.9g,\"candidate_gpu_ms\":%.9g,\"local_wall_ms\":%.9g,\"candidate_wall_ms\":%.9g,\"whole_phase\":true}\n",pair,n[pair],gpu[0]/n[0],gpu[pair]/n[pair],wall[0]/n[0],wall[pair]/n[pair]);}
    w.prove(1);w.prove_weights();std::printf("{\"kind\":\"closure\",\"status\":\"PASS\",\"clean_tg_claim\":false,\"host_launches_per_layer\":0,\"graphs_per_candidate_stage\":4}\n");return 0;
}catch(const std::exception&e){std::fprintf(stderr,"selective_tp_probe: %s\n",e.what());return 1;}}
