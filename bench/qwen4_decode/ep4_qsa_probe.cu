#include "strata/kernels/qwen4_ep4_qsa.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace K=strata::kernels;
namespace M=strata::prefill::mmq;
namespace {
constexpr int N=2048,MAXT=512,CELLS=8192;
constexpr std::array<int,10> kRows2Widths{1,2,3,4,5,6,7,8,9,512};
void need(bool ok,const std::string& s){if(!ok)throw std::runtime_error(s);}
void ck(cudaError_t e,const char* s){if(e!=cudaSuccess)throw std::runtime_error(std::string(s)+": "+cudaGetErrorString(e));}
template<class T>std::vector<T> load(const std::string& p,size_t n){
    std::ifstream f(p,std::ios::binary|std::ios::ate);need(bool(f)&&f.tellg()==std::streampos(n*sizeof(T)),"fixture extent: "+p);
    std::vector<T> out(n);f.seekg(0);need(bool(f.read(reinterpret_cast<char*>(out.data()),n*sizeof(T))),"fixture read");return out;
}
uint64_t hash(const void* ptr,size_t n){const auto* p=static_cast<const uint8_t*>(ptr);uint64_t h=1469598103934665603ull;for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;}
struct Buffer {
    uint8_t *allocation=nullptr,*data=nullptr;size_t bytes;
    explicit Buffer(size_t n):bytes(n){ck(cudaMalloc(reinterpret_cast<void**>(&allocation),n+512),"allocate");data=allocation+256;ck(cudaMemset(allocation,0xa7,n+512),"poison");}
    ~Buffer(){if(allocation)(void)cudaFree(allocation);}
    Buffer(const Buffer&)=delete;
    template<class T>T* as()const{return reinterpret_cast<T*>(data);}
    void put(const void* p,size_t n=0){if(!n)n=bytes;need(n<=bytes,"upload bound");ck(cudaMemcpy(data,p,n,cudaMemcpyHostToDevice),"upload");}
    std::vector<uint8_t> read()const{std::vector<uint8_t> x(bytes);ck(cudaMemcpy(x.data(),data,bytes,cudaMemcpyDeviceToHost),"download");return x;}
    void guard()const{std::array<uint8_t,512> x{};ck(cudaMemcpy(x.data(),allocation,256,cudaMemcpyDeviceToHost),"guard A");ck(cudaMemcpy(x.data()+256,data+bytes,256,cudaMemcpyDeviceToHost),"guard B");for(auto b:x)need(b==0xa7,"canary changed");}
};
struct Stream{
    cudaStream_t s=nullptr;cudaEvent_t a=nullptr,b=nullptr;
    Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");ck(cudaEventCreate(&a),"event A");ck(cudaEventCreate(&b),"event B");}
    ~Stream(){if(s)(void)cudaStreamSynchronize(s);if(a)(void)cudaEventDestroy(a);if(b)(void)cudaEventDestroy(b);if(s)(void)cudaStreamDestroy(s);}
    void sync(){ck(cudaGetLastError(),"launch");ck(cudaStreamSynchronize(s),"sync");}
    void join_default(){ck(cudaStreamSynchronize(nullptr),"explicit initialization default-stream join");}
};
struct Graph {
    cudaGraph_t g=nullptr;cudaGraphExec_t e=nullptr;cudaStream_t s;int repeats;
    Graph(cudaStream_t st,int n,const std::function<void()>& f):s(st),repeats(n){ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal),"begin capture");for(int i=0;i<n;++i)f();ck(cudaStreamEndCapture(s,&g),"end capture");ck(cudaGraphInstantiate(&e,g,nullptr,nullptr,0),"instantiate");}
    ~Graph(){if(e)(void)cudaGraphExecDestroy(e);if(g)(void)cudaGraphDestroy(g);}
    void run(){ck(cudaGraphLaunch(e,s),"graph launch");}
    double time(Stream& st){ck(cudaEventRecord(st.a,s),"time A");run();ck(cudaEventRecord(st.b,s),"time B");ck(cudaEventSynchronize(st.b),"time sync");float ms=0;ck(cudaEventElapsedTime(&ms,st.a,st.b),"elapsed");need(std::isfinite(ms)&&ms>0,"invalid graph timing");return ms*1000./repeats;}
};
struct Weights {
    K::Qwen4EP4QsaWeights view;std::vector<std::unique_ptr<Buffer>> buffers;std::vector<std::vector<uint8_t>> original;
    const void* add(std::vector<uint8_t> v){original.push_back(std::move(v));buffers.emplace_back(new Buffer(original.back().size()));buffers.back()->put(original.back().data());return buffers.back()->data;}
    template<class T>const T* add_file(const std::string& path,size_t n){auto v=load<T>(path,n);std::vector<uint8_t> b(v.size()*sizeof(T));std::memcpy(b.data(),v.data(),b.size());return static_cast<const T*>(add(std::move(b)));}
    Weights(const std::string& dir,const std::string& index,int segment){
        const size_t row=64*34;
        for(auto item:{std::pair<const char*,int>{"attn_q",4096},{"attn_k",256},{"attn_v",256}}){
            auto v=load<uint8_t>(dir+"/blk.3."+item.first+".weight.q8_0",size_t(item.second)*2*row);
            std::vector<uint8_t> local(v.begin()+size_t(segment)*item.second*row,v.begin()+size_t(segment+1)*item.second*row);
            const void* p=add(std::move(local));if(item.second==4096)view.q=p;else if(std::strcmp(item.first,"attn_k")==0)view.k=p;else view.v=p;
        }
        auto out=load<uint8_t>(dir+"/blk.3.attn_output.weight.q8_0",size_t(2048)*row*2);std::vector<uint8_t> local(size_t(2048)*row);
        for(int r=0;r<2048;++r)std::memcpy(local.data()+size_t(r)*row,out.data()+size_t(r)*row*2+segment*row,row);
        view.out=add(std::move(local));
        view.index_q=add_file<uint16_t>(index+"/blk.3.indexer.q_proj.weight.bf16",512*2048);
        view.index_k=add_file<uint16_t>(index+"/blk.3.indexer.k_proj.weight.bf16",128*2048);
        view.q_norm=add_file<float>(index+"/blk.3.attn_q_norm.weight.f32",256);
        view.k_norm=add_file<float>(index+"/blk.3.attn_k_norm.weight.f32",256);
        view.index_q_norm=add_file<float>(index+"/blk.3.indexer.q_norm.weight.f32",128);
        view.index_k_norm=add_file<float>(index+"/blk.3.indexer.k_norm.weight.f32",128);
        for(size_t i=0;i<original.size();++i)std::printf("{\"kind\":\"weight\",\"segment\":%d,\"index\":%zu,\"bytes\":%zu,\"fnv64\":\"%016llx\"}\n",segment,i,original[i].size(),(unsigned long long)hash(original[i].data(),original[i].size()));
    }
    void check(){for(size_t i=0;i<buffers.size();++i){need(buffers[i]->read()==original[i],"immutable weight changed");buffers[i]->guard();}}
};
struct World {
    Buffer state{K::qwen4_ep4_qsa_state_bytes(CELLS)},scratch{K::qwen4_ep4_qsa_scratch_bytes(CELLS,MAXT)};
    Buffer input{size_t(MAXT)*N*4},output{size_t(MAXT)*N*4},ticket{sizeof(K::Qwen4EP4QsaTicket)},keep{4};
    K::Qwen4EP4QsaState s;K::Qwen4EP4QsaScratch w;
    World(){need(K::qwen4_ep4_qsa_bind_state(state.data,state.bytes,CELLS,s),"state bind");need(K::qwen4_ep4_qsa_bind_scratch(scratch.data,scratch.bytes,CELLS,MAXT,w),"scratch bind");ck(cudaMemset(s.frontier,0,sizeof(*s.frontier)),"frontier init");ck(cudaMemset(w.control,0,sizeof(*w.control)),"control init");}
    void set_keep(int k){keep.put(&k);}
    void set_input(const std::vector<float>& rows,int first,int t){need(first>=0&&size_t(first+t)*N<=rows.size(),"input rows");input.put(rows.data()+size_t(first)*N,size_t(t)*N*4);}
    K::Qwen4EP4QsaFrontier frontier(){K::Qwen4EP4QsaFrontier f;ck(cudaMemcpy(&f,s.frontier,sizeof(f),cudaMemcpyDeviceToHost),"frontier");return f;}
    uint32_t status(){K::Qwen4EP4QsaControl c;ck(cudaMemcpy(&c,w.control,sizeof(c),cudaMemcpyDeviceToHost),"status");return c.status;}
    void guards(){state.guard();scratch.guard();input.guard();output.guard();ticket.guard();keep.guard();}
};
void reset(World& a,Stream& st){std::string error;need(K::qwen4_ep4_qsa_reset(a.s,a.w,st.s,error),error);st.sync();need(a.status()==0,"reset device status");}
using Producer = decltype(&K::qwen4_ep4_qsa_produce);
constexpr Producer kLegacy=K::qwen4_ep4_qsa_produce,kRows2=K::qwen4_ep4_qsa_produce_output_rows2;
void produce(World& a,const Weights& p,int t,M::Context& mmq,Stream& st,Producer producer=kLegacy){
    std::string error;
    const bool ok=producer(p.view,a.s,a.w,a.input.as<float>(),a.output.as<float>(),a.ticket.as<K::Qwen4EP4QsaTicket>(),t,{},&mmq,st.s,error);
    need(ok,error);
}
void commit(World& a,const Weights& p,int t,Stream& st,const K::Qwen4EP4QsaTicket* ticket=nullptr){std::string error;need(K::qwen4_ep4_qsa_commit(p.view,a.s,a.w,ticket?ticket:a.ticket.as<K::Qwen4EP4QsaTicket>(),t,a.keep.as<int32_t>(),{},st.s,error),error);}
void set_position(World& a,int pos){ck(cudaMemcpy(&a.s.frontier->position,&pos,sizeof(pos),cudaMemcpyHostToDevice),"reference position");}
// Copy only numerical storage. Generation/serial/ownership never move backwards.
void clone_numeric(World& dst,const Buffer& src,int pos,Stream& st){
    const size_t bytes=reinterpret_cast<uint8_t*>(dst.s.frontier)-dst.state.data;
    ck(cudaMemcpyAsync(dst.state.data,src.data,bytes,cudaMemcpyDeviceToDevice,st.s),"clone numeric prefix");st.sync();set_position(dst,pos);st.join_default();
}
std::vector<uint8_t> logical(World& a,bool spare=true){
    const auto f=a.frontier();need(f.position>=0&&f.position<=CELLS,"logical position");const auto raw=a.state.read();std::vector<uint8_t> result;
    auto append=[&](const void* p,size_t n){const size_t off=static_cast<const uint8_t*>(p)-a.state.data;need(off+n<=raw.size(),"logical extent");result.insert(result.end(),raw.begin()+off,raw.begin()+off+n);};
    append(a.s.k,size_t(f.position)*256);append(a.s.v,size_t(f.position)*256);append(a.s.k_scale,size_t(f.position)*8);append(a.s.v_scale,size_t(f.position)*8);
    append(a.s.pooled,size_t(f.position/4+(spare?1:0))*512);append(a.s.tail,1536);append(a.s.dead,512);append(a.s.block_pos,4);append(&a.s.frontier->position,4);
    return result;
}
void finite_output(World& a,int t){const auto raw=a.output.read();bool nonzero=false;for(size_t i=0;i<size_t(t)*N;++i){float f;std::memcpy(&f,raw.data()+i*4,4);need(std::isfinite(f),"nonfinite output");nonzero|=f!=0;}need(nonzero,"trivial zero output");for(size_t i=size_t(t)*N*4;i<raw.size();++i)need(raw[i]==0xff,"inactive output row changed");}
void reference_quant(World& a,const float* x,int t,Stream& st){if(t<=8)K::native_quantize_q8_1(x,a.w.xq,N,t,st.s);else M::quantize(x,a.w.row_ids,a.w.xq,8,N,N,t,st.s);}
void reference_project(World& a,const void* w,float* y,int rows,int t,M::Context& ctx,Stream& st){
    if(t<=8)K::native_mmvq(8,w,a.w.xq,y,N,rows,t,st.s);
    else {M::Product p;p.w=w;p.type=8;p.w_rows=rows;p.w_cols=N;p.expert_bytes=M::matrix_bytes(8,rows,N);p.n=1;p.xq=a.w.xq;p.bounds=a.w.bounds;p.ids=a.w.row_ids;p.total_rows=t;p.max_rows=t;p.dst=y;p.ld_dst=rows;ctx.run(p,st.s);}
}
void reference_prepare(World& a,const Weights& p,int t,int base,M::Context& ctx,Stream& st){
    std::vector<int32_t> steps(t*4),qpos(t*8),kpos(t),ipos(t*4),ids(t);const int32_t bounds[]={0,t};
    for(int j=0;j<t;++j){const int pos=base+j,n=pos+1;steps[j*4]=pos;steps[j*4+1]=n;steps[j*4+2]=n/4;steps[j*4+3]=std::min(n,2051);kpos[j]=pos;ids[j]=j;for(int h=0;h<8;++h)qpos[j*8+h]=pos;for(int h=0;h<4;++h)ipos[j*4+h]=pos;}
    auto put=[&](void* dst,const void* src,size_t bytes){ck(cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice),"reference metadata");};
    put(a.w.steps,steps.data(),steps.size()*4);put(a.w.q_positions,qpos.data(),qpos.size()*4);put(a.w.k_positions,kpos.data(),kpos.size()*4);put(a.w.index_positions,ipos.data(),ipos.size()*4);put(a.w.row_ids,ids.data(),ids.size()*4);put(a.w.bounds,bounds,8);st.join_default();
    reference_quant(a,a.input.as<float>(),t,st);reference_project(a,p.view.q,a.w.qfull,4096,t,ctx,st);reference_project(a,p.view.k,a.w.kcur,256,t,ctx,st);reference_project(a,p.view.v,a.w.vcur,256,t,ctx,st);
    K::bf16_gemv_fp32_mmvf_cols(a.input.as<float>(),p.view.index_k,a.w.index_raw,N,128,t,st.s);K::bf16_gemv_fp32_mmvf_cols(a.input.as<float>(),p.view.index_q,a.w.index_q,N,512,t,st.s);
    K::native_qsa_rms_norm_rope(a.w.qfull,512,p.view.q_norm,a.w.qcur,t*8,256,64,1e-6f,{},a.w.q_positions,st.s);
    K::native_qsa_rms_norm_rope(a.w.kcur,256,p.view.k_norm,a.w.kcur,t,256,64,1e-6f,{},a.w.k_positions,st.s);
    K::native_qsa_rms_norm_rope(a.w.index_q,128,p.view.index_q_norm,a.w.index_q,t*4,128,64,1e-6f,{},a.w.index_positions,st.s);
}
K::QsaShapes geometry(){return {8,1,256,64,4,128,4,2048,4};}
void reference_append(World& a,const Weights& p,int j,Stream& st){
    const auto g=geometry();K::kv_append_q8_step(a.s.k,a.s.v,a.s.k_scale,a.s.v_scale,a.s.page_table,a.w.steps+j*4,a.w.kcur+j*256,a.w.vcur+j*256,g,st.s);
    K::QsaIndexerBuffers idx{a.s.tail,a.s.dead,a.s.pooled,a.s.block_pos};
    K::native_qsa_indexer_append(a.w.index_raw+j*128,a.w.steps+j*4,0,p.view.index_k_norm,1e-6f,idx,g,CELLS,{},st.s);
}
void reference_consume(World& a,const Weights& p,int t,int base,M::Context& ctx,Stream& st){
    const auto g=geometry();constexpr int cap=2051,blocks=CELLS/4+2;
    K::QsaAttnPools pools;pools.k_q=a.s.k;pools.v_q=a.s.v;pools.k_scale=a.s.k_scale;pools.v_scale=a.s.v_scale;pools.page_table=a.s.page_table;
    // Chronological single-query baseline: each score sees only the state built
    // so far. It shares pinned projection/attention kernels, not the new batched
    // transaction, KV writer or speculative pooled-prefix dataflow.
    for(int j=0;j<t;++j){
        reference_append(a,p,j,st);K::qsa_block_scores(a.s.pooled,a.s.dead,a.w.index_q+j*512,a.w.steps+j*4,1,blocks,g,a.w.scores,st.s);
        K::qsa_block_topk(a.w.scores,a.w.steps+j*4,1,blocks,cap,g,a.w.selected,st.s);
        K::qsa_decode_attn_chunks_only(a.w.qcur+j*N,pools,a.w.selected,a.w.steps+j*4,cap,g,a.w.attn_scratch,1,0,st.s);
        K::qsa_decode_attn_merge_only(a.w.steps+j*4,cap,g,a.w.attn_scratch,a.w.attn+j*N,1,1,st.s);
    }
    K::native_qsa_gate_apply(a.w.attn,a.w.qfull,a.w.gated,t*8,256,st.s);reference_quant(a,a.w.gated,t,st);reference_project(a,p.view.out,a.output.as<float>(),2048,t,ctx,st);st.sync();set_position(a,base+t);
}
void case_numeric(World& a,World& ref,const Weights& weights,const std::vector<float>& input,const Buffer& prefix,int base,int t,int keep,M::Context& ctx,Stream& st,int segment,Producer producer){
    clone_numeric(a,prefix,base,st);clone_numeric(ref,prefix,base,st);a.set_input(input,base,t);ref.set_input(input,base,t);a.set_keep(keep);st.join_default();
    ck(cudaMemsetAsync(a.output.data,0xff,a.output.bytes,st.s),"output poison");ck(cudaMemsetAsync(ref.output.data,0xff,ref.output.bytes,st.s),"reference output poison");st.sync();const auto before=logical(a,false);
    produce(a,weights,t,ctx,st,producer);st.sync();need(a.status()==0,"produce status");need(logical(a,false)==before,"produce changed accepted prefix");
    reference_prepare(ref,weights,t,base,ctx,st);reference_consume(ref,weights,t,base,ctx,st);
    finite_output(a,t);finite_output(ref,t);const auto got=a.output.read(),expected=ref.output.read();need(got==expected,"complete producer serial-consumer mismatch");
    clone_numeric(ref,prefix,base,st);for(int j=0;j<keep;++j)reference_append(ref,weights,j,st);st.sync();set_position(ref,base+keep);
    commit(a,weights,t,st);st.sync();need(a.status()==0&&logical(a)==logical(ref),"committed prefix/state mismatch");
    const auto accepted=logical(a);commit(a,weights,t,st);st.sync();need(a.status()!=0&&logical(a)==accepted,"duplicate commit changed state");
    if(producer==kRows2&&t<=8){
        // Independent transaction shape: rebuild this keep with T1 at each
        // accepted position, after verifying the chronological legacy oracle.
        clone_numeric(ref,prefix,base,st);ref.set_keep(1);st.join_default();
        for(int j=0;j<keep;++j){
            ref.set_input(input,base+j,1);st.join_default();
            produce(ref,weights,1,ctx,st,kRows2);commit(ref,weights,1,st);st.sync();
            need(ref.status()==0&&ref.frontier().position==base+j+1,"own T1 frontier");
            const auto one=ref.output.read();
            need(std::memcmp(one.data(),got.data()+size_t(j)*N*4,N*4)==0,"own T1 accepted output");
        }
        need(logical(ref)==accepted,"own T1 accepted state");
        std::printf("{\"kind\":\"own_t1\",\"segment\":%d,\"base\":%d,\"T\":%d,\"keep\":%d,\"accepted_words\":%d,\"state_exact\":true}\n",segment,base,t,keep,keep*N);
    }
    a.guards();ref.guards();std::printf("{\"kind\":\"numeric\",\"segment\":%d,\"base\":%d,\"T\":%d,\"keep\":%d,\"full_output_words\":%d,\"serial_consumer_exact\":true,\"commit_exact\":true,\"duplicate_rejected\":true}\n",segment,base,t,keep,t*N);
}
void transaction_checks(World& a,World& other,const Weights& weights,const std::vector<float>& input,M::Context& ctx,Stream& st,int segment,Producer producer){
    reset(a,st);reset(other,st);a.set_input(input,0,2);other.set_input(input,2,2);a.set_keep(0);other.set_keep(0);Buffer old(sizeof(K::Qwen4EP4QsaTicket));st.join_default();
    produce(a,weights,2,ctx,st,producer);ck(cudaMemcpyAsync(old.data,a.ticket.data,old.bytes,cudaMemcpyDeviceToDevice,st.s),"retain ticket");commit(a,weights,2,st);st.sync();const auto empty=logical(a);
    // Replacement scratch on the SAME state must issue a new authoritative serial.
    auto original=other.s;other.s=a.s;
    produce(other,weights,2,ctx,st,producer);st.sync();K::Qwen4EP4QsaTicket first,last;ck(cudaMemcpy(&first,old.data,sizeof(first),cudaMemcpyDeviceToHost),"old ticket");ck(cudaMemcpy(&last,other.ticket.data,sizeof(last),cudaMemcpyDeviceToHost),"new ticket");need(first.serial!=last.serial,"replacement scratch reused serial");
    commit(other,weights,2,st,old.as<K::Qwen4EP4QsaTicket>());st.sync();need(other.status()!=0&&logical(a)==empty,"stale cross-scratch commit accepted");other.s=original;
    // An outstanding A prevents B from starting, without destroying A's ticket.
    produce(a,weights,2,ctx,st,producer);st.sync();other.s=a.s;produce(other,weights,2,ctx,st,producer);st.sync();need(other.status()!=0,"second pending scratch admitted");other.s=original;commit(a,weights,2,st);st.sync();need(a.status()==0&&logical(a)==empty,"non-owner failure destroyed pending owner");
    // New window at the same position, old ticket, invalid keep and RESET freshness.
    produce(a,weights,2,ctx,st,producer);st.sync();a.set_keep(3);st.join_default();commit(a,weights,2,st);st.sync();need(a.status()!=0&&logical(a)==empty,"invalid keep changed prefix");a.set_keep(0);st.join_default();
    produce(a,weights,2,ctx,st,producer);ck(cudaMemcpyAsync(old.data,a.ticket.data,old.bytes,cudaMemcpyDeviceToDevice,st.s),"pre-reset ticket");st.sync();const auto generation=a.frontier().generation;reset(a,st);need(a.frontier().generation>generation,"reset generation reused");produce(a,weights,2,ctx,st,producer);commit(a,weights,2,st,old.as<K::Qwen4EP4QsaTicket>());st.sync();need(a.status()!=0&&logical(a)==empty,"pre-reset ticket accepted");
    produce(a,weights,2,ctx,st,producer);st.sync();K::Qwen4EP4QsaTicket foreign;ck(cudaMemcpy(&foreign,a.ticket.data,sizeof(foreign),cudaMemcpyDeviceToHost),"foreign ticket fixture");foreign.state_cookie=reinterpret_cast<uint64_t>(other.s.frontier);old.put(&foreign);st.join_default();commit(a,weights,2,st,old.as<K::Qwen4EP4QsaTicket>());st.sync();need(a.status()!=0&&logical(a)==empty,"foreign state cookie accepted");
    set_position(a,CELLS);st.join_default();produce(a,weights,2,ctx,st,producer);st.sync();need(a.status()!=0&&a.frontier().position==CELLS,"device capacity bound admitted");reset(a,st);
    std::string error;need(!producer(weights.view,a.s,a.w,a.input.as<float>(),a.input.as<float>(),a.ticket.as<K::Qwen4EP4QsaTicket>(),2,{},&ctx,st.s,error),"input output alias admitted");
    need(!producer(weights.view,a.s,a.w,a.input.as<float>(),a.output.as<float>(),a.ticket.as<K::Qwen4EP4QsaTicket>(),513,{},&ctx,st.s,error),"T bound admitted");
    a.guards();other.guards();old.guard();std::printf("{\"kind\":\"transactions\",\"segment\":%d,\"keep0\":true,\"fresh_scratch_serial\":true,\"single_pending_state_owner\":true,\"invalid_keep\":true,\"reset_stale_rejected\":true,\"foreign_state_rejected\":true,\"device_capacity_guard\":true,\"host_bounds_alias\":true}\n",segment);
}
void graph_checks(World& a,const Weights& weights,const std::vector<float>& input,M::Context& ctx,Stream& st,int segment,int t,Producer producer){
    reset(a,st);constexpr int base=2056;
    for(int p=0;p<base;){const int n=std::min(512,base-p);a.set_input(input,p,n);a.set_keep(n);st.join_default();produce(a,weights,n,ctx,st,producer);commit(a,weights,n,st);st.sync();need(a.status()==0,"graph prefix");p+=n;}
    a.set_input(input,base,t);a.set_keep(0);st.join_default();produce(a,weights,t,ctx,st,producer);commit(a,weights,t,st);st.sync();need(a.status()==0,"graph warmup");const auto empty=logical(a);
    Graph g(st.s,1,[&]{produce(a,weights,t,ctx,st,producer);commit(a,weights,t,st);});
    g.run();st.sync();const auto first=a.output.read();need(a.status()==0&&logical(a)==empty,"graph A state");
    a.set_input(input,512,t);st.join_default();g.run();st.sync();const auto second=a.output.read();need(a.status()==0&&logical(a)==empty&&second!=first,"graph B refresh");
    a.set_input(input,base,t);st.join_default();g.run();st.sync();need(a.output.read()==first&&a.status()==0&&logical(a)==empty,"graph A replay");
    double legacy_us=0;
    if(producer==kLegacy){
        Graph timed(st.s,8,[&]{produce(a,weights,t,ctx,st,producer);commit(a,weights,t,st);});std::vector<double> us;
        for(int i=0;i<4;++i)us.push_back(timed.time(st));need(a.status()==0&&logical(a)==empty,"timed graph state");std::sort(us.begin(),us.end());legacy_us=(us[1]+us[2])*0.5;
    }
    a.set_keep(t);st.join_default();const auto gen=a.frontier().generation;
    Graph fresh(st.s,1,[&]{std::string error;need(K::qwen4_ep4_qsa_reset(a.s,a.w,st.s,error),error);produce(a,weights,t,ctx,st,producer);commit(a,weights,t,st);});
    fresh.run();st.sync();const auto out=a.output.read(),state=logical(a);fresh.run();st.sync();need(a.output.read()==out&&logical(a)==state&&a.frontier().generation==gen+2&&a.status()==0,"captured reset generation/state");
    a.guards();
    if(producer==kRows2){
        std::printf("{\"kind\":\"rows2_capture\",\"segment\":%d,\"base\":2056,\"T\":%d,\"ABA\":true,\"reset_generation_unique\":true}\n",segment,t);
        return;
    }
    std::printf("{\"kind\":\"capture\",\"segment\":%d,\"base\":2056,\"T\":%d,\"ABA\":true,\"reset_generation_unique\":true,\"full_produce_commit0_us\":%.6f,\"performance_baseline_claim\":false}\n",segment,t,legacy_us);
}
// Same addresses, bytes, graph length and unchanged keep0 state for both arms.
// This is an isolated local producer discriminator, not a rank or PP4 comparison.
void paired_local_cost(World& a,const Weights& weights,const std::vector<float>& input,
                       const Buffer& prefix,int base,int t,M::Context& ctx,Stream& st,int segment){
    clone_numeric(a,prefix,base,st);a.set_input(input,base,t);a.set_keep(0);st.join_default();
    ck(cudaMemsetAsync(a.output.data,0xff,a.output.bytes,st.s),"paired output poison");st.sync();
    const auto accepted=logical(a);
    constexpr int repeats=8,cycles=8;
    auto body=[&](Producer p){produce(a,weights,t,ctx,st,p);commit(a,weights,t,st);};
    // Prime the exact widths before capture, including lazy MMQ tiles at T9/T512.
    body(kLegacy);st.sync();need(a.status()==0,"paired legacy warmup");
    finite_output(a,t);const auto expected=a.output.read();
    body(kRows2);st.sync();need(a.status()==0&&a.output.read()==expected&&logical(a)==accepted,"paired Rows2 warmup");
    Graph legacy(st.s,repeats,[&]{body(kLegacy);}),rows2(st.s,repeats,[&]{body(kRows2);});
    legacy.run();rows2.run();rows2.run();legacy.run();st.sync();
    std::array<double,cycles*4> us{};
    for(int i=0;i<cycles*4;++i)us[i]=(i%4==0||i%4==3?legacy:rows2).time(st);
    auto check=[&](Graph& graph){
        graph.run();st.sync();
        const auto f=a.frontier();
        need(a.status()==0&&f.position==base&&f.pending_owner==0&&a.output.read()==expected&&logical(a)==accepted,
             "paired graph output/accepted state");
    };
    check(legacy);check(rows2);a.guards();
    for(int i=0;i<cycles*4;++i)std::printf("{\"kind\":\"local_abba\",\"segment\":%d,\"base\":%d,\"T\":%d,\"cycle\":%d,\"ordinal\":%d,\"arm\":\"%s\",\"launches_per_graph\":%d,\"produce_commit0_us\":%.6f}\n",
        segment,base,t,i/4,i%4,i%4==0||i%4==3?"legacy":"rows2",repeats,us[i]);
}
} // namespace
int main(int argc,char** argv){
    std::setvbuf(stdout,nullptr,_IONBF,0);
    try{
        const bool rows2=argc==6&&std::strcmp(argv[5],"--output-rows2")==0;
        need(argc==5||rows2,"usage: ep4_qsa_probe dense_weights indexer_weights mixed_t4096_f16 device [--output-rows2]");
        const Producer producer=rows2?kRows2:kLegacy;
        const int device=std::stoi(argv[4]);need(device>=0&&device<4,"device");ck(cudaSetDevice(device),"device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"properties");need(prop.warpSize==64&&!std::strncmp(prop.gcnArchName,"gfx906",6),"gfx906");
        auto half=load<uint16_t>(argv[3],size_t(4096)*N);std::vector<float> input(half.size());for(size_t i=0;i<input.size();++i){const _Float16 h=std::bit_cast<_Float16>(half[i]);input[i]=static_cast<float>(h);need(std::isfinite(input[i]),"nonfinite retained input");}
        K::native_mmvq_set_multi_exact(true);Stream st;M::Context ctx;
        std::printf("{\"kind\":\"identity\",\"math\":\"%s\",\"inputs\":\"actual retained layer3 roundedF16 expandedF32\",\"prestate\":\"own producer prefix reconstructed from retained rows, not original model prestate\",\"oracle\":\"same declared batch projections plus chronological existing KV/indexer/G8 consumers\",\"global_geometry\":\"Q16/KV2 unchanged, localQ8/KV1\",\"quality_claim\":false}\n",rows2?K::kQwen4EP4QsaOutputRows2Math:K::kQwen4EP4QsaMath);
        const std::vector<int> widths=rows2?std::vector<int>(kRows2Widths.begin(),kRows2Widths.end()):std::vector<int>{1,2,3,512};
        int cases=0;
        for(int segment=0;segment<2;++segment){
            Weights weights(argv[1],argv[2],segment);World a,ref;Buffer prefix(a.state.bytes);st.join_default();reset(a,st);reset(ref,st);
            transaction_checks(a,ref,weights,input,ctx,st,segment,producer);
            for(int base:{0,2056}){
                reset(a,st);reset(ref,st);
                for(int p=0;p<base;){const int t=std::min(512,base-p);a.set_input(input,p,t);a.set_keep(t);st.join_default();produce(a,weights,t,ctx,st,producer);commit(a,weights,t,st);st.sync();need(a.status()==0,"prefix build");p+=t;}
                ck(cudaMemcpyAsync(prefix.data,a.state.data,a.state.bytes,cudaMemcpyDeviceToDevice,st.s),"retain numerical prefix");st.sync();
                for(int t:widths){
                    std::vector<int> keeps;
                    if(t<=8)for(int keep=0;keep<=t;++keep)keeps.push_back(keep);else keeps={0,1,t/2,t};
                    for(int keep:keeps){case_numeric(a,ref,weights,input,prefix,base,t,keep,ctx,st,segment,producer);++cases;}
                }
                if(rows2)for(int t:widths)paired_local_cost(a,weights,input,prefix,base,t,ctx,st,segment);
            }
            for(int t:widths)graph_checks(a,weights,input,ctx,st,segment,t,producer);
            weights.check();prefix.guard();
        }
        std::printf("{\"status\":\"%s\",\"numeric_cases\":%d,\"segments\":2,\"runtime_qualified\":false,\"original_prestate_claim\":false,\"quality_claim\":false}\n",rows2?"QSA2_OUTPUT_ROWS2_LOCAL_OWN_STATE_PASS":"QSA2_COMPLETE_PRODUCER_OWN_STATE_PASS",cases);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"ep4_qsa_probe: %s\n",e.what());return 1;}
}
