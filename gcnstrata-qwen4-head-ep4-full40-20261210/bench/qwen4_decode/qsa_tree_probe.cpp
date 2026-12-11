// Ancestor QSA correctness oracle. Synthetic bounded component, no TG claim.
// Every node is compared with unchanged native linear append/score/topk/INT8
// attention. Candidate graphs replay A -> changed B -> A at fixed addresses.
#include "strata/kernels/qwen4_qsa_tree.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/core/qwen4_micro_pipeline.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace K=strata::kernels;
namespace {
void need(bool v,const char* why) {if(!v)throw std::runtime_error(why);}
void ck(cudaError_t e,const char* why) {if(e!=cudaSuccess)throw std::runtime_error(std::string(why)+": "+cudaGetErrorString(e));}
size_t checked=0;
struct Buffer {
    uint8_t* allocation=nullptr;uint8_t* p=nullptr;size_t bytes=0;
    Buffer()=default;Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){if(allocation)cudaFree(allocation);}
    void init(size_t n) {need(!allocation&&n,"buffer extent");bytes=n;ck(cudaMalloc((void**)&allocation,n+512),"allocate");p=allocation+256;ck(cudaMemset(allocation,0xa7,n+512),"guard clear");ck(cudaStreamSynchronize(nullptr),"publish guards to nonblocking probe stream");}
    template<class T>T* as()const{return reinterpret_cast<T*>(p);}
    void put(const void* src,size_t n){need(n==bytes,"upload extent");ck(cudaMemcpy(p,src,n,cudaMemcpyHostToDevice),"upload");ck(cudaStreamSynchronize(nullptr),"publish upload to nonblocking probe stream");}
    template<class T>void put(const std::vector<T>& v){put(v.data(),v.size()*sizeof(T));}
    std::vector<uint8_t> get(size_t off=0,size_t n=0)const {
        if(!n)n=bytes-off;need(off+n<=bytes,"read extent");std::vector<uint8_t>b(n);ck(cudaMemcpy(b.data(),p+off,n,cudaMemcpyDeviceToHost),"readback");return b;
    }
    void exact(const void* expected,size_t n,size_t off,const char* what)const {
        const auto b=get(off,n);
        if(std::memcmp(b.data(),expected,n)) {
            const auto* wanted=static_cast<const uint8_t*>(expected);
            size_t first=0;while(first<n&&b[first]==wanted[first])++first;
            throw std::runtime_error(std::string("bit mismatch: ")+what+" byte="+std::to_string(first)+
                " offset="+std::to_string(off)+" actual="+std::to_string(b[first])+" expected="+std::to_string(wanted[first]));
        }
        checked+=n;
    }
    void guard()const {
        std::array<uint8_t,512>b;ck(cudaMemcpy(b.data(),allocation,256,cudaMemcpyDeviceToHost),"guard front");ck(cudaMemcpy(b.data()+256,p+bytes,256,cudaMemcpyDeviceToHost),"guard back");
        for(auto x:b)need(x==0xa7,"canary overwritten");
    }
};
struct Graph {
    cudaGraphExec_t exec=nullptr;
    ~Graph(){if(exec)cudaGraphExecDestroy(exec);}
    template<class F>void capture(cudaStream_t stream,F fn) {
        ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin graph");fn();cudaGraph_t g=nullptr;ck(cudaStreamEndCapture(stream,&g),"end graph");
        const auto e=cudaGraphInstantiate(&exec,g,nullptr,nullptr,0);cudaGraphDestroy(g);ck(e,"instantiate graph");ck(cudaGraphUpload(exec,stream),"upload graph");ck(cudaStreamSynchronize(stream),"graph upload join");
    }
};
struct Pools {
    Buffer k,v,ks,vs;
    void init(int pages){k.init(size_t(pages)*2*4*256);v.init(k.bytes);ks.init(size_t(pages)*2*4*4*2);vs.init(ks.bytes);}
    K::QsaAttnPools view(const int32_t* table)const {K::QsaAttnPools p;p.k_q=k.as<int8_t>();p.v_q=v.as<int8_t>();p.k_scale=ks.as<uint16_t>();p.v_scale=vs.as<uint16_t>();p.page_table=table;return p;}
};
struct Frame {
    int n,np;std::vector<int32_t>paths,steps;std::vector<float>raw,k,v,qidx,q,tail,dead;
    Frame(int count,int base,bool changed,const K::QsaShapes& shape):n(count),np(base),paths(64,-1),steps(8*K::kStepCount),
      raw(8*128),k(8*512),v(8*512),qidx(8*512),q(8*4096),tail(3*128),dead(128) {
        std::array<int,8>depth{};
        for(int row=0;row<n;++row) {
            const int parent=row? (changed?row-1:(row-1)/2):-1;
            if(parent>=0) {depth[row]=depth[parent]+1;for(int j=0;j<8;++j)paths[row*8+j]=paths[parent*8+j];}
            paths[row*8+depth[row]]=row;K::qsa_step_fill(steps.data()+row*K::kStepCount,np+depth[row],shape);
        }
        for(auto* values:{&raw,&k,&v,&qidx,&q})for(size_t i=0;i<values->size();++i)
            (*values)[i]=float(int((i*17+(changed?71:19))%113)-56)*(changed?0.03125f:0.015625f);
        for(size_t i=0;i<tail.size();++i)tail[i]=np?float(int(i%31)-15)*0.03125f:0.0f;
        for(size_t i=0;i<dead.size();++i)dead[i]=np?float(int(i%29)-14)*0.0625f:0.0f;
    }
};
struct Probe {
    bool batched_attention=false;
    bool micro=false;
    const int max_cells,pages,max_blocks,cap=2051;const K::QsaShapes shape=K::qsa_real_shapes();K::RopeScaling scaling;
    cudaStream_t stream=nullptr;
    Buffer paths,steps,raw,kcur,vcur,qidx,q,tail,dead,block,gamma,prefix,table,node_steps,node_table,accepted,keep,active;
    Buffer out_pooled,out_tail,out_dead,out_block,out_tables,scores,ids,attention,scratch,error;
    Buffer ref_tail,ref_dead,ref_pooled,ref_block,ref_scores,ref_ids,ref_attention,ref_scratch;
    Buffer full_raw,full_k,full_v,full_qidx,full_q;
    Pools shared,nodes,reference;
    std::vector<uint8_t> original_k,original_v,original_ks,original_vs;
    std::vector<float> original_prefix;
    std::vector<Buffer*> buffers;
    std::array<std::unique_ptr<Graph>,9> commit_graphs;
    explicit Probe(int cells):max_cells(cells),pages((cells+3)/4),max_blocks(cells/4+2) {
        scaling.freq_base=1e7;ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
        const auto alloc=[&](Buffer& b,size_t bytes){b.init(bytes);buffers.push_back(&b);};
        for(auto* b:{&paths})alloc(*b,64*4);for(auto* b:{&steps,&node_steps})alloc(*b,8*K::kStepCount*4);
        alloc(raw,8*128*4);for(auto* b:{&kcur,&vcur,&qidx})alloc(*b,8*512*4);alloc(q,8*4096*4);
        alloc(full_raw,raw.bytes);alloc(full_k,kcur.bytes);alloc(full_v,vcur.bytes);alloc(full_qidx,qidx.bytes);alloc(full_q,q.bytes);
        for(auto* b:{&tail,&ref_tail})alloc(*b,3*128*4);for(auto* b:{&dead,&gamma,&out_dead,&ref_dead})alloc(*b,128*4);
        for(auto* b:{&block,&ref_block,&error})alloc(*b,4);for(auto* b:{&prefix,&ref_pooled})alloc(*b,size_t(max_blocks)*128*4);
        alloc(table,size_t(pages)*4);alloc(node_table,2*4);for(auto* b:{&out_pooled,&out_tail})alloc(*b,8*3*128*4);
        alloc(accepted,8*4);alloc(keep,4);alloc(active,4);
        alloc(out_block,8*4);alloc(out_tables,size_t(8)*pages*4);alloc(scores,size_t(8)*max_blocks*4);alloc(ids,8*cap*4);alloc(attention,8*4096*4);
        alloc(scratch,8*K::qsa_decode_attn_scratch_floats(cap,shape)*4);alloc(ref_scores,size_t(max_blocks)*4);alloc(ref_ids,cap*4);alloc(ref_attention,4096*4);alloc(ref_scratch,K::qsa_decode_attn_scratch_floats(cap,shape)*4);
        shared.init(pages+24);reference.init(pages);nodes.init(2);
        for(auto* p:{&shared,&reference,&nodes})for(auto* b:{&p->k,&p->v,&p->ks,&p->vs})buffers.push_back(b);
        original_k.resize(reference.k.bytes);original_v.resize(reference.v.bytes);original_ks.resize(reference.ks.bytes);original_vs.resize(reference.vs.bytes);
        for(size_t i=0;i<original_k.size();++i){original_k[i]=uint8_t(int(i%201)-100);original_v[i]=uint8_t(int((i*13)%199)-99);}
        for(size_t i=0;i<original_ks.size();i+=2){const uint16_t a=0x1c00,b=0x2400;std::memcpy(original_ks.data()+i,&a,2);std::memcpy(original_vs.data()+i,&b,2);}
        ck(cudaMemcpy(shared.k.p,original_k.data(),original_k.size(),cudaMemcpyHostToDevice),"prefix K");ck(cudaMemcpy(shared.v.p,original_v.data(),original_v.size(),cudaMemcpyHostToDevice),"prefix V");
        ck(cudaMemcpy(shared.ks.p,original_ks.data(),original_ks.size(),cudaMemcpyHostToDevice),"prefix KS");ck(cudaMemcpy(shared.vs.p,original_vs.data(),original_vs.size(),cudaMemcpyHostToDevice),"prefix VS");
        original_prefix.resize(size_t(max_blocks)*128);for(size_t i=0;i<original_prefix.size();++i)original_prefix[i]=float(int((i*11)%127)-63)/64.0f;prefix.put(original_prefix);
        std::vector<float>gn(128);for(int i=0;i<128;++i)gn[i]=0.75f+float(i%17)/64;gamma.put(gn);
        std::vector<int32_t>tab(pages);for(int i=0;i<pages;++i)tab[i]=i;table.put(tab);node_table.put(std::vector<int32_t>{0,1});
        std::vector<int32_t>ns(8*K::kStepCount);for(int i=0;i<8;++i)K::qsa_step_fill(ns.data()+i*K::kStepCount,i,shape);node_steps.put(ns);
    }
    ~Probe(){if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}}
    K::Qwen4QsaTreeView view(int n)const{return {paths.as<int32_t>(),steps.as<int32_t>(),n,max_cells};}
    void upload(const Frame& f) {
        paths.put(f.paths);steps.put(f.steps);raw.put(f.raw);kcur.put(f.k);vcur.put(f.v);qidx.put(f.qidx);q.put(f.q);tail.put(f.tail);dead.put(f.dead);
        if(micro){full_raw.put(f.raw);full_k.put(f.k);full_v.put(f.v);full_qidx.put(f.qidx);full_q.put(f.q);}
        const int32_t bp=f.np>=4?(f.np/4-1)*4:0;block.put(&bp,4);
    }
    void run_micro(int n,bool inspect) {
        ck(cudaMemsetAsync(error.p,0,4,stream),"clear micro error");
        for(auto* b:{&raw,&kcur,&vcur,&qidx,&q,&out_pooled,&out_tail,&out_block,&out_tables,&scores,&ids,&attention})
            ck(cudaMemsetAsync(b->p,0xcd,b->bytes,stream),"poison future micro rows");
        const int groups=strata::core::qwen4_micro_pipeline_groups(n,4);
        for(int g=0;g<groups;++g){
            const int first=strata::core::qwen4_micro_pipeline_begin(n,groups,g),end=strata::core::qwen4_micro_pipeline_begin(n,groups,g+1),count=end-first;
            for(const auto item:{std::pair<Buffer*,Buffer*>(&raw,&full_raw),{&kcur,&full_k},{&vcur,&full_v},{&qidx,&full_qidx},{&q,&full_q}}){
                const size_t stride=item.first->bytes/8;
                ck(cudaMemcpyAsync(item.first->p+first*stride,item.second->p+first*stride,count*stride,cudaMemcpyDeviceToDevice,stream),"publish micro inputs");
            }
            K::Qwen4QsaTreeIndexer idx{out_pooled.as<float>(),out_tail.as<float>(),out_dead.as<float>(),out_block.as<int32_t>()};
            need(K::qwen4_qsa_tree_indexer_rows(view(n),first,count,raw.as<float>(),tail.as<float>(),dead.as<float>(),block.as<int32_t>(),gamma.as<float>(),1e-6f,idx,shape,0,scaling,error.as<uint32_t>(),stream),"micro indexer admission");
            K::qsa_block_scores(prefix.as<float>(),out_dead.as<float>(),qidx.as<float>()+first*512,steps.as<int32_t>()+first*K::kStepCount,count,max_blocks,shape,scores.as<float>()+size_t(first)*max_blocks,stream);
            need(K::qwen4_qsa_tree_score_patch_rows(view(n),first,count,out_pooled.as<float>(),qidx.as<float>(),max_blocks,scores.as<float>(),error.as<uint32_t>(),stream),"micro score admission");
            K::qsa_block_topk(scores.as<float>()+size_t(first)*max_blocks,steps.as<int32_t>()+first*K::kStepCount,count,max_blocks,cap,shape,ids.as<int32_t>()+first*cap,stream);
            K::kv_append_q8_steps(nodes.k.as<int8_t>(),nodes.v.as<int8_t>(),nodes.ks.as<uint16_t>(),nodes.vs.as<uint16_t>(),node_table.as<int32_t>(),node_steps.as<int32_t>()+first*K::kStepCount,K::kStepCount,kcur.as<float>()+first*512,vcur.as<float>()+first*512,512,count,shape,stream,nullptr);
            K::Qwen4QsaTreeKv dst{shared.k.as<int8_t>(),shared.v.as<int8_t>(),shared.ks.as<uint16_t>(),shared.vs.as<uint16_t>(),out_tables.as<int32_t>(),pages};
            need(K::qwen4_qsa_tree_kv_rows(view(n),first,count,table.as<int32_t>(),nodes.view(node_table.as<int32_t>()),dst,error.as<uint32_t>(),stream),"micro KV admission");
            K::QsaAttnPoolsRows rows;rows.n=count;for(int r=0;r<count;++r)rows.p[r]=shared.view(out_tables.as<int32_t>()+size_t(first+r)*pages);
            need(K::qwen4_tree_qsa_attn_batch(q.as<float>()+size_t(first)*4096,rows,ids.as<int32_t>()+first*cap,steps.as<int32_t>()+first*K::kStepCount,cap,shape,scratch.as<float>(),attention.as<float>()+size_t(first)*4096,count,stream),"micro attention admission");
            if(inspect){
                ck(cudaStreamSynchronize(stream),"micro group inspection");const uint32_t zero=0;error.exact(&zero,4,0,"micro ordered device status");
                for(auto* b:{&out_pooled,&out_tail,&out_block,&out_tables,&scores,&ids,&attention})if(end<8){
                    const auto future=b->get(size_t(end)*b->bytes/8,size_t(8-end)*b->bytes/8);
                    for(auto x:future)need(x==0xcd,"future micro output row written");checked+=future.size();
                }
                for(auto* b:buffers)b->guard();
            }
        }
    }
    void run(int n,bool inspect=false) {
        if(micro){run_micro(n,inspect);return;}
        ck(cudaMemsetAsync(error.p,0,4,stream),"clear error");
        K::Qwen4QsaTreeIndexer idx{out_pooled.as<float>(),out_tail.as<float>(),out_dead.as<float>(),out_block.as<int32_t>()};
        need(K::qwen4_qsa_tree_indexer(view(n),raw.as<float>(),tail.as<float>(),dead.as<float>(),block.as<int32_t>(),gamma.as<float>(),1e-6f,idx,shape,0,scaling,error.as<uint32_t>(),stream),"tree indexer admission");
        K::qsa_block_scores(prefix.as<float>(),out_dead.as<float>(),qidx.as<float>(),steps.as<int32_t>(),n,max_blocks,shape,scores.as<float>(),stream);
        need(K::qwen4_qsa_tree_score_patch(view(n),out_pooled.as<float>(),qidx.as<float>(),max_blocks,scores.as<float>(),error.as<uint32_t>(),stream),"tree score admission");
        K::qsa_block_topk(scores.as<float>(),steps.as<int32_t>(),n,max_blocks,cap,shape,ids.as<int32_t>(),stream);
        K::kv_append_q8_steps(nodes.k.as<int8_t>(),nodes.v.as<int8_t>(),nodes.ks.as<uint16_t>(),nodes.vs.as<uint16_t>(),node_table.as<int32_t>(),node_steps.as<int32_t>(),K::kStepCount,kcur.as<float>(),vcur.as<float>(),512,n,shape,stream,nullptr);
        K::Qwen4QsaTreeKv dst{shared.k.as<int8_t>(),shared.v.as<int8_t>(),shared.ks.as<uint16_t>(),shared.vs.as<uint16_t>(),out_tables.as<int32_t>(),pages};
        need(K::qwen4_qsa_tree_kv(view(n),table.as<int32_t>(),nodes.view(node_table.as<int32_t>()),dst,error.as<uint32_t>(),stream),"tree KV admission");
        K::QsaAttnPoolsRows rows;rows.n=n;for(int r=0;r<n;++r)rows.p[r]=shared.view(out_tables.as<int32_t>()+size_t(r)*pages);
        if (batched_attention)
            need(K::qwen4_tree_qsa_attn_batch(q.as<float>(),rows,ids.as<int32_t>(),steps.as<int32_t>(),cap,shape,scratch.as<float>(),attention.as<float>(),n,stream),"batched tree attention admission");
        else K::qsa_decode_attn_batch_rows(q.as<float>(),rows,ids.as<int32_t>(),steps.as<int32_t>(),cap,shape,scratch.as<float>(),attention.as<float>(),n,stream);
    }
    void verify(const Frame& f) {
        ck(cudaStreamSynchronize(stream),"candidate join");const uint32_t zero=0;error.exact(&zero,4,0,"device tree validation");
        for(const auto& item:{std::pair<Buffer*,const std::vector<uint8_t>*>(&shared.k,&original_k),{&shared.v,&original_v},{&shared.ks,&original_ks},{&shared.vs,&original_vs}})
            item.first->exact(item.second->data(),item.second->size(),0,"immutable canonical KV prefix allocation");
        prefix.exact(original_prefix.data(),prefix.bytes,0,"immutable pooled prefix");
        reference.k.put(original_k);reference.v.put(original_v);reference.ks.put(original_ks);reference.vs.put(original_vs);ref_pooled.put(original_prefix);
        const auto tables=out_tables.get();
        for(int row=0;row<f.n;++row) {
            const int* st=f.steps.data()+row*K::kStepCount;const int pos=st[K::kStepPos],depth=pos-f.np;
            ref_tail.put(f.tail);ref_dead.put(f.dead);const int32_t bp=f.np>=4?(f.np/4-1)*4:0;ref_block.put(&bp,4);
            K::QsaIndexerBuffers ib{ref_tail.as<float>(),ref_dead.as<float>(),ref_pooled.as<float>(),ref_block.as<int32_t>()};
            for(int d=0;d<=depth;++d) {
                const int node=f.paths[row*8+d];
                K::native_qsa_indexer_append(raw.as<float>()+node*128,steps.as<int32_t>()+node*K::kStepCount,0,gamma.as<float>(),1e-6f,ib,shape,max_cells,scaling,stream);
                K::kv_append_q8_step(reference.k.as<int8_t>(),reference.v.as<int8_t>(),reference.ks.as<uint16_t>(),reference.vs.as<uint16_t>(),table.as<int32_t>(),steps.as<int32_t>()+node*K::kStepCount,kcur.as<float>()+node*512,vcur.as<float>()+node*512,shape,stream);
            }
            K::qsa_block_scores(ref_pooled.as<float>(),ref_dead.as<float>(),qidx.as<float>()+row*512,steps.as<int32_t>()+row*K::kStepCount,1,max_blocks,shape,ref_scores.as<float>(),stream);
            K::qsa_block_topk(ref_scores.as<float>(),steps.as<int32_t>()+row*K::kStepCount,1,max_blocks,cap,shape,ref_ids.as<int32_t>(),stream);
            K::qsa_decode_attn_batch(q.as<float>()+row*4096,reference.view(table.as<int32_t>()),ref_ids.as<int32_t>(),steps.as<int32_t>()+row*K::kStepCount,cap,shape,ref_scratch.as<float>(),ref_attention.as<float>(),1,stream);
            ck(cudaStreamSynchronize(stream),"linear parent oracle join");
            const auto compare=[&](const Buffer& actual,size_t offset,const Buffer& ref,size_t bytes,const char* what){const auto expected=ref.get(0,bytes);actual.exact(expected.data(),bytes,offset,what);};
            compare(scores,size_t(row)*max_blocks*4,ref_scores,size_t(st[K::kStepNBid]+1)*4,"scores");
            compare(ids,size_t(row)*cap*4,ref_ids,size_t(st[K::kStepWidth])*4,"topk IDs");
            compare(attention,size_t(row)*4096*4,ref_attention,4096*4,"attention");
            compare(out_tail,size_t(row)*3*128*4,ref_tail,3*128*4,"indexer tail");compare(out_dead,0,ref_dead,128*4,"dead key");compare(out_block,row*4,ref_block,4,"block position");
            const int completed=st[K::kStepNBid]-f.np/4;
            if(completed) {const auto expected=ref_pooled.get(size_t(f.np/4)*128*4,size_t(completed)*128*4);out_pooled.exact(expected.data(),expected.size(),size_t(row)*3*128*4,"branch pooled keys");}
            for(int b=0;b<pages;++b) {int p;std::memcpy(&p,tables.data()+(size_t(row)*pages+b)*4,4);const int want=b>=f.np/4&&b<=pos/4?pages+row*3+b-f.np/4:b;need(p==want,"branch page map");}
            for(int cell=f.np;cell<=pos;++cell)for(int h=0;h<2;++h) {
                const int page=pages+row*3+cell/4-f.np/4;const size_t src=(size_t(cell/4)*2*4+h*4+cell%4),dst=(size_t(page)*2*4+h*4+cell%4);
                for(const auto pair:{std::pair<const Buffer*,const Buffer*>(&shared.k,&reference.k),{&shared.v,&reference.v}}) {const auto expected=pair.second->get(src*256,256);pair.first->exact(expected.data(),256,dst*256,"ancestor INT8 codes");}
                for(const auto pair:{std::pair<const Buffer*,const Buffer*>(&shared.ks,&reference.ks),{&shared.vs,&reference.vs}}) {const auto expected=pair.second->get(src*8,8);pair.first->exact(expected.data(),8,dst*8,"ancestor INT8 scales");}
            }
            // Same-address graph publishes only the chosen root-to-node path.
            const int32_t count=depth+1;
            accepted.put(f.paths.data()+row*8,8*4);keep.put(&count,4);
            if(!commit_graphs[f.n]) {
                commit_graphs[f.n]=std::make_unique<Graph>();
                commit_graphs[f.n]->capture(stream,[&] {
                    K::Qwen4QsaTreeKv dst{shared.k.as<int8_t>(),shared.v.as<int8_t>(),shared.ks.as<uint16_t>(),shared.vs.as<uint16_t>(),nullptr,pages};
                    need(K::qwen4_qsa_tree_commit(view(f.n),accepted.as<int32_t>(),keep.as<int32_t>(),nodes.view(node_table.as<int32_t>()),dst,
                        table.as<int32_t>(),error.as<uint32_t>(),stream,active.as<int32_t>()),"tree commit admission");
                });
            }
            // T1 must be an exact no-op even if stale tree-only inputs are invalid.
            const int32_t inactive=0,enabled=1,bad_keep=99;
            const std::array<int32_t,8> poisoned_rows={-1,-1,-1,-1,-1,-1,-1,-1};
            active.put(&inactive,4);keep.put(&bad_keep,4);accepted.put(poisoned_rows.data(),8*4);
            ck(cudaGraphLaunch(commit_graphs[f.n]->exec,stream),"inactive T1 commit replay");
            ck(cudaStreamSynchronize(stream),"inactive T1 commit join");error.exact(&zero,4,0,"inactive commit must ignore poisoned tree inputs");
            const size_t page0=size_t(f.np/4),page_count=size_t(pos/4-f.np/4+1);
            const auto check_restored=[&] {
                for(const auto item:{std::pair<const Buffer*,const std::vector<uint8_t>*>(&shared.k,&original_k),{&shared.v,&original_v}})
                    item.first->exact(item.second->data()+page0*2*4*256,page_count*2*4*256,page0*2*4*256,"inactive canonical codes");
                for(const auto item:{std::pair<const Buffer*,const std::vector<uint8_t>*>(&shared.ks,&original_ks),{&shared.vs,&original_vs}})
                    item.first->exact(item.second->data()+page0*2*4*4*2,page_count*2*4*4*2,page0*2*4*4*2,"inactive canonical scales");
            };
            check_restored();
            active.put(&enabled,4);keep.put(&count,4);accepted.put(f.paths.data()+row*8,8*4);
            ck(cudaGraphLaunch(commit_graphs[f.n]->exec,stream),"tree commit replay");
            ck(cudaStreamSynchronize(stream),"tree commit join");error.exact(&zero,4,0,"tree commit validation");
            for(int cell=f.np;cell<=pos;++cell)for(int h=0;h<2;++h) {
                const size_t at=(size_t(cell/4)*2*4+h*4+cell%4);
                for(const auto pair:{std::pair<const Buffer*,const Buffer*>(&shared.k,&reference.k),{&shared.v,&reference.v}}) {
                    const auto expected=pair.second->get(at*256,256);pair.first->exact(expected.data(),256,at*256,"committed canonical INT8 codes");
                }
                for(const auto pair:{std::pair<const Buffer*,const Buffer*>(&shared.ks,&reference.ks),{&shared.vs,&reference.vs}}) {
                    const auto expected=pair.second->get(at*8,8);pair.first->exact(expected.data(),8,at*8,"committed canonical INT8 scales");
                }
            }
            // Restore only the bounded potentially modified pages.
            for(const auto item:{std::pair<Buffer*,const std::vector<uint8_t>*>(&shared.k,&original_k),{&shared.v,&original_v}})
                ck(cudaMemcpy(item.first->p+page0*2*4*256,item.second->data()+page0*2*4*256,page_count*2*4*256,cudaMemcpyHostToDevice),"restore canonical codes");
            for(const auto item:{std::pair<Buffer*,const std::vector<uint8_t>*>(&shared.ks,&original_ks),{&shared.vs,&original_vs}})
                ck(cudaMemcpy(item.first->p+page0*2*4*4*2,item.second->data()+page0*2*4*4*2,page_count*2*4*4*2,cudaMemcpyHostToDevice),"restore canonical scales");
            active.put(&inactive,4);keep.put(&bad_keep,4);accepted.put(poisoned_rows.data(),8*4);
            ck(cudaGraphLaunch(commit_graphs[f.n]->exec,stream),"reset T1 commit replay");
            ck(cudaStreamSynchronize(stream),"reset T1 commit join");error.exact(&zero,4,0,"reset T1 must ignore stale tree state");
            check_restored();
        }
        for(auto* b:buffers)b->guard();
    }
};
}
int main(int argc,char** argv) try {
    const int device=argc>1?std::stoi(argv[1]):0,max_cells=argc>2?std::stoi(argv[2]):4096;
    const int first=argc>3?std::stoi(argv[3]):1,last=argc>4?std::stoi(argv[4]):8;
    const int batched=argc>5?std::stoi(argv[5]):0,micro=argc>6?std::stoi(argv[6]):0;
    need(argc<=7&&device>=0&&device<4&&max_cells>=2064&&max_cells<=350000&&first>=1&&last>=first&&last<=8&&(batched==0||batched==1)&&(micro==0||micro==1)&&(!micro||batched),
        "usage: probe [DEVICE0..3] [MAX_CELLS2064..350000] [FIRST_WIDTH1..8] [LAST_WIDTH1..8] [BATCHED_ATTN0..1] [MICRO0..1]");
    ck(cudaSetDevice(device),"device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"device properties");need(std::string(prop.gcnArchName).rfind("gfx906",0)==0&&prop.warpSize==64,"requires gfx906 wave64");
    Probe p(max_cells);p.batched_attention=batched;p.micro=micro;size_t cases=0,nodes=0;
    for(int n=first;n<=last;++n)for(int base:{0,1,2,3,2045,2048,max_cells-8}) {
        Frame a(n,base,false,p.shape),b(n,base+8<max_cells?base+1:base-1,true,p.shape);
        p.upload(a);p.run(n,true);p.verify(a);
        Graph graph;graph.capture(p.stream,[&]{p.run(n);});
        for(const Frame* frame:{&a,&b,&a}) {
            p.upload(*frame);ck(cudaMemsetAsync(p.attention.p,0xcd,p.attention.bytes,p.stream),"poison graph output");
            ck(cudaGraphLaunch(graph.exec,p.stream),"replay same tree graph");p.verify(*frame);++cases;nodes+=n;
        }
        std::printf("{\"status\":\"CASE_PASS\",\"n\":%d,\"base\":%d,\"max_cells\":%d,\"checked_bytes\":%zu}\n",n,base,max_cells,checked);std::fflush(stdout);
    }
    std::printf("{\"status\":\"PASS_QSA_TREE_COMPONENT\",\"frames\":%zu,\"nodes\":%zu,\"checked_bytes\":%zu,\"first_width\":%d,\"last_width\":%d,\"max_cells\":%d,\"batched_attention\":%d,\"micro\":%d,\"scope\":\"synthetic canonical linear-parent oracle; unchanged topk and INT8 attention; eager plus same-address A-B-A graph; micro mode poisons future inputs and inspects range writes; no engine/TG claim\"}\n",cases,nodes,checked,first,last,max_cells,batched,micro);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
