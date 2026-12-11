// Runs the actual Qwen4DensePeers implementation and actual loaders. Every
// captured phase is checked against the original complete Q8 row projection.
// Input is derived from actual MoE X; this isolates transport/graph lifetime,
// not attention numerics or end-to-end model quality.
#include "strata/core/geometry.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/qwen4_dense_peers.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace C = strata::core;
namespace K = strata::kernels;
namespace {
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
void ck(cudaError_t e,const char* op) { if(e!=cudaSuccess)fail(std::string(op)+": "+cudaGetErrorString(e)); }
void yes(bool b,const std::string& e) { if(!b)fail(e); }
struct Frame {
    std::array<int64_t,17> h{}; std::vector<float> x;
    explicit Frame(const char* path) {
        std::ifstream f(path,std::ios::binary);char magic[8]{};
        if(!f.read(magic,8)||std::memcmp(magic,"Q4MOCAP1",8)||!f.read(reinterpret_cast<char*>(h.data()),sizeof(h)))fail("capture header");
        if(h[0]!=1||h[5]<1||h[5]>8||h[6]!=2048||h[7]!=8||h[16]<1)fail("capture shape");
        x.resize(size_t(h[5])*2048);if(!f.read(reinterpret_cast<char*>(x.data()),x.size()*4))fail("capture X extent");
        for(float v:x)if(!std::isfinite(v))fail("capture X nonfinite");
    }
};
struct Buffer {
    uint8_t* base=nullptr;uint8_t* data=nullptr;size_t bytes=0;
    explicit Buffer(size_t n):bytes(n) { ck(cudaMalloc((void**)&base,n+512),"allocate");data=base+256;clear(); }
    ~Buffer(){if(base)(void)cudaFree(base);}
    void clear(){ck(cudaMemset(base,0xa7,bytes+512),"canaries");}
    template<class T> T* as()const{return reinterpret_cast<T*>(data);}
    void guards()const{
        std::array<uint8_t,512> b{};ck(cudaMemcpy(b.data(),base,256,cudaMemcpyDeviceToHost),"front guard");
        ck(cudaMemcpy(b.data()+256,data+bytes,256,cudaMemcpyDeviceToHost),"back guard");
        for(auto x:b)if(x!=0xa7)fail("buffer canary changed");
    }
};
struct Matrix {std::string name;const void* w=nullptr;int rows=0;size_t offset=0;};
struct Phase {int layer=0,kind=0,input=0;size_t input_offset=0;std::vector<Matrix> matrices;};
struct Stage {
    int owner; C::WeightTable wt;std::unique_ptr<C::NativeDense> dense;std::unique_ptr<C::NativeHead> head;
    std::unique_ptr<C::Qwen4DensePeers> peers;std::unique_ptr<Buffer> metadata,input,q8,actual,reference;
    cudaStream_t stream=nullptr;cudaGraphExec_t graphs[9]{};
    std::vector<Phase> phases;size_t input_words=0,output_words=0;
    Stage(int d,const std::string& pack,const std::vector<std::string>& shards):owner(d){
        C::OnDevice on(owner);std::string err;std::set<std::string> skip;
        std::ifstream index(pack+"/index.txt");std::string line,name;
        if(!index)fail("pack index open");
        while(std::getline(index,line)){std::istringstream in(line);if(in>>name && name[0]!='#')skip.insert(name);}
        metadata=std::make_unique<Buffer>(256);yes(wt.load(pack,metadata->data,256,err,&skip),err);
        dense=std::make_unique<C::NativeDense>();yes(dense->load(shards,wt,err,false,owner*10,owner*10+10),err);
        if(owner==3){head=std::make_unique<C::NativeHead>();yes(head->load(shards,2048,248320,err),err);}
        for(int l=owner*10;l<owner*10+10;++l){
            const bool qsa=l%4==3;
            for(int kind=0;kind<2;++kind){
                Phase ph;ph.layer=l;ph.kind=kind;ph.input=kind?4096:2048;ph.input_offset=input_words;input_words+=size_t(8)*ph.input;
                const char* names[3]={kind?(qsa?"attn_output.weight":"ssm_out.weight"):(qsa?"attn_q.weight":"attn_qkv.weight"),qsa?"attn_k.weight":"attn_gate.weight","attn_v.weight"};
                for(int m=0;m<(kind?1:(qsa?3:2));++m){
                    Matrix mat;mat.name="blk."+std::to_string(l)+"."+names[m];const auto* w=wt.find(mat.name);
                    if(!w||w->native_type!=8||!w->native_data||w->ne0!=ph.input)fail("native matrix: "+mat.name);
                    mat.w=w->native_data;mat.rows=int(w->ne1);mat.offset=output_words;output_words+=size_t(8)*mat.rows;ph.matrices.push_back(mat);
                }
                phases.push_back(ph);
            }
        }
        if(head){Phase ph;ph.layer=40;ph.kind=2;ph.input=2048;ph.input_offset=input_words;input_words+=size_t(8)*2048;
            ph.matrices.push_back({"output.weight",head->weights(),248320,output_words});output_words+=size_t(8)*248320;phases.push_back(ph);}
        input=std::make_unique<Buffer>(input_words*4);q8=std::make_unique<Buffer>(K::native_q8_1_bytes(4096,8));
        actual=std::make_unique<Buffer>(output_words*4);reference=std::make_unique<Buffer>(output_words*4);
        ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"owner stream");
        peers=std::make_unique<C::Qwen4DensePeers>();
        yes(peers->setup(owner,owner*10,owner*10+10,8,wt,C::kCompiledGeometry,head.get(),true,err),err);
        if(!peers->enabled())fail("dense helper did not activate");
    }
    ~Stage(){
        C::OnDevice on(owner);
        if(peers)peers->signal();if(stream)(void)cudaStreamSynchronize(stream);if(peers)(void)peers->drain(5000);
        for(auto g:graphs)if(g)(void)cudaGraphExecDestroy(g);
        peers.reset();if(stream)(void)cudaStreamDestroy(stream);
        reference.reset();actual.reset();q8.reset();input.reset();head.reset();dense.reset();metadata.reset();
    }
    void capture(int T){
        C::OnDevice on(owner);if(graphs[T])return;std::string err;yes(peers->capture(T,err),err);
        ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"owner capture begin");
        for(const auto& ph:phases){
            K::native_quantize_q8_1(input->as<float>()+ph.input_offset,q8->data,ph.input,T,stream);
            float* out[3]{};
            for(size_t m=0;m<ph.matrices.size();++m){const auto& mat=ph.matrices[m];out[m]=actual->as<float>()+mat.offset;
                K::native_mmvq(8,mat.w,q8->data,reference->as<float>()+mat.offset,ph.input,mat.rows,T,stream);}
            if(ph.kind==0)yes(peers->front(ph.layer,T,q8->data,out[0],out[1],out[2],stream,err),err);
            else if(ph.kind==1)yes(peers->out(ph.layer,T,q8->data,out[0],stream,err),err);
            else yes(peers->head(T,q8->data,out[0],stream,err),err);
        }
        cudaGraph_t graph=nullptr;ck(cudaStreamEndCapture(stream,&graph),"owner capture end");
        ck(cudaGraphInstantiate(&graphs[T],graph,nullptr,nullptr,0),"owner instantiate");(void)cudaGraphDestroy(graph);
        ck(cudaGraphUpload(graphs[T],stream),"owner upload");ck(cudaStreamSynchronize(stream),"owner uploaded");
    }
    uint64_t run(int T,int epoch,const Frame& frame){
        C::OnDevice on(owner);capture(T);std::string err;std::vector<float> x(input_words);
        for(size_t p=0;p<phases.size();++p){const auto& ph=phases[p];
            for(int t=0;t<8;++t)for(int c=0;c<ph.input;++c)
                x[ph.input_offset+size_t(t)*ph.input+c]=frame.x[size_t(t%frame.h[5])*2048+c%2048]*0.5f+float((int(p)*17+epoch*31+c%97)%127-64)/64.0f;}
        ck(cudaMemcpy(input->data,x.data(),x.size()*4,cudaMemcpyHostToDevice),"input epoch upload");actual->clear();reference->clear();
        yes(peers->launch(T,true,err),err);ck(cudaGraphLaunch(graphs[T],stream),"owner graph launch");
        ck(cudaStreamSynchronize(stream),"owner completion");yes(peers->finish(err),err);
        std::vector<uint32_t> a(output_words),b(output_words);
        ck(cudaMemcpy(a.data(),actual->data,a.size()*4,cudaMemcpyDeviceToHost),"actual readback");
        ck(cudaMemcpy(b.data(),reference->data,b.size()*4,cudaMemcpyDeviceToHost),"reference readback");
        uint64_t words=0,total_bad=0;int bad_matrices=0;
        for(size_t p=0;p<phases.size();++p)for(const auto& m:phases[p].matrices){
            uint64_t bad[4]{},zeros[4]{};size_t first=0;bool found=false;
            for(int t=0;t<T;++t)for(int r=0;r<m.rows;++r){const size_t i=m.offset+size_t(t)*m.rows+r;const int quarter=r/(m.rows/4);
                if(a[i]!=b[i]){++bad[quarter];if(!found){first=i;found=true;}}if((a[i]&0x7fffffffu)==0)++zeros[quarter];++words;}
            for(size_t i=m.offset+size_t(T)*m.rows;i<m.offset+size_t(8)*m.rows;++i)if(a[i]!=0xa7a7a7a7u||b[i]!=0xa7a7a7a7u)fail("inactive output tail modified");
            if(found){++bad_matrices;const uint64_t n=bad[0]+bad[1]+bad[2]+bad[3];total_bad+=n;
                if(bad_matrices<=12)std::printf("{\"kind\":\"mismatch\",\"owner\":%d,\"epoch\":%d,\"T\":%d,\"phase\":%zu,\"matrix\":\"%s\",\"bad_quarters\":[%llu,%llu,%llu,%llu],\"zero_quarters\":[%llu,%llu,%llu,%llu],\"first_word\":%zu,\"actual_bits\":%u,\"expected_bits\":%u}\n",owner,epoch,T,p,m.name.c_str(),(unsigned long long)bad[0],(unsigned long long)bad[1],(unsigned long long)bad[2],(unsigned long long)bad[3],(unsigned long long)zeros[0],(unsigned long long)zeros[1],(unsigned long long)zeros[2],(unsigned long long)zeros[3],first-m.offset,a[first],b[first]);}
        }
        for(const auto* v:{input.get(),q8.get(),actual.get(),reference.get()})v->guards();
        std::printf("{\"kind\":\"graph_chain\",\"owner\":%d,\"T\":%d,\"epoch\":%d,\"phases\":%zu,\"compared_words\":%llu,\"mismatched_words\":%llu,\"mismatched_matrices\":%d,\"status\":\"%s\"}\n",owner,T,epoch,phases.size(),(unsigned long long)words,(unsigned long long)total_bad,bad_matrices,total_bad?"FAIL":"PASS");
        if(total_bad)fail("captured dense chain differs from native complete rows");return words;
    }
};
}
int main(int argc,char** argv){
    std::setvbuf(stdout,nullptr,_IONBF,0);
    try{
        if(argc!=5){std::fprintf(stderr,"usage: dense_chain_probe pack_dir trunk.gguf capture.bin owner[0..3|all]\n");return 2;}
        if(!C::kQ4Lite)fail("q4_lite build required");
        if(setenv("STRATA_Q4_DENSE_PEERS","1",1))fail("enable dense peers");
        const Frame frame(argv[3]);std::vector<int> owners;
        if(std::string(argv[4])=="all")owners={0,1,2,3};
        else if(std::strlen(argv[4])==1&&argv[4][0]>='0'&&argv[4][0]<='3')owners={argv[4][0]-'0'};
        else fail("owner must be 0..3 or all");
        std::vector<std::unique_ptr<Stage>> stages;
        for(int d:owners)stages.push_back(std::make_unique<Stage>(d,argv[1],std::vector<std::string>{argv[2]}));
        uint64_t words=0;int epoch=0;
        for(int T:{1,2,4,8,1,8,4,2}){++epoch;for(auto& s:stages)words+=s->run(T,epoch,frame);}
        std::printf("{\"kind\":\"closure\",\"status\":\"PASS\",\"owners\":%zu,\"epochs\":%d,\"compared_words\":%llu,\"scope\":\"actual loaders and dense helper graph; derived actual-MoE input, no model state\"}\n",stages.size(),epoch,(unsigned long long)words);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"qwen4_dense_chain_probe: %s\n",e.what());return 1;}
}
