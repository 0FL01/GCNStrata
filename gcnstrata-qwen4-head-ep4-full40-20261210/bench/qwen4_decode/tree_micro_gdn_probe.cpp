// Grouped parent-state device oracle. Distinct layer checkpoints are interleaved
// by group, future inputs remain poisoned, and native Q8_1 bytes are compared.
#include "strata/core/qwen4_tree_micro.hpp"
#include "strata/kernels/qwen4_tree_gdn.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace C=strata::core; namespace K=strata::kernels;
namespace {
constexpr int N=8,CH=8192,HK=16,HV=32,V=4096;
constexpr size_t SW=size_t(128)*HV*128,QB=size_t(V/32)*36;
size_t checked=0; int cases=0,groups=0,invalid=0;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
void ck(cudaError_t x,const char* why){if(x!=cudaSuccess)throw std::runtime_error(std::string(why)+": "+cudaGetErrorString(x));}
struct Buffer {
 uint8_t* allocation=nullptr; uint8_t* p=nullptr;size_t bytes;
 explicit Buffer(size_t n):bytes(n){ck(cudaMalloc((void**)&allocation,n+512),"allocate");p=allocation+256;ck(cudaMemset(allocation,0xa7,n+512),"guards");ck(cudaStreamSynchronize(nullptr),"publish guards to nonblocking probe stream");}
 ~Buffer(){if(allocation)cudaFree(allocation);} Buffer(const Buffer&)=delete;
 template<class T>T* as()const{return reinterpret_cast<T*>(p);}
 template<class T>void put(const std::vector<T>& x){need(x.size()*sizeof(T)==bytes,"extent");ck(cudaMemcpy(p,x.data(),bytes,cudaMemcpyHostToDevice),"upload");ck(cudaStreamSynchronize(nullptr),"publish upload to nonblocking probe stream");}
 template<class T>void object(const T& x){need(sizeof(T)==bytes,"object extent");ck(cudaMemcpy(p,&x,bytes,cudaMemcpyHostToDevice),"upload object");ck(cudaStreamSynchronize(nullptr),"publish descriptor to nonblocking probe stream");}
 void poison(cudaStream_t s){ck(cudaMemsetAsync(p,0xcd,bytes,s),"poison");}
 std::vector<uint8_t> get(size_t off=0,size_t n=0)const{if(!n)n=bytes-off;need(off+n<=bytes,"read extent");std::vector<uint8_t>x(n);ck(cudaMemcpy(x.data(),p+off,n,cudaMemcpyDeviceToHost),"readback");return x;}
 void same(size_t off,const Buffer& ref,size_t roff,size_t n,const char* why)const{need(get(off,n)==ref.get(roff,n),why);checked+=n;}
 void exact(const void* ref,size_t n,const char* why)const{auto x=get(0,n);need(!std::memcmp(x.data(),ref,n),why);checked+=n;}
 void poison_check(size_t off,size_t n,const char* why)const{if(!n)return;auto x=get(off,n);for(auto b:x)need(b==0xcd,why);checked+=n;}
 void guard()const{std::array<uint8_t,512>x;ck(cudaMemcpy(x.data(),allocation,256,cudaMemcpyDeviceToHost),"front guard");ck(cudaMemcpy(x.data()+256,p+bytes,256,cudaMemcpyDeviceToHost),"back guard");for(auto b:x)need(b==0xa7,"allocation guard overwritten");checked+=512;}
};
std::vector<float> vals(size_t n,uint32_t seed,float scale,float bias=0){std::vector<float>x(n);for(auto&v:x){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;v=float(int(seed%20001u)-10000)/10000*scale+bias;}return x;}
struct Layer {
 Buffer state{SW*4},history{CH*3*4},weight{CH*4*4},gamma{128*4},qkv{N*CH*4},gate{N*HV*4},beta{N*HV*4},z{N*V*4};
 Buffer h{N*CH*4},y{N*V*4},checkpoint{C::Qwen4TreeMicroPlan::kSlots*SW*4},q81{N*QB};
 Buffer ref_h{N*CH*4},ref_y{N*V*4},ref_checkpoint{N*SW*4},ref_q81{N*QB};
 Buffer full_qkv{N*CH*4},full_gate{N*HV*4},full_beta{N*HV*4},full_z{N*V*4};
 std::vector<float> st,hi,x,g,b,zz;
 void payload(int epoch,int layer){uint32_t s=1009+epoch*271+layer*1307;st=vals(SW,s,0.07f);hi=vals(CH*3,s+1,0.7f);x=vals(N*CH,s+2,0.8f);g=vals(N*HV,s+3,1.3f,-1.6f);b=vals(N*HV,s+4,0.4f,0.5f);zz=vals(N*V,s+5,1.2f);state.put(st);history.put(hi);weight.put(vals(CH*4,s+6,0.3f));gamma.put(vals(128,s+7,0.4f,1));full_qkv.put(x);full_gate.put(g);full_beta.put(b);full_z.put(zz);}
 void reset(cudaStream_t s){for(auto*p:{&qkv,&gate,&beta,&z,&h,&y,&checkpoint,&q81})p->poison(s);}
 void upload_rows(int first,int count,cudaStream_t s){for(auto item:{std::pair<Buffer*,Buffer*>(&qkv,&full_qkv),{&gate,&full_gate},{&beta,&full_beta},{&z,&full_z}}){size_t stride=item.first->bytes/N;ck(cudaMemcpyAsync(item.first->p+first*stride,item.second->p+first*stride,count*stride,cudaMemcpyDeviceToDevice,s),"publish group inputs");}}
 void reference(Buffer& plan,int n,cudaStream_t s){K::qwen4_tree_gdn_conv(history.as<float>(),full_qkv.as<float>(),weight.as<float>(),ref_h.as<float>(),CH,2*HK,1e-6f,plan.as<C::Qwen4TokenTree>(),n,s);K::qwen4_tree_gdn_step(state.as<float>(),ref_h.as<float>(),CH,full_gate.as<float>(),full_beta.as<float>(),full_z.as<float>(),gamma.as<float>(),1e-6f,ref_y.as<float>(),HK,HV,plan.as<C::Qwen4TokenTree>(),n,ref_checkpoint.as<float>(),s,false);K::native_quantize_q8_1(ref_y.as<float>(),ref_q81.p,V,n,s);}
 void rows(Buffer& plan,Buffer& schedule,Buffer& error,int n,int first,int count,bool fused,cudaStream_t s){K::qwen4_tree_gdn_conv_rows(history.as<float>(),qkv.as<float>(),weight.as<float>(),h.as<float>(),CH,2*HK,1e-6f,plan.as<C::Qwen4TokenTree>(),n,first,count,s);K::qwen4_tree_gdn_step_rows(state.as<float>(),h.as<float>(),CH,gate.as<float>(),beta.as<float>(),z.as<float>(),gamma.as<float>(),1e-6f,y.as<float>(),HK,HV,plan.as<C::Qwen4TokenTree>(),schedule.as<C::Qwen4TreeMicroPlan>(),n,first,count,checkpoint.as<float>(),error.as<uint32_t>(),s,fused?q81.p:nullptr);}
 void verify(const C::Qwen4TreeMicroPlan& schedule,int first,int count,bool fused){int end=first+count;h.same(0,ref_h,0,size_t(end)*CH*4,"group convolution mismatch");y.same(0,ref_y,0,size_t(end)*V*4,"group output mismatch");h.poison_check(size_t(end)*CH*4,size_t(N-end)*CH*4,"future convolution written");y.poison_check(size_t(end)*V*4,size_t(N-end)*V*4,"future output written");if(fused){q81.same(0,ref_q81,size_t(first)*QB,size_t(count)*QB,"complete fused Q8_1 image mismatch");q81.poison_check(size_t(count)*QB,size_t(N-count)*QB,"local Q8_1 overflow");}else q81.poison_check(0,q81.bytes,"nonfused Q8_1 modified");for(int slot=0;slot<C::Qwen4TreeMicroPlan::kSlots;++slot){int row=-1;for(int t=0;t<end;++t)if((schedule.save_mask&(1u<<t))&&schedule.slot[t]==slot)row=t;if(row>=0)checkpoint.same(size_t(slot)*SW*4,ref_checkpoint,size_t(row)*SW*4,SW*4,"layer parent checkpoint mismatch");else checkpoint.poison_check(size_t(slot)*SW*4,SW*4,"unowned checkpoint slot modified");}state.exact(st.data(),state.bytes,"canonical state modified");history.exact(hi.data(),history.bytes,"canonical convolution history modified");for(auto*p:{&state,&history,&qkv,&gate,&beta,&z,&h,&y,&checkpoint,&q81})p->guard();}
};
}
int main(int argc,char**argv)try{
 int device=argc>1?std::stoi(argv[1]):0;need(argc<=2&&device>=0&&device<4,"usage: probe [logical_device]");ck(cudaSetDevice(device),"device");cudaDeviceProp props{};ck(cudaGetDeviceProperties(&props,device),"properties");need(std::string(props.gcnArchName).rfind("gfx906",0)==0&&props.warpSize==64,"requires gfx906 wave64");cudaStream_t s;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");
 Buffer plan(sizeof(C::Qwen4TokenTree)),schedule(sizeof(C::Qwen4TreeMicroPlan)),error(4);
 std::array<std::unique_ptr<Layer>,3> layers;for(auto&x:layers)x=std::make_unique<Layer>();
 std::vector<std::vector<int32_t>> shapes;for(int n=2;n<=8;++n){std::vector<int32_t>chain(n),star(n,0),zig(n);star[0]=-1;for(int t=0;t<n;++t){chain[t]=t-1;zig[t]=t?((t*3+1)/2)%t:-1;}shapes.push_back(chain);shapes.push_back(star);shapes.push_back(zig);}shapes.push_back({-1,0,0,1,2,1,4,3});shapes.push_back({-1,0,1,0,3,1,4,5});
 for(int epoch:{0,1,0}){for(int l=0;l<3;++l)layers[l]->payload(epoch,l);for(const auto&parents:shapes){int32_t tokens[8];for(int t=0;t<8;++t)tokens[t]=100+t;auto tree=C::qwen4_token_tree(parents.data(),tokens,parents.size());plan.object(tree);for(auto&l:layers)l->reference(plan,tree.n,s);ck(cudaStreamSynchronize(s),"reference join");for(int cap:{2,4})for(bool fused:{false,true}){auto sch=C::qwen4_tree_micro_plan(tree,cap);schedule.object(sch);uint32_t zero=0;error.object(zero);for(auto&l:layers)l->reset(s);for(int g=0;g<sch.groups;++g){int first=sch.begin[g],count=sch.begin[g+1]-first;for(auto&l:layers){l->q81.poison(s);l->upload_rows(first,count,s);l->rows(plan,schedule,error,tree.n,first,count,fused,s);ck(cudaStreamSynchronize(s),"group join");error.exact(&zero,4,"device schedule validation");l->verify(sch,first,count,fused);}++groups;}++cases;}}}
 // Malformed device schedules fail without writes, with stream-ordered status.
 int32_t parents[8]={-1,0,1,2,3,4,5,6},tokens[8]={};auto tree=C::qwen4_token_tree(parents,tokens,8);plan.object(tree);
 for(int mode=0;mode<4;++mode){auto sch=C::qwen4_tree_micro_plan(tree,4);if(mode==0)sch.n=7;if(mode==1)sch.groups=5;if(mode==2)sch.begin[1]=3;if(mode==3)sch.slot[1]=4;schedule.object(sch);auto&l=*layers[0];l.reset(s);l.upload_rows(0,8,s);uint32_t zero=0;error.object(zero);l.rows(plan,schedule,error,8,2,2,true,s);uint32_t status=0;ck(cudaMemcpyAsync(&status,error.p,4,cudaMemcpyDeviceToHost,s),"ordered status readback");ck(cudaStreamSynchronize(s),"ordered status join");need(status==16,"invalid schedule did not set status");l.y.poison_check(0,l.y.bytes,"invalid schedule wrote output");l.checkpoint.poison_check(0,l.checkpoint.bytes,"invalid schedule wrote checkpoint");l.q81.poison_check(0,l.q81.bytes,"invalid schedule wrote quantized output");++invalid;}
 ck(cudaStreamDestroy(s),"stream destroy");std::printf("{\"status\":\"PASS_TREE_MICRO_GDN_COMPONENT\",\"cases\":%d,\"groups\":%d,\"layers\":3,\"invalid_schedules\":%d,\"checked_bytes\":%zu,\"payload_sequence\":\"A-B-A\",\"scope\":\"grouped native parent-state oracle, complete fused Q8_1 image, future-row poison, per-layer checkpoints and canaries; no model speed claim\"}\n",cases,groups,invalid,checked);return 0;
}catch(const std::exception&e){std::fprintf(stderr,"FAIL_TREE_MICRO_GDN: %s\n",e.what());return 1;}
