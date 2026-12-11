// Actual Qwen4 indexer geometry; deterministic SYNTHETIC keys/queries.
// This isolates captured launch scheduling, not model quality or throughput.
#include "strata/kernels/qsa_select.hpp"
#include <cuda_runtime.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
namespace K=strata::kernels;
constexpr int Capacity=350000,Blocks=Capacity/4+2,Guard=64;
void need(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
void ck(cudaError_t e,const char* s){if(e!=cudaSuccess)throw std::runtime_error(std::string(s)+": "+cudaGetErrorString(e));}
template<class T>struct Buf {
 T* p=nullptr;size_t n;
 explicit Buf(size_t count):n(count){ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)),"allocate");}
 ~Buf(){if(p)(void)cudaFree(p);}
 void put(const std::vector<T>& x){need(x.size()==n,"upload size");ck(cudaMemcpy(p,x.data(),n*sizeof(T),cudaMemcpyHostToDevice),"upload");}
};
__global__ void compare_words(const float* a,const float* b,size_t n,unsigned* first) {
 for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)
  if(__float_as_uint(a[i])!=__float_as_uint(b[i]))atomicMin(first,unsigned(i));
}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
struct Input {
 int nq;Buf<float> pooled{size_t(Blocks)*128},dead{128},query;
 Buf<int32_t> steps;std::vector<int32_t> hsteps;
 explicit Input(int n):nq(n),query(size_t(n)*512),steps(size_t(n)*K::kStepCount),hsteps(steps.n){}
 void bind(int context,int seed) {
  need(context>=nq&&context<=Capacity,"live context");
  std::vector<float> p(pooled.n),d(dead.n),q(query.n);
  // Exactly representable finite values, nonconstant signs and nonuniform heads.
  for(size_t i=0;i<p.size();++i)p[i]=float(int((i*17+i/128*23+size_t(seed)*31)%1024)-512)/512.f;
  for(size_t i=0;i<d.size();++i)d[i]=float(int((i*29+size_t(seed)*19)%512)-256)/512.f;
  for(size_t i=0;i<q.size();++i)q[i]=float(int((i*13+i/512*7+size_t(seed)*41)%2048)-1024)/1024.f;
  const auto s=K::qsa_real_shapes();
  for(int i=0;i<nq;++i) {
   auto* st=hsteps.data()+size_t(i)*K::kStepCount;const int pos=context-nq+i;
   st[K::kStepPos]=pos;st[K::kStepNKv]=pos+1;st[K::kStepNBid]=(pos+1)/4;
   st[K::kStepWidth]=int(K::qsa_selection_width(pos+1,s));
  }
  pooled.put(p);dead.put(d);query.put(q);steps.put(hsteps);
 }
};
struct Arm {
 Input& in;int grid;Buf<float> out;Buf<unsigned> first{1};
 cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
 cudaEvent_t begin=nullptr,end=nullptr;
 Arm(Input& x,int g):in(x),grid(g),out(size_t(x.nq)*Blocks+2*Guard) {
  ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
  ck(cudaEventCreate(&begin),"event");ck(cudaEventCreate(&end),"event");
  poison();launch();ck(cudaStreamSynchronize(stream),"eager warm");
  ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"capture");
  launch();ck(cudaStreamEndCapture(stream,&graph),"capture end");
  ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate");
 }
 ~Arm(){if(stream)(void)cudaStreamSynchronize(stream);if(exec)(void)cudaGraphExecDestroy(exec);
  if(graph)(void)cudaGraphDestroy(graph);if(begin)(void)cudaEventDestroy(begin);if(end)(void)cudaEventDestroy(end);
  if(stream)(void)cudaStreamDestroy(stream);}
 void launch() {
  auto s=K::qsa_real_shapes();
  if(grid<0)need(K::qsa_block_scores_tile64(in.pooled.p,in.dead.p,in.query.p,in.steps.p,in.nq,Blocks,s,out.p+Guard,stream,-grid),"tile64 admission");
  else if(grid)need(K::qsa_block_scores_batch8(in.pooled.p,in.dead.p,in.query.p,in.steps.p,in.nq,Blocks,s,out.p+Guard,stream,grid),"batch8 admission");
  else K::qsa_block_scores(in.pooled.p,in.dead.p,in.query.p,in.steps.p,in.nq,Blocks,s,out.p+Guard,stream);
 }
 void poison(){ck(cudaMemsetAsync(out.p,0xcd,out.n*sizeof(float),stream),"poison all output/guards");}
 double run() {
  ck(cudaEventRecord(begin,stream),"begin");ck(cudaGraphLaunch(exec,stream),"launch");
  ck(cudaEventRecord(end,stream),"end");ck(cudaStreamSynchronize(stream),"drain");
  float ms=0;ck(cudaEventElapsedTime(&ms,begin,end),"elapsed");return double(ms)*1000.;
 }
 void equal(const Arm& ref) {
  ck(cudaMemsetAsync(first.p,0xff,4,stream),"compare sentinel");
  compare_words<<<256,256,0,stream>>>(ref.out.p,out.p,out.n,first.p);ck(cudaGetLastError(),"compare launch");
  unsigned at=0;ck(cudaMemcpyAsync(&at,first.p,4,cudaMemcpyDeviceToHost,stream),"compare result");
  ck(cudaStreamSynchronize(stream),"compare drain");if(at!=0xffffffffu)throw std::runtime_error("score/guard mismatch word="+std::to_string(at)+" grid="+std::to_string(grid)+" nq="+std::to_string(in.nq));
  std::array<uint32_t,Guard> a{},b{};ck(cudaMemcpy(a.data(),out.p,sizeof(a),cudaMemcpyDeviceToHost),"left guard");
  ck(cudaMemcpy(b.data(),out.p+out.n-Guard,sizeof(b),cudaMemcpyDeviceToHost),"right guard");
  for(int i=0;i<Guard;++i)need(a[i]==0xcdcdcdcdu&&b[i]==0xcdcdcdcdu,"canary changed");
 }
 const char* name()const{return grid==0?"capacity-grid":grid==64?"batch8-grid64":grid==-32?"tile64-k32":"tile64-k512";}
};
void exercise(int nq,int cycles,bool timing) {
 Input in(nq);in.bind(std::max(512,nq),17);
 std::array<std::unique_ptr<Arm>,4> a={std::make_unique<Arm>(in,0),std::make_unique<Arm>(in,-512),std::make_unique<Arm>(in,-32),std::make_unique<Arm>(in,64)};
 // Same graphs survive growth and restoration; each bind also changes query/dead/key values.
 for(auto c:std::array<std::array<int,2>,3>{{{std::max(512,nq),17},{2048,71},{std::max(512,nq),17}}}) {
  in.bind(c[0],c[1]);for(auto& op:a){op->poison();op->run();}for(int k=1;k<4;++k)a[k]->equal(*a[0]);
 }
 // A last partial query group, causal tail, and full350K score extent are separate gates.
 in.bind(Capacity,31);for(auto& op:a){op->poison();op->run();}for(int k=1;k<4;++k)a[k]->equal(*a[0]);
 std::printf("{\"kind\":\"score_gate\",\"nq\":%d,\"same_graph_ABA\":true,\"full_capacity_live_extent\":true,\"all_output_and_guard_bytes_exact\":true,\"synthetic_keys\":true}\n",nq);
 if(!timing)return;
 for(int context:{512,2048,16384,131072,350000}) {
  in.bind(context,17);for(auto& op:a){op->poison();op->run();}
  for(int k=1;k<4;++k)a[k]->equal(*a[0]);std::array<std::vector<double>,4> samples;
  for(int c=0;c<cycles;++c)for(int m:{0,1,2,3,3,2,1,0}) {
   double us=a[m]->run();samples[m].push_back(us);
   std::printf("{\"kind\":\"sample\",\"nq\":%d,\"context\":%d,\"cycle\":%d,\"arm\":\"%s\",\"gpu_us\":%.6f}\n",nq,context,c,a[m]->name(),us);
  }
  for(int k=1;k<4;++k)a[k]->equal(*a[0]);
  for(int m=0;m<4;++m)std::printf("{\"kind\":\"cost\",\"nq\":%d,\"context\":%d,\"arm\":\"%s\",\"samples\":%zu,\"gpu_p50_us\":%.6f,\"median\":\"upper_middle\"}\n",
   nq,context,a[m]->name(),samples[m].size(),median(samples[m]));
 }
}
}
int main(int argc,char** argv) {
 setvbuf(stdout,nullptr,_IONBF,0);
 try {
  int cycles=argc>1?std::stoi(argv[1]):5;need(cycles>=3&&cycles<=16,"cycles3..16");
  ck(cudaSetDevice(0),"GPU0");hipDeviceProp_t p{};need(hipGetDeviceProperties(&p,0)==hipSuccess,"device");
  need(std::string(p.gcnArchName).find("gfx906")==0,"gfx906");
  auto s=K::qsa_real_shapes();need(s.idx_dim==128&&s.idx_n_head==4&&s.idx_block==4,"actual Qwen4 indexer geometry");
  std::printf("{\"kind\":\"identity\",\"GPU\":\"%s\",\"CU\":%d,\"capacity\":350000,\"bulk_rows\":512,\"capacity_grid_CTAs\":%u,\"batch8_grid256_CTAs\":16384,\"batch8_grid64_CTAs\":4096,\"synthetic_keys\":true,\"weights_or_AgentOps_claim\":false}\n",
   p.gcnArchName,p.multiProcessorCount,unsigned((Blocks+7)/8)*512);
  exercise(9,cycles,false);exercise(17,cycles,false);exercise(65,cycles,false);exercise(512,cycles,true);
  std::puts("{\"kind\":\"closure\",\"status\":\"PASS_QSA_TILE64_SCHEDULING_PROBE\",\"actual_model_state_qualified\":false}");
  return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"qsa_batch_score_probe: %s\n",e.what());return 1;}
}
