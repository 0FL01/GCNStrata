// Actual production-component oracle: captured BF16 X and exact runtime HC W.
// This links the same hc_qwen4 object as strata, not the research kernel header.
// Run under an owned lease. No arguments skips before any GPU/runtime operation.
#include "hc_qwen4.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace hc = strata::prefill::qwen4_hc;
void ck(cudaError_t e) {if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void bc(cublasStatus_t s) {if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("hipBLAS status "+std::to_string(int(s)));}
uint64_t hash(const void* ptr,size_t n) {
 const auto* p=static_cast<const unsigned char*>(ptr);uint64_t h=1469598103934665603ull;
 for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;
}
template<class U> std::vector<U> load(const std::string& path,size_t n) {
 std::ifstream f(path,std::ios::binary|std::ios::ate);
 if(!f||f.tellg()!=std::streampos(n*sizeof(U)))throw std::runtime_error("fixture length: "+path);
 std::vector<U> v(n);f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n*sizeof(U));
 if(!f)throw std::runtime_error("fixture read: "+path);return v;
}
template<class U> struct Buffer {
 static constexpr size_t pad=128;U* base=nullptr;size_t n;std::vector<U> source;
 explicit Buffer(size_t size):n(size),source(size+2*pad) {
  std::memset(source.data(),0xa5,source.size()*sizeof(U));ck(cudaMalloc(reinterpret_cast<void**>(&base),source.size()*sizeof(U)));upload();
 }
 U* dev(){return base+pad;}
 U* host(){return source.data()+pad;}
 void upload(){ck(cudaMemcpy(base,source.data(),source.size()*sizeof(U),cudaMemcpyHostToDevice));}
 std::vector<U> read(bool immutable=false) {
  std::vector<U> v(source.size());ck(cudaMemcpy(v.data(),base,v.size()*sizeof(U),cudaMemcpyDeviceToHost));
  if(std::memcmp(v.data(),source.data(),pad*sizeof(U))||std::memcmp(v.data()+pad+n,source.data()+pad+n,pad*sizeof(U)))
   throw std::runtime_error("buffer boundary canary changed");
  if(immutable&&v!=source)throw std::runtime_error("immutable input changed");
  return {v.begin()+pad,v.begin()+pad+n};
 }
 ~Buffer(){if(base)cudaFree(base);}
};
void equal(const std::vector<uint32_t>& ref,const std::vector<uint32_t>& got,const char* role) {
 if(ref.size()!=got.size())throw std::runtime_error("comparator length");
 size_t bad=0,nonfinite=0;for(size_t i=0;i<ref.size();++i){bad+=ref[i]!=got[i];nonfinite+=(got[i]&0x7f800000u)==0x7f800000u;}
 if(bad||nonfinite)throw std::runtime_error(std::string(role)+" differ="+std::to_string(bad)+" nonfinite="+std::to_string(nonfinite));
}
int main(int argc,char** argv) {
 setvbuf(stdout,nullptr,_IONBF,0);
 if(argc==1){std::puts("qwen4_hc_parity requires actual --down/--inject/--x fixtures and --t/--mode under an owned lease");return 77;}
 try {
  int t=0,device=0,mode=0;std::string down,inject,xpath;
  for(int i=1;i<argc;++i){std::string k=argv[i];if(++i==argc)throw std::runtime_error("missing option");std::string v=argv[i];
   if(k=="--t")t=std::stoi(v);else if(k=="--device")device=std::stoi(v);else if(k=="--mode")mode=std::stoi(v);
   else if(k=="--down")down=v;else if(k=="--inject")inject=v;else if(k=="--x")xpath=v;else throw std::runtime_error("unknown option: "+k);
  }
  if((t!=2560&&t!=4096)||(mode!=1&&mode!=2)||device<0||down.empty()||inject.empty()||xpath.empty())throw std::runtime_error("invalid admitted fixture arguments");
  if(setenv("STRATA_Q4_HC",mode==1?"1":"2",1)!=0)throw std::runtime_error("set mode");
  auto w=load<uint16_t>(down,256*8192),wi=load<uint16_t>(inject,4*8192),x=load<uint16_t>(xpath,size_t(t)*8192);
  ck(cudaSetDevice(device));cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,device));
  if(std::strncmp(p.gcnArchName,"gfx906",6)||p.warpSize!=64)throw std::runtime_error("gfx906 wave64 required");
  std::printf("{\"kind\":\"identity\",\"mode\":%d,\"device\":%d,\"arch\":\"%s\",\"T\":%d,\"actual_weight\":true,\"actual_activation\":true,\"down_weight_fnv64\":\"%016llx\",\"inject_weight_fnv64\":\"%016llx\",\"activation_fnv64\":\"%016llx\"}\n",
      mode,device,p.gcnArchName,t,(unsigned long long)hash(w.data(),w.size()*2),
      (unsigned long long)hash(wi.data(),wi.size()*2),(unsigned long long)hash(x.data(),x.size()*2));
  Buffer<uint16_t> dw(w.size()),dwi(wi.size()),dx(x.size());
  std::copy(w.begin(),w.end(),dw.host());std::copy(wi.begin(),wi.end(),dwi.host());std::copy(x.begin(),x.end(),dx.host());dw.upload();dwi.upload();dx.upload();
  Buffer<uint32_t> lo(size_t(t)*256),observed(size_t(t)*256),di(size_t(t)*4),refd(size_t(t)*256),refi(size_t(t)*4);
  cudaStream_t s;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));cublasHandle_t h;bc(cublasCreate(&h));bc(cublasSetStream(h,s));
  auto reference=[&]{const float one=1,zero=0;
   bc(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,256,t,8192,&one,dw.dev(),CUDA_R_16BF,8192,dx.dev(),CUDA_R_16BF,8192,&zero,refd.dev(),CUDA_R_32F,256,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
   bc(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,4,t,8192,&one,dwi.dev(),CUDA_R_16BF,8192,dx.dev(),CUDA_R_16BF,8192,&zero,refi.dev(),CUDA_R_32F,4,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
  };
  auto candidate=[&]{
   const int route=hc::down(dx.dev(),dw.dev(),dwi.dev(),reinterpret_cast<float*>(lo.dev()),reinterpret_cast<float*>(di.dev()),t,device,s);
   if(route!=mode)throw std::runtime_error("admitted production dispatch declined");
   // Model the completed consumer of lo on the same stream before its scratch
   // lifetime begins. Production gr_silu produces separate lo16 in this position.
   ck(cudaMemcpyAsync(observed.dev(),lo.dev(),lo.n*4,cudaMemcpyDeviceToDevice,s));
   if(mode==1&&!hc::inject(dx.dev(),dwi.dev(),reinterpret_cast<float*>(di.dev()),reinterpret_cast<float*>(lo.dev()),lo.n*4,t,device,s))
    throw std::runtime_error("admitted injection dispatch declined");
  };
  auto verify=[&](const char* phase){
   ck(cudaStreamSynchronize(s));auto rd=refd.read(),ri=refi.read(),got=observed.read(),gi=di.read(),scratch=lo.read();
   equal(rd,got,"down");equal(ri,gi,"inject");
   const size_t scratch_words=mode==1?size_t(t)*3*4:0;
   for(size_t i=scratch_words;i<scratch.size();++i)if(scratch[i]!=got[i])throw std::runtime_error("dead-lo scratch exceeded its bounded prefix");
   dw.read(true);dwi.read(true);dx.read(true);
   std::printf("{\"kind\":\"production_hc_parity\",\"phase\":\"%s\",\"mode\":%d,\"device\":%d,\"T\":%d,\"down_words\":%zu,\"inject_words\":%zu,\"differ\":0,\"scratch_words\":%zu,\"canaries\":true,\"immutable_inputs\":true,\"down_fnv64\":\"%016llx\",\"inject_fnv64\":\"%016llx\"}\n",phase,mode,device,t,got.size(),gi.size(),scratch_words,(unsigned long long)hash(got.data(),got.size()*4),(unsigned long long)hash(gi.data(),gi.size()*4));
   return hash(got.data(),got.size()*4)^hash(gi.data(),gi.size()*4);
  };
  reference();candidate();uint64_t previous=verify("stream_actual_capture");
  cudaGraph_t graph;cudaGraphExec_t executable;
  ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));candidate();ck(cudaStreamEndCapture(s,&graph));
  ck(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));ck(cudaGraphLaunch(executable,s));verify("graph_actual_capture");
  // Reuse the captured graph after replacing input values. This is a separate
   // synthetic perturbation gate, not another real-workload measurement.
  for(size_t i=0;i<std::min<size_t>(64,x.size());++i)dx.host()[i]^=0x8000u;
  dx.upload();reference();ck(cudaGraphLaunch(executable,s));if(verify("graph_changed_input")==previous)throw std::runtime_error("changed input did not change outputs");
  const auto saved_lo=lo.read(),saved_inj=di.read();
  for(int tail:{1,255,2559,2561,4095,4097}) {
   if(hc::down(dx.dev(),dw.dev(),dwi.dev(),reinterpret_cast<float*>(lo.dev()),reinterpret_cast<float*>(di.dev()),tail,device,s)!=0)
    throw std::runtime_error("unqualified shape admitted");
   if(hc::inject(dx.dev(),dwi.dev(),reinterpret_cast<float*>(di.dev()),reinterpret_cast<float*>(lo.dev()),lo.n*4,tail,device,s))
    throw std::runtime_error("unqualified injection shape admitted");
  }
  if(hc::down(dx.dev(),dw.dev()+1,dwi.dev(),reinterpret_cast<float*>(lo.dev()),reinterpret_cast<float*>(di.dev()),t,device,s)!=0)
   throw std::runtime_error("misaligned down weights admitted");
  if(hc::inject(dx.dev(),dwi.dev(),reinterpret_cast<float*>(di.dev()),reinterpret_cast<float*>(di.dev()),lo.n*4,t,device,s))
   throw std::runtime_error("overlapping injection scratch admitted");
  if(hc::inject(dx.dev(),dwi.dev(),reinterpret_cast<float*>(di.dev()),reinterpret_cast<float*>(lo.dev()),size_t(t)*3*4*4-4,t,device,s))
   throw std::runtime_error("undersized injection scratch admitted");
  ck(cudaStreamSynchronize(s));if(lo.read()!=saved_lo||di.read()!=saved_inj)throw std::runtime_error("declined call wrote output");
  ck(cudaGraphExecDestroy(executable));ck(cudaGraphDestroy(graph));bc(cublasDestroy(h));ck(cudaStreamDestroy(s));
  std::puts("{\"kind\":\"done\",\"status\":\"PASS\",\"scope\":\"production HC object bitwise/graph/scratch guards, not E2E qualification\"}");
  return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"qwen4_hc_parity: %s\n",e.what());return 1;}
}
