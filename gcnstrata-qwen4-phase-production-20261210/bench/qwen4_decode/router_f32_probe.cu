#include <hip/hip_runtime.h>
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace K=strata::kernels;
constexpr int N=2048,NE=256,Top=8,Cap=64,PlanWords=1024;
#define HIP(call) do { auto e=(call); if(e!=hipSuccess)throw std::runtime_error(std::string(#call)+": "+hipGetErrorString(e)); }while(0)
void need(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
uint64_t oracle_words=0,plan_entries=0,refresh_words=0;
// Allocation poison is on the default stream. Close that initialization before
// any nonblocking compute-stream consumer, including temporary oracle outputs.
// Allocation/setup and this join are outside every measured graph.
template<class T> struct Device {
    T* base=nullptr;T* p=nullptr;size_t n;
    explicit Device(size_t count):n(count){HIP(hipMalloc(reinterpret_cast<void**>(&base),(n+64)*sizeof(T)));p=base+32;HIP(hipMemset(base,0xa7,(n+64)*sizeof(T)));HIP(hipDeviceSynchronize());}
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
    ~Device(){if(base)hipFree(base);}
    void put(const std::vector<T>& v,hipStream_t s){need(v.size()<=n,"upload extent");HIP(hipMemcpyAsync(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice,s));}
    std::vector<T> get(size_t count,hipStream_t s)const{need(count<=n,"read extent");HIP(hipStreamSynchronize(s));std::vector<T> v(count);HIP(hipMemcpy(v.data(),p,count*sizeof(T),hipMemcpyDeviceToHost));return v;}
    void guards(hipStream_t s,size_t active=SIZE_MAX)const{
        HIP(hipStreamSynchronize(s));std::vector<unsigned char> v(64*sizeof(T));
        HIP(hipMemcpy(v.data(),base,32*sizeof(T),hipMemcpyDeviceToHost));
        HIP(hipMemcpy(v.data()+32*sizeof(T),p+n,32*sizeof(T),hipMemcpyDeviceToHost));
        need(std::all_of(v.begin(),v.end(),[](auto x){return x==0xa7;}),"allocation guard changed");
        if(active<n){v.resize((n-active)*sizeof(T));HIP(hipMemcpy(v.data(),p+active,v.size(),hipMemcpyDeviceToHost));need(std::all_of(v.begin(),v.end(),[](auto x){return x==0xa7;}),"inactive output tail changed");}
    }
};
template<class T> std::vector<T> read(const std::string& name,size_t n){
    std::ifstream f(name,std::ios::binary|std::ios::ate);need(bool(f),"input missing");need(size_t(f.tellg())==n*sizeof(T),"input extent");f.seekg(0);std::vector<T> v(n);f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));need(bool(f),"input short read");return v;
}
template<class T> bool exact(const std::vector<T>& a,const std::vector<T>& b){return a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(T))==0;}
// Independent serial implementation of the declared parallel target. It emulates
// each logical lane's arithmetic, then uses a sequential stable selection rather
// than the production warp argmax. This oracle is never included in a timer.
__global__ void serial_oracle(const float* logits,int32_t* ids,float* weights,int rows){
    const int row=blockIdx.x;if(row>=rows || threadIdx.x)return;
    float value[NE],sum[32],previous[32],selected[Top];float maximum=-INFINITY;
    for(int e=0;e<NE;++e)maximum=fmaxf(maximum,logits[size_t(row)*NE+e]);
    for(int lane=0;lane<32;++lane){float acc=0.0f;for(int i=0;i<8;++i){const int e=lane+32*i;value[e]=expf(logits[size_t(row)*NE+e]-maximum);acc=__fadd_rn(acc,value[e]);}sum[lane]=acc;}
    for(int mask=16;mask;mask>>=1){for(int lane=0;lane<32;++lane)previous[lane]=sum[lane];for(int lane=0;lane<32;++lane)sum[lane]=__fadd_rn(previous[lane],previous[lane^mask]);}
    const float inv=1.0f/sum[0];for(int e=0;e<NE;++e)value[e]=__fmul_rn(value[e],inv);
    for(int lane=0;lane<32;++lane)sum[lane]=0.0f;
    for(int rank=0;rank<Top;++rank){int best=0;for(int e=1;e<NE;++e)if(value[e]>value[best])best=e;ids[size_t(row)*Top+rank]=best;selected[rank]=value[best];sum[best&31]=__fadd_rn(sum[best&31],value[best]);value[best]=-INFINITY;}
    for(int mask=16;mask;mask>>=1){for(int lane=0;lane<32;++lane)previous[lane]=sum[lane];for(int lane=0;lane<32;++lane)sum[lane]=__fadd_rn(previous[lane],previous[lane^mask]);}
    const float inv_selected=1.0f/fmaxf(sum[0],6.103515625e-5f);
    for(int rank=0;rank<Top;++rank)weights[size_t(row)*Top+rank]=__fmul_rn(selected[rank],inv_selected);
}
struct Graph {
    hipGraph_t g=nullptr;hipGraphExec_t exec=nullptr;int iterations;
    Graph(hipStream_t s,const std::function<void()>& f,int repeats=16):iterations(repeats){HIP(hipStreamBeginCapture(s,hipStreamCaptureModeGlobal));for(int i=0;i<repeats;++i)f();HIP(hipStreamEndCapture(s,&g));HIP(hipGraphInstantiate(&exec,g,nullptr,nullptr,0));}
    ~Graph(){if(exec)hipGraphExecDestroy(exec);if(g)hipGraphDestroy(g);}
    void run(hipStream_t s){HIP(hipGraphLaunch(exec,s));}
    double time(hipStream_t s){hipEvent_t a,b;HIP(hipEventCreate(&a));HIP(hipEventCreate(&b));HIP(hipEventRecord(a,s));run(s);HIP(hipEventRecord(b,s));HIP(hipEventSynchronize(b));float ms=0;HIP(hipEventElapsedTime(&ms,a,b));HIP(hipEventDestroy(a));HIP(hipEventDestroy(b));return double(ms)*1000/iterations;}
};
std::array<double,2> abba(Graph& a,Graph& b,hipStream_t s){for(int i=0;i<3;++i){a.run(s);b.run(s);}HIP(hipStreamSynchronize(s));std::array<double,2> total{};for(int repeat=0;repeat<2;++repeat){total[0]+=a.time(s);total[1]+=b.time(s);total[1]+=b.time(s);total[0]+=a.time(s);}total[0]/=4;total[1]/=4;return total;}
void plan_check(const std::vector<int32_t>& ids,const std::vector<int32_t>& p,uintptr_t cache){
    std::vector<int> experts;std::vector<std::vector<int>> groups;
    for(int i=0;i<int(ids.size());++i){need(ids[i]>=0 && ids[i]<NE,"route ID extent");auto at=std::find(experts.begin(),experts.end(),ids[i]);if(at==experts.end()){experts.push_back(ids[i]);groups.push_back({i});}else groups[size_t(at-experts.begin())].push_back(i);}
    need(p[0]==int(groups.size()) && p[1]==int(ids.size()) && p[2]==0,"plan counts");
    constexpr int dst=4+Cap+1,tok=dst+Cap,ptr=(4+(Cap+1)+2*Cap+1)&~1;
    int offset=0;for(size_t g=0;g<groups.size();++g){need(p[4+g]==offset,"plan start");uint64_t address=0;std::memcpy(&address,p.data()+ptr+g*2,8);need(address==cache+size_t(experts[g])*16,"plan pointer");for(int index:groups[g]){need(p[dst+offset]==index && p[tok+offset]==index/Top,"plan order/token");++offset;}}
    need(p[4+groups.size()]==int(ids.size()) && p[ptr+4*Cap]==int(ids.size()),"plan end");plan_entries+=ids.size();
}
void compare_target(Device<float>& logits,Device<int32_t>& ids,Device<float>& weights,int rows,hipStream_t s){
    Device<int32_t> ri(size_t(rows)*Top);Device<float> rw(size_t(rows)*Top);
    serial_oracle<<<rows,64,0,s>>>(logits.p,ri.p,rw.p,rows);HIP(hipGetLastError());
    need(exact(ids.get(size_t(rows)*Top,s),ri.get(size_t(rows)*Top,s)),"serial target IDs differ");
    need(exact(weights.get(size_t(rows)*Top,s),rw.get(size_t(rows)*Top,s)),"serial target weights differ");
    ri.guards(s);rw.guards(s);oracle_words+=uint64_t(rows)*Top*2;
}
void stress(hipStream_t s){
    for(int rows:{1,2,3,4,8,17,511,512,4096}){
        std::vector<float> x(size_t(rows)*NE);
        for(int r=0;r<rows;++r)for(int e=0;e<NE;++e){float v=float((r*13+e*11)%257-128)/16.0f;switch(r%8){case 1:v=1;break;case 2:v=float(e%7)/8;break;case 3:v=e==255?10000.0f:-10000.0f;break;case 4:v=0;break;case 5:v=1.0f+float(e%17)*0x1p-23f;break;case 6:v=(e%32==5)?float(e)/32.0f:-20.0f;break;default:break;}x[size_t(r)*NE+e]=v;}
        Device<float> logit(x.size()),weight(size_t(rows)*Top),again(size_t(rows)*Top);Device<int32_t> ids(size_t(rows)*Top),again_ids(size_t(rows)*Top);
        logit.put(x,s);HIP(hipDeviceSynchronize());K::native_router_topk(logit.p,ids.p,weight.p,NE,Top,rows,s);compare_target(logit,ids,weight,rows,s);
        for(int r=0;r<rows;++r)K::native_router_topk(logit.p+size_t(r)*NE,again_ids.p+size_t(r)*Top,again.p+size_t(r)*Top,NE,Top,1,s);
        need(exact(weight.get(size_t(rows)*Top,s),again.get(size_t(rows)*Top,s)) && exact(ids.get(size_t(rows)*Top,s),again_ids.get(size_t(rows)*Top,s)),"bulk/individual target differs");oracle_words+=uint64_t(rows)*Top*2;
        need(exact(logit.get(x.size(),s),x),"stress input changed");logit.guards(s);ids.guards(s);weight.guards(s);again.guards(s);again_ids.guards(s);
        std::printf("{\"kind\":\"stress\",\"T\":%d,\"exact_serial_target\":true,\"individual_rows_exact\":true}\n",rows);
    }
}
void fixture(int layer,const std::string& wfile,const std::string& afile,const std::string& bfile,hipStream_t s){
    const auto hw=read<uint16_t>(wfile,size_t(N)*NE);const auto xa=read<float>(afile,8*N),xb=read<float>(bfile,8*N);
    for(auto h:hw)need(std::isfinite(std::bit_cast<float>(uint32_t(h)<<16)),"nonfinite source weight");
    for(auto v:xa)need(std::isfinite(v),"nonfinite A input");for(auto v:xb)need(std::isfinite(v),"nonfinite B input");
    Device<uint16_t> w(hw.size());w.put(hw,s);Device<int32_t> res(NE);std::vector<int32_t> hr(NE);for(int i=0;i<NE;++i)hr[i]=i;res.put(hr,s);Device<uint8_t> cache(NE*16);
    for(int t=1;t<=8;++t){
        Device<float> x(8*N),logit(8*NE),weight(8*Top),old_weight(8*Top),single_logit(8*NE),single_weight(8*Top);
        Device<int32_t> ids(8*Top),old_ids(8*Top),single_ids(8*Top),plan(PlanWords);Device<uint32_t> error(1);error.put(std::vector<uint32_t>{0},s);x.put(xa,s);HIP(hipDeviceSynchronize());
        auto route=[&](bool candidate){if(candidate)K::native_router_topk(logit.p,ids.p,weight.p,NE,Top,t,s);else K::router_top10(logit.p,t,NE,Top,old_ids.p,old_weight.p,s);};
        auto full=[&](bool candidate){K::bf16_gemv_fp32_mmvf_cols(x.p,w.p,logit.p,N,NE,t,s);route(candidate);K::resident_plan(candidate?ids.p:old_ids.p,t*Top,Top,res.p,NE,cache.p,nullptr,16,plan.p,Cap,nullptr,0,s,error.p);};
        full(false);const auto baseline_ids=old_ids.get(t*Top,s);const auto baseline_weight=old_weight.get(t*Top,s);
        full(true);compare_target(logit,ids,weight,t,s);const auto a_ids=ids.get(t*Top,s);const auto a_weight=weight.get(t*Top,s);const auto a_logit=logit.get(t*NE,s);plan_check(a_ids,plan.get(PlanWords,s),uintptr_t(cache.p));
        for(int r=0;r<t;++r){K::bf16_gemv_fp32_mmvf_cols(x.p+size_t(r)*N,w.p,single_logit.p+size_t(r)*NE,N,NE,1,s);K::native_router_topk(single_logit.p+size_t(r)*NE,single_ids.p+size_t(r)*Top,single_weight.p+size_t(r)*Top,NE,Top,1,s);}
        need(exact(a_logit,single_logit.get(t*NE,s)) && exact(a_ids,single_ids.get(t*Top,s)) && exact(a_weight,single_weight.get(t*Top,s)),"complete T1/width arithmetic differs");oracle_words+=uint64_t(t)*(NE+2*Top);
        Graph a(s,[&]{full(false);}),b(s,[&]{full(true);});
        x.put(xb,s);b.run(s);const auto b_logit=logit.get(t*NE,s);need(!exact(a_logit,b_logit),"paired inputs failed to refresh projection");compare_target(logit,ids,weight,t,s);plan_check(ids.get(t*Top,s),plan.get(PlanWords,s),uintptr_t(cache.p));
        x.put(xa,s);b.run(s);need(exact(a_logit,logit.get(t*NE,s)) && exact(a_ids,ids.get(t*Top,s)) && exact(a_weight,weight.get(t*Top,s)),"captured A/B/A restoration failed");refresh_words+=uint64_t(t)*(NE+2*Top)*2;
        const auto times=abba(a,b,s);Graph select_a(s,[&]{route(false);}),select_b(s,[&]{route(true);});const auto select=abba(select_a,select_b,s);
        size_t id_difference=0;float max_abs=0;for(int i=0;i<t*Top;++i){id_difference+=baseline_ids[i]!=a_ids[i];max_abs=std::max(max_abs,std::abs(baseline_weight[i]-a_weight[i]));}
        need(error.get(1,s)[0]==0,"resident plan error");need(exact(x.get(8*N,s),xa),"fixture input changed");
        x.guards(s);logit.guards(s,t*NE);weight.guards(s,t*Top);ids.guards(s,t*Top);old_weight.guards(s,t*Top);old_ids.guards(s,t*Top);single_logit.guards(s,t*NE);single_weight.guards(s,t*Top);single_ids.guards(s,t*Top);plan.guards(s);error.guards(s);
        std::printf("{\"kind\":\"complete_router_timing\",\"layer\":%d,\"T\":%d,\"baseline_us\":%.9f,\"candidate_us\":%.9f,\"ratio\":%.9f,\"selection_baseline_us\":%.9f,\"selection_candidate_us\":%.9f,\"baseline_id_differences\":%zu,\"baseline_weight_max_abs\":%.9g,\"graph_iterations\":16,\"ABBA_repeats\":2,\"actual_T8_prefix\":true,\"own_target_exact\":true}\n",layer,t,times[0],times[1],times[1]/times[0],select[0],select[1],id_difference,max_abs);
    }
    need(exact(w.get(hw.size(),s),hw),"original matrix changed");w.guards(s);res.guards(s);cache.guards(s);
}
int main(int argc,char** argv){try{
    need(argc==2,"usage: router_f32_probe fixture-manifest.txt");need(!std::getenv("STRATA_Q4_ROUTER_F32"),"component baseline requires absent profile control");
    std::printf("{\"kind\":\"identity\",\"target\":\"qwen4-router-f32-softmax-top8-v1\",\"N\":2048,\"experts\":256,\"topk\":8,\"baseline\":\"selected_fp64_decode_router\"}\n");
    HIP(hipSetDevice(0));hipDeviceProp_t prop;HIP(hipGetDeviceProperties(&prop,0));need(std::string(prop.gcnArchName).starts_with("gfx906"),"requires gfx906");
    hipStream_t s;HIP(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));stress(s);
    std::ifstream f(argv[1]);need(bool(f),"fixture manifest missing");std::string line;int cases=0;
    while(std::getline(f,line)){if(line.empty())continue;std::istringstream in(line);int layer;std::string w,a,b,junk;need(bool(in>>layer>>w>>a>>b) && !(in>>junk),"fixture manifest record");fixture(layer,w,a,b,s);++cases;}
    need(cases==4,"four actual layer fixtures required");HIP(hipStreamSynchronize(s));HIP(hipStreamDestroy(s));
    std::printf("{\"kind\":\"closure\",\"status\":\"PASS_ROUTER_F32_COMPONENT\",\"actual_layers\":4,\"actual_prefix_cases\":32,\"oracle_words\":%llu,\"plan_entries\":%llu,\"refreshed_words\":%llu,\"quality_measured\":false,\"production_qualified\":false}\n",(unsigned long long)oracle_words,(unsigned long long)plan_entries,(unsigned long long)refresh_words);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"router_f32_probe: %s\n",e.what());return 2;}}
