// Same-device component oracle for permanent whole-expert EP2 kernels.
// argv: DEVICE OUTPUT_DIRECTORY BANK CAPTURE [BANK CAPTURE ...]
// Peer transport, persistent body, quality and capacity need separate gates.
#include "strata/kernels/qwen4_ep2.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace {
constexpr int N = 2048, Top = 8;
size_t checked_bytes = 0, plan_cases = 0, reduction_cases = 0, graph_cases = 0;
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
void ck(cudaError_t e, const char* label) {
    if (e != cudaSuccess) fail(std::string(label) + ": " + cudaGetErrorString(e));
}
void need(bool x, const char* label) { if (!x) fail(label); }
template<class T> void read(std::ifstream& in, T* p, size_t n) {
    if (!in.read(reinterpret_cast<char*>(p), n*sizeof(T))) fail("truncated fixture");
}
void exact(const void* a, const void* b, size_t bytes, const char* label) {
    if (std::memcmp(a,b,bytes)) fail(std::string("byte mismatch: ")+label);
    checked_bytes += bytes;
}
template<class T> std::vector<uint8_t> as_bytes(const std::vector<T>& x) {
    std::vector<uint8_t> b(x.size()*sizeof(T));
    std::memcpy(b.data(),x.data(),b.size()); return b;
}
struct Buffer {
    size_t bytes; uint8_t* allocation = nullptr; uint8_t* data = nullptr;
    explicit Buffer(size_t n) : bytes(n) {
        need(n>0,"empty buffer"); ck(cudaMalloc((void**)&allocation,n+512),"allocate");
        data=allocation+256; ck(cudaMemset(allocation,0xa7,n+512),"initial poison");
    }
    ~Buffer() { if (allocation) cudaFree(allocation); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    template<class T> T* as() const { return reinterpret_cast<T*>(data); }
    void put(const void* p,size_t n) {
        need(n==bytes,"upload size"); ck(cudaMemcpy(data,p,n,cudaMemcpyHostToDevice),"upload");
    }
    template<class T> void put(const std::vector<T>& x) { put(x.data(),x.size()*sizeof(T)); }
    void fill(uint8_t value,cudaStream_t s) { ck(cudaMemsetAsync(data,value,bytes,s),"fill"); }
    std::vector<uint8_t> get() const {
        std::vector<uint8_t> out(bytes); ck(cudaMemcpy(out.data(),data,bytes,cudaMemcpyDeviceToHost),"readback");return out;
    }
    void equals(const std::vector<uint8_t>& expected,const char* label) const {
        auto out=get();need(out.size()==expected.size(),"comparison size");exact(out.data(),expected.data(),out.size(),label);
    }
    void guard() const {
        std::array<uint8_t,512> g{};
        ck(cudaMemcpy(g.data(),allocation,256,cudaMemcpyDeviceToHost),"guard front");
        ck(cudaMemcpy(g.data()+256,data+bytes,256,cudaMemcpyDeviceToHost),"guard back");
        for (auto v:g) need(v==0xa7,"allocation guard changed");
    }
};
struct Stream {
    cudaStream_t s=nullptr;
    Stream() { ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream"); }
    ~Stream() { if(s){cudaStreamSynchronize(s);cudaStreamDestroy(s);} }
    void sync() { ck(cudaStreamSynchronize(s),"stream synchronize"); }
};
struct Graph {
    cudaGraphExec_t exec=nullptr;
    ~Graph() { if(exec) cudaGraphExecDestroy(exec); }
    template<class Fn> void make(cudaStream_t s,Fn&& fn) {
        ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal),"begin capture");fn();
        cudaGraph_t graph=nullptr;ck(cudaStreamEndCapture(s,&graph),"end capture");
        auto e=cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0);cudaGraphDestroy(graph);ck(e,"instantiate");
    }
    void run(cudaStream_t s) {ck(cudaGraphLaunch(exec,s),"graph launch");++graph_cases;}
};

// Independent ordered host containers; no reuse of the device prefix/grouping
// algorithm or legacy qwen4_ep_plan_fill. Untouched plan bytes stay poisoned.
std::vector<uint8_t> expected_plan(const std::vector<int32_t>& ids, int T, int parity,
        const std::vector<unsigned long long>& ptrs, int capacity, uint32_t& error) {
    std::vector<uint8_t> expected(K::qwen4_ep2_plan_i32(capacity)*4,0xa7);
    auto put32=[&](size_t i,int32_t x){std::memcpy(expected.data()+i*4,&x,4);};
    const size_t po=K::qwen4_ep2_plan_ptr_offset(capacity);
    auto put64=[&](size_t i,unsigned long long x){std::memcpy(expected.data()+po*4+i*8,&x,8);};
    std::vector<int> order;
    std::map<int,std::vector<int>> groups;
    uint32_t bad=0;
    for (int j=0;j<T*Top;++j) {
        const int e=ids[j];
        if(e<0||e>=256){bad|=1;continue;}
        if((e&1)!=parity)continue;
        if(!ptrs[e]){bad|=2;continue;}
        if(!groups.count(e))order.push_back(e);
        groups[e].push_back(j);
    }
    for(int j=0;j<4;++j)put32(j,0);
    if(bad){error|=bad;put32(4,0);put32(po+4*capacity,0);return expected;}
    int rows=0;
    for(size_t g=0;g<order.size();++g){
        put32(4+g,rows);put64(g,ptrs[order[g]]);
        for(int j:groups.at(order[g])){
            put32(5+capacity+rows,j);put32(5+2*capacity+rows,j/Top);++rows;
        }
    }
    put32(4+order.size(),rows);put32(po+4*capacity,rows);
    put32(0,int(order.size()));put32(1,rows);return expected;
}

void plan_oracle() {
    Stream s; Buffer ids(64*4), ptrs(256*8), error(4);
    std::vector<unsigned long long> pointers(256);
    for(int e=0;e<256;++e)pointers[e]=0x100000ull+4096ull*e;
    std::vector<int32_t> routes(64);
    for(int T=1;T<=8;++T)for(int parity=0;parity<2;++parity)
    for(int capacity:{T*Top,64}){
        Buffer plan(K::qwen4_ep2_plan_i32(capacity)*4);
        Graph graph;graph.make(s.s,[&]{need(K::qwen4_ep2_plan(ids.as<int32_t>(),T,ptrs.as<unsigned long long>(),
            parity,plan.as<int32_t>(),capacity,error.as<uint32_t>(),s.s),"plan capture admission");});
        uint32_t sticky=0;error.put(&sticky,4);
        for(int pattern=0;pattern<11;++pattern){
            auto table=pointers;
            for(int j=0;j<64;++j){
                routes[j]=pattern==0?j:pattern==1?2*(j%32):pattern==2?2*(j%32)+1:
                    pattern==3?7:pattern==4?(63-j):((j*37+(j/8)*3)&255);
            }
            if(pattern==6)routes[T*Top-1]=-1;
            if(pattern==7)routes[T*Top/2]=256;
            if(pattern==8){routes[0]=parity;table[parity]=0;}
            if(pattern==9){routes[0]=1-parity;table[1-parity]=0;}
            if(pattern==10){sticky=0;error.put(&sticky,4);}
            ids.put(routes);ptrs.put(table);plan.fill(0xa7,s.s);
            auto expected=expected_plan(routes,T,parity,table,capacity,sticky);
            if(pattern&1)graph.run(s.s);
            else need(K::qwen4_ep2_plan(ids.as<int32_t>(),T,ptrs.as<unsigned long long>(),parity,
                plan.as<int32_t>(),capacity,error.as<uint32_t>(),s.s),"plan eager admission");
            s.sync();plan.equals(expected,"complete sparse plan bytes");
            const auto actual_error=error.get();exact(actual_error.data(),&sticky,4,"sticky plan error");
            ids.equals(as_bytes(routes),"ids unchanged");ptrs.equals(as_bytes(table),"pointers unchanged");
            plan.guard();ids.guard();ptrs.guard();error.guard();++plan_cases;
        }
    }
    need(!K::qwen4_ep2_plan(nullptr,1,ptrs.as<unsigned long long>(),0,ids.as<int32_t>(),8,error.as<uint32_t>(),s.s),"null ids rejected");
    need(!K::qwen4_ep2_plan(ids.as<int32_t>(),9,ptrs.as<unsigned long long>(),0,ids.as<int32_t>(),64,error.as<uint32_t>(),s.s),"wide plan rejected");
    need(!K::qwen4_ep2_plan(ids.as<int32_t>(),2,ptrs.as<unsigned long long>(),0,ids.as<int32_t>(),8,error.as<uint32_t>(),s.s),"small plan rejected");
}

float rounded_mul(float a,float b) { volatile float v=a*b;return v; }
float rounded_add(float a,float b) { volatile float v=a+b;return v; }
std::array<std::vector<float>,3> reduce_reference(const std::vector<float>& parts,
        const std::vector<int32_t>& ids,const std::vector<float>& weights,
        const std::vector<float>& shared,int T) {
    std::array<std::vector<float>,3> out;
    for(auto& x:out)x.resize(size_t(T)*N);
    for(int t=0;t<T;++t){
        std::array<std::vector<int>,2> slots;
        for(int k=0;k<Top;++k)slots[ids[t*Top+k]&1].push_back(k);
        for(int c=0;c<N;++c){
            for(int parity=0;parity<2;++parity){
                float sum=0.0f;
                if(!slots[parity].empty()){
                    int k=slots[parity][0];sum=rounded_mul(parts[(size_t(t)*Top+k)*N+c],weights[t*Top+k]);
                    for(size_t j=1;j<slots[parity].size();++j){k=slots[parity][j];sum=std::fma(parts[(size_t(t)*Top+k)*N+c],weights[t*Top+k],sum);}
                }
                out[parity][size_t(t)*N+c]=sum;
            }
            float sum=rounded_add(out[0][size_t(t)*N+c],out[1][size_t(t)*N+c]);
            if(!shared.empty())sum=rounded_add(sum,shared[size_t(t)*N+c]);
            out[2][size_t(t)*N+c]=sum;
        }
    }
    return out;
}

void reduction_oracle() {
    // Prefill-shaped batch, empty local sets, signed zero, finite cancellation,
    // and sNaN poison in every unowned source row. CPU uses std::fma explicitly.
    for(int T:{1,2,3,4,5,6,7,8,17,768})for(int pattern=0;pattern<(T>8?1:4);++pattern){
        Stream s;
        std::vector<int32_t> ids(size_t(T)*Top);
        std::vector<float> parts(size_t(T)*Top*N),weights(ids.size()),shared(size_t(T)*N);
        for(int t=0;t<T;++t)for(int k=0;k<Top;++k){
            const int j=t*Top+k;ids[j]=pattern==1?2*k:pattern==2?2*k+1:k;
            weights[j]=pattern==3?1.0f:float(k+1)*0.0625f;
            for(int c=0;c<N;++c){
                float v=float(((t+1)*17+k*37+c*3)%257-128)*0.00390625f;
                if(pattern==3)v=k==0?-0.0f:k==1?1.0e20f:k==2?-1.0e20f:float(k-4);
                parts[size_t(j)*N+c]=v;
            }
        }
        for(size_t i=0;i<shared.size();++i)shared[i]=pattern==3?0.0f:float(int(i%13)-6)*0.015625f;
        const auto expected=reduce_reference(parts,ids,weights,shared,T);
        Buffer ids_d(ids.size()*4),weights_d(weights.size()*4),shared_d(shared.size()*4);
        Buffer parts0(parts.size()*4),parts1(parts.size()*4),partial0(shared.size()*4),partial1(shared.size()*4),output(shared.size()*4);
        ids_d.put(ids);weights_d.put(weights);shared_d.put(shared);
        auto sparse0=parts,sparse1=parts;
        const uint32_t nan_bits=0x7f800123u;float poison;std::memcpy(&poison,&nan_bits,4);
        for(size_t j=0;j<ids.size();++j)std::fill_n(((ids[j]&1)?sparse0:sparse1).data()+j*N,N,poison);
        parts0.put(sparse0);parts1.put(sparse1);
        auto run=[&]{
            need(K::qwen4_ep2_partial_reduce_v1(parts0.as<float>(),ids_d.as<int32_t>(),weights_d.as<float>(),partial0.as<float>(),T,0,s.s),"reduce0");
            need(K::qwen4_ep2_partial_reduce_v1(parts1.as<float>(),ids_d.as<int32_t>(),weights_d.as<float>(),partial1.as<float>(),T,1,s.s),"reduce1");
            need(K::qwen4_ep2_partial_finish_v1(partial0.as<float>(),partial1.as<float>(),shared_d.as<float>(),output.as<float>(),T,s.s),"finish");
        };
        Graph graph;graph.make(s.s,run);
        for(int replay=0;replay<2;++replay){
            for(auto* b:{&partial0,&partial1,&output})b->fill(0xcd,s.s);
            if(replay)graph.run(s.s);else run();s.sync();
            partial0.equals(as_bytes(expected[0]),"CPU partial0");partial1.equals(as_bytes(expected[1]),"CPU partial1");output.equals(as_bytes(expected[2]),"CPU final");
            for(auto* b:{&ids_d,&weights_d,&shared_d,&parts0,&parts1,&partial0,&partial1,&output})b->guard();
            ++reduction_cases;
        }
        parts0.equals(as_bytes(sparse0),"unowned poison0 preserved");parts1.equals(as_bytes(sparse1),"unowned poison1 preserved");
    }
}

struct Frame {
    std::array<int64_t,17> h{};
    int T=0,layer=0;
    std::vector<float> x,w,shared,sg,output;
    std::vector<int32_t> ids,tokens;
    explicit Frame(const char* path){
        std::ifstream in(path,std::ios::binary);need(bool(in),"capture open");
        char magic[8];read(in,magic,8);need(!std::memcmp(magic,"Q4MOCAP1",8),"capture magic");read(in,h.data(),h.size());
        need(h[0]==1&&h[5]>=1&&h[5]<=8&&h[6]==N&&h[7]==Top&&h[13]==256&&h[14]==512&&
            h[4]>=0&&h[4]<40&&h[12]==65536,"actual all-resident ungated frame required");
        T=int(h[5]);layer=int(h[4]);x.resize(T*N);w.resize(T*Top);shared.resize(T*N);sg.resize(T);output.resize(T*N);ids.resize(T*Top);tokens.resize(T);
        read(in,x.data(),x.size());read(in,ids.data(),ids.size());read(in,w.data(),w.size());read(in,shared.data(),shared.size());
        read(in,sg.data(),sg.size());read(in,output.data(),output.size());read(in,tokens.data(),tokens.size());
        char extra;need(!in.read(&extra,1),"trailing capture");
        for(const auto* values:{&x,&w,&shared,&sg,&output})for(float v:*values)need(std::isfinite(v),"nonfinite capture");
        for(int t=0;t<T;++t){std::set<int> unique;for(int k=0;k<Top;++k){int e=ids[t*Top+k];need(e>=0&&e<256&&unique.insert(e).second,"invalid actual route");}}
    }
};
struct Bank {
    K::NativeExpertLayout L;int layer=-1;std::vector<int32_t> ids,slots;std::vector<uint8_t> data;
    explicit Bank(const char* path):slots(256,-1){
        std::ifstream in(path,std::ios::binary);need(bool(in),"bank open");char magic[8];read(in,magic,8);need(!std::memcmp(magic,"Q4W8PK01",8),"bank magic");
        std::array<uint64_t,8> h{};read(in,h.data(),h.size());
        need(h[0]==1&&h[1]<40&&h[4]==N&&h[5]==512&&h[6]>=1&&h[6]<=64&&
            (h[2]==12||h[2]==13||h[2]==23)&&(h[3]==13||h[3]==14),"bank geometry/formats");
        layer=int(h[1]);L=K::native_expert_layout(int(h[2]),int(h[3]),N,512);need(L.bytes==h[7]&&!L.tail_off,"bank exact native layout");
        ids.resize(size_t(h[6]));read(in,ids.data(),ids.size());for(size_t i=0;i<ids.size();++i){int e=ids[i];need(e>=0&&e<256&&(!i||e>ids[i-1]),"bank ids");slots[e]=int(i);}
        data.resize(ids.size()*L.bytes);read(in,data.data(),data.size());char extra;need(!in.read(&extra,1),"trailing bank");
    }
};
std::vector<float> floats(const Buffer& b){auto bytes=b.get();need(!(bytes.size()%4),"float byte extent");std::vector<float> x(bytes.size()/4);std::memcpy(x.data(),bytes.data(),bytes.size());return x;}

void actual_oracle(const Bank& bank,const Frame& f,const std::filesystem::path& outdir){
    need(bank.layer==f.layer,"bank/capture layer");for(int e:f.ids)need(bank.slots[e]>=0,"missing actual expert");
    Stream s;const int entries=f.T*Top,capacity=64;
    Buffer weights(bank.data.size()),x(f.x.size()*4),ids(entries*4),w(entries*4),shared(f.shared.size()*4),q(size_t(f.T)*N/32*36),res(256*4);
    Buffer ptr0(256*8),ptr1(256*8),error0(4),error1(4),base_error(4);
    Buffer plan0(K::qwen4_ep2_plan_i32(capacity)*4),plan1(K::qwen4_ep2_plan_i32(capacity)*4),baseplan(K::qwen4_ep2_plan_i32(capacity)*4);
    Buffer scratch0(K::native_expert_scratch_bytes(entries,512)),scratch1(K::native_expert_scratch_bytes(entries,512)),base_scratch(K::native_expert_scratch_bytes(entries,512));
    const size_t part_bytes=size_t(entries)*N*4,output_bytes=f.output.size()*4;
    Buffer part0(part_bytes),part1(part_bytes),base_parts(part_bytes),gathered(part_bytes);
    Buffer partial0(output_bytes),partial1(output_bytes),partial_out(output_bytes),base_out(output_bytes),exact_out(output_bytes);
    weights.put(bank.data);x.put(f.x);shared.put(f.shared);res.put(bank.slots);
    std::array<std::vector<unsigned long long>,2> tables;for(auto& t:tables)t.resize(256,0);
    for(size_t j=0;j<bank.ids.size();++j){int e=bank.ids[j];tables[e&1][e]=reinterpret_cast<unsigned long long>(weights.data+j*bank.L.bytes);}
    ptr0.put(tables[0]);ptr1.put(tables[1]);
    for(auto* b:{&scratch0,&scratch1,&base_scratch,&error0,&error1,&base_error})b->fill(0,s.s);s.sync();
    auto baseline=[&]{
        K::quantize_q8_1_rows(x.as<float>(),f.T,N,q.data,s.s);
        K::resident_plan(ids.as<int32_t>(),entries,Top,res.as<int32_t>(),256,weights.data,nullptr,bank.L.bytes,
            baseplan.as<int32_t>(),capacity,nullptr,0,s.s,base_error.as<uint32_t>());
        auto p=K::qwen4_ep2_plan_view(baseplan.as<int32_t>(),capacity);
        K::native_expert_grouped(bank.L,p.ptr,p.start,p.counts,p.dst,p.tok,entries,entries,q.data,base_scratch.data,base_parts.as<float>(),s.s);
        K::native_moe_combine_multi(base_parts.as<float>(),w.as<float>(),shared.as<float>(),base_out.as<float>(),N,Top,f.T,s.s);
    };
    auto candidate=[&]{
        K::quantize_q8_1_rows(x.as<float>(),f.T,N,q.data,s.s);
        need(K::qwen4_ep2_plan(ids.as<int32_t>(),f.T,ptr0.as<unsigned long long>(),0,plan0.as<int32_t>(),capacity,error0.as<uint32_t>(),s.s),"actual plan0");
        need(K::qwen4_ep2_plan(ids.as<int32_t>(),f.T,ptr1.as<unsigned long long>(),1,plan1.as<int32_t>(),capacity,error1.as<uint32_t>(),s.s),"actual plan1");
        need(K::qwen4_ep2_experts(bank.L,plan0.as<int32_t>(),capacity,f.T,q.data,scratch0.data,part0.as<float>(),s.s),"actual expert0");
        need(K::qwen4_ep2_experts(bank.L,plan1.as<int32_t>(),capacity,f.T,q.data,scratch1.data,part1.as<float>(),s.s),"actual expert1");
        need(K::qwen4_ep2_partial_reduce_v1(part0.as<float>(),ids.as<int32_t>(),w.as<float>(),partial0.as<float>(),f.T,0,s.s),"actual partial0");
        need(K::qwen4_ep2_partial_reduce_v1(part1.as<float>(),ids.as<int32_t>(),w.as<float>(),partial1.as<float>(),f.T,1,s.s),"actual partial1");
        need(K::qwen4_ep2_partial_finish_v1(partial0.as<float>(),partial1.as<float>(),shared.as<float>(),partial_out.as<float>(),f.T,s.s),"actual finish");
    };
    // One captured graph sees A, a changed route/weight ordering B, then A.
    // Each case has an ordinary-native baseline before capture replay.
    ids.put(f.ids);w.put(f.w);baseline();candidate();s.sync();
    Graph graph;graph.make(s.s,candidate);
    for(int replay=0;replay<7;++replay){
        auto route=f.ids;auto route_w=f.w;
        if(replay==2)for(int t=0;t<f.T;++t){std::reverse(route.begin()+t*Top,route.begin()+(t+1)*Top);std::reverse(route_w.begin()+t*Top,route_w.begin()+(t+1)*Top);}
        if(replay==4||replay==5){
            const int parity=replay-4;
            auto chosen=std::find_if(bank.ids.begin(),bank.ids.end(),[&](int e){return (e&1)==parity;});
            need(chosen!=bank.ids.end(),"actual bank needs both parities for empty-group oracle");
            std::fill(route.begin(),route.end(),*chosen);
        }
        ids.put(route);w.put(route_w);baseline();s.sync();
        if(replay==0||replay==1||replay==3||replay==6)base_out.equals(as_bytes(f.output),"original actual target");
        const auto dense=floats(base_parts);
        const auto expected_q=q.get();
        for(auto* b:{&part0,&part1,&partial0,&partial1,&partial_out})b->fill(0xcd,s.s);
        if(replay==0)candidate();else graph.run(s.s);s.sync();
        q.equals(expected_q,"native Q8_1 input unchanged");
        uint32_t zero=0;for(auto* b:{&error0,&error1,&base_error}){auto e=b->get();exact(e.data(),&zero,4,"actual plan error");}
        auto bytes0=part0.get(),bytes1=part1.get();std::vector<float> reconstructed(dense.size());
        for(int j=0;j<entries;++j){
            const auto& owned=(route[j]&1)?bytes1:bytes0;const auto& foreign=(route[j]&1)?bytes0:bytes1;
            exact(owned.data()+size_t(j)*N*4,dense.data()+size_t(j)*N,N*4,"owned full-output row exact");
            for(size_t i=size_t(j)*N*4;i<size_t(j+1)*N*4;++i)need(foreign[i]==0xcd,"unowned part was written");
            std::memcpy(reconstructed.data()+size_t(j)*N,owned.data()+size_t(j)*N*4,N*4);
        }
        // Host gathering isolates expert+combine arithmetic from peer transport.
        gathered.put(reconstructed);K::native_moe_combine_multi(gathered.as<float>(),w.as<float>(),shared.as<float>(),exact_out.as<float>(),N,Top,f.T,s.s);s.sync();
        exact_out.equals(base_out.get(),"exact owned-route control");
        const auto expected=reduce_reference(dense,route,route_w,f.shared,f.T);
        partial0.equals(as_bytes(expected[0]),"actual CPU partial0");partial1.equals(as_bytes(expected[1]),"actual CPU partial1");partial_out.equals(as_bytes(expected[2]),"actual CPU v1 output");
        if(replay==0){
            double sq=0,norm=0;auto old=floats(base_out);for(size_t i=0;i<old.size();++i){double d=double(expected[2][i])-old[i];sq+=d*d;norm+=double(old[i])*old[i];}
            std::printf("{\"kind\":\"actual_ep2\",\"layer\":%d,\"T\":%d,\"partial_v1_nrmse_vs_original\":%.12g,\"exact_parts_control\":true,\"quality_qualified\":false}\n",f.layer,f.T,std::sqrt(sq/norm));
            std::ofstream out(outdir/("layer"+std::to_string(f.layer)+"-partial-v1.f32"),std::ios::binary);
            out.write(reinterpret_cast<const char*>(expected[2].data()),output_bytes);need(bool(out),"save partial reference");
        }
        for(auto* b:{&weights,&x,&ids,&w,&shared,&q,&res,&ptr0,&ptr1,&error0,&error1,&base_error,&plan0,&plan1,&baseplan,
                     &scratch0,&scratch1,&base_scratch,&part0,&part1,&base_parts,&gathered,&partial0,&partial1,&partial_out,&base_out,&exact_out})b->guard();
    }
    // Missing owned pointer must empty the plan, and a subsequent native expert
    // dispatch must write no output. Reset is explicit; no partial is committed.
    const int missing=f.ids[0],parity=missing&1;
    auto invalid=tables[parity];invalid[missing]=0;
    Buffer& badptr=parity?ptr1:ptr0;Buffer& badplan=parity?plan1:plan0;
    Buffer& baderr=parity?error1:error0;Buffer& badparts=parity?part1:part0;
    Buffer& badscratch=parity?scratch1:scratch0;
    badptr.put(invalid);badparts.fill(0xcd,s.s);
    need(K::qwen4_ep2_plan(ids.as<int32_t>(),f.T,badptr.as<unsigned long long>(),parity,badplan.as<int32_t>(),capacity,baderr.as<uint32_t>(),s.s),"invalid actual plan launch");
    need(K::qwen4_ep2_experts(bank.L,badplan.as<int32_t>(),capacity,f.T,q.data,badscratch.data,badparts.as<float>(),s.s),"empty invalid expert launch");
    s.sync();uint32_t expected_error=2;auto error_bytes=baderr.get();exact(error_bytes.data(),&expected_error,4,"missing pointer error");
    badparts.equals(std::vector<uint8_t>(part_bytes,0xcd),"invalid plan writes no parts");
    badptr.put(tables[parity]);baderr.fill(0,s.s);candidate();s.sync();
    const auto restored=reduce_reference(floats(base_parts),f.ids,f.w,f.shared,f.T);
    partial_out.equals(as_bytes(restored[2]),"explicit reset restores actual target v1");
    badptr.guard();badplan.guard();baderr.guard();badparts.guard();badscratch.guard();
    weights.equals(bank.data,"original bank unchanged");x.equals(as_bytes(f.x),"actual x unchanged");shared.equals(as_bytes(f.shared),"actual shared unchanged");
    ids.equals(as_bytes(f.ids),"actual ids unchanged");w.equals(as_bytes(f.w),"actual weights unchanged");res.equals(as_bytes(bank.slots),"residency unchanged");
    ptr0.equals(as_bytes(tables[0]),"original pointer table0");ptr1.equals(as_bytes(tables[1]),"original pointer table1");
}
} // namespace

int main(int argc,char** argv){
    try{
        if(argc<5||(argc-3)%2)fail("usage: DEVICE OUTPUT_DIRECTORY BANK CAPTURE [BANK CAPTURE ...]");
        char* end=nullptr;long dev=std::strtol(argv[1],&end,10);need(end&&!*end&&dev>=0&&dev<4,"device range");
        for(const char* name:{"STRATA_EXPERT_V2","STRATA_EXPERT_V2K","STRATA_GROUPED_V1","STRATA_EXP_MODE","STRATA_EXPDEC","STRATA_HIP_SWIGLU_FUSED","STRATA_OLD_IQ_MMVQ","STRATA_NO_SUB16_GU","STRATA_TSUM"})
            need(std::getenv(name)==nullptr,"expert dispatch overrides forbidden");
        const std::filesystem::path out(argv[2]);need(std::filesystem::create_directory(out),"new output directory required");
        ck(cudaSetDevice(int(dev)),"select device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,int(dev)),"device properties");
        need(std::string(prop.gcnArchName).rfind("gfx906",0)==0,"gfx906 required");
        K::native_expert_set_mode(7,0);
        plan_oracle();reduction_oracle();
        for(int j=3;j<argc;j+=2){Bank bank(argv[j]);Frame frame(argv[j+1]);actual_oracle(bank,frame,out);}
        ck(cudaDeviceSynchronize(),"final sync");
        std::printf("{\"status\":\"PASS_COMPONENT\",\"plan_cases\":%zu,\"reduction_cases\":%zu,\"graph_replays\":%zu,\"checked_bytes\":%zu,\"actual_frames\":%d,\"cross_device_transport_tested\":false,\"runtime_state_qualified\":false,\"quality_qualified\":false}\n",plan_cases,reduction_cases,graph_cases,checked_bytes,(argc-3)/2);
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 2;}
}
