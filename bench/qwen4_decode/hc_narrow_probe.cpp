// Actual Qwen4 HC frames: full norm/down/up chains, exact outputs, changing
// payloads in retained graphs, and distinct matrix rotation. Never a TG benchmark.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/qwen4_hc_policy.hpp"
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
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace K=strata::kernels;
namespace {
constexpr int N=2048,H=4,D=N*H,L=256,TM=8;
constexpr size_t Guard=256;
constexpr uint8_t Poison=0xa7;
constexpr uint32_t PoisonWord=0xa7a7a7a7;
enum Part { R,BO,IP,AFTER,LO,RS,IO,MIX,NORM,PARTS };
constexpr int Width[PARTS]={D,N,H,D,L,H,H,N,D};
[[noreturn]] void fail(const std::string& message){throw std::runtime_error(message);}
void ck(cudaError_t e,const char* op){if(e!=cudaSuccess)fail(std::string(op)+": "+cudaGetErrorString(e));}
int number(const char* s,int low,int high){char* end=nullptr;long x=std::strtol(s,&end,10);if(!*s||!end||*end||x<low||x>high)fail("invalid integer");return int(x);}

struct Buffer {
    uint8_t* raw=nullptr;uint8_t* data=nullptr;size_t bytes=0;
    explicit Buffer(size_t n):bytes(n){ck(cudaMalloc((void**)&raw,n+2*Guard),"allocate guarded buffer");data=raw+Guard;ck(cudaMemset(raw,Poison,n+2*Guard),"initialize guarded buffer");}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){if(raw)(void)cudaFree(raw);}
    template<class T>T* as(){return reinterpret_cast<T*>(data);}
    void put(const void* src,size_t n){if(n!=bytes)fail("upload extent");ck(cudaMemcpy(data,src,n,cudaMemcpyHostToDevice),"upload payload");}
    std::vector<uint8_t> get()const{std::vector<uint8_t> v(bytes);ck(cudaMemcpy(v.data(),data,bytes,cudaMemcpyDeviceToHost),"read payload");return v;}
    std::vector<uint32_t> words()const{if(bytes%4)fail("word extent");std::vector<uint32_t> v(bytes/4);ck(cudaMemcpy(v.data(),data,bytes,cudaMemcpyDeviceToHost),"read words");return v;}
    void guard()const{
        std::array<uint8_t,Guard*2> v{};ck(cudaMemcpy(v.data(),raw,Guard,cudaMemcpyDeviceToHost),"read front canary");ck(cudaMemcpy(v.data()+Guard,data+bytes,Guard,cudaMemcpyDeviceToHost),"read back canary");
        if(std::any_of(v.begin(),v.end(),[](uint8_t b){return b!=Poison;}))fail("buffer canary changed");
    }
    void equals(const void* host,size_t n,const std::string& label)const{if(n!=bytes)fail(label+" extent");const auto v=get();if(std::memcmp(v.data(),host,n))fail(label+" immutable payload changed");guard();}
};

struct Frame {
    std::array<int64_t,18> h{};std::array<std::vector<uint32_t>,PARTS> values;
    std::vector<int32_t> tokens;std::string path;
    int t()const{return int(h[6]);}int layer()const{return int(h[4]);}int half()const{return int(h[5]);}
    explicit Frame(const std::string& name):path(name){
        std::ifstream in(path,std::ios::binary|std::ios::ate);if(!in)fail("frame not found: "+path);
        const size_t size=size_t(in.tellg());in.seekg(0);char magic[8];in.read(magic,8);in.read(reinterpret_cast<char*>(h.data()),sizeof h);
        if(!in||std::memcmp(magic,"Q4HCCAP1",8)||h[0]!=1||h[7]!=N||h[8]!=H||h[9]!=L||t()<1||t()>TM||h[17]<t()||h[17]>TM)fail("frame header/geometry");
        if(h[1]<0||h[1]>3||h[2]<0||h[2]>h[4]||h[4]>=h[3]||h[3]>40||half()<0||half()>1||h[10]<=0||h[11]<0||h[12]<=0||h[13]<=0||h[14]<0||h[14]>=(1<<t())||h[15]<0||h[15]>1||h[16]<0||uint64_t(h[16])>UINT32_MAX)fail("frame metadata");
        uint32_t epsword=uint32_t(h[16]);float eps;std::memcpy(&eps,&epsword,4);if(!std::isfinite(eps)||eps<=0)fail("frame epsilon");
        size_t expected=8+sizeof h+size_t(t())*4;
        for(int p=0;p<PARTS;++p)expected+=size_t(Width[p])*(p==NORM?1:t())*4;
        if(expected!=size)fail("frame exact extent");
        for(int p=0;p<PARTS;++p){auto& v=values[p];v.resize(size_t(Width[p])*(p==NORM?1:t()));in.read(reinterpret_cast<char*>(v.data()),v.size()*4);for(uint32_t x:v)if((x&0x7f800000u)==0x7f800000u)fail("nonfinite actual frame");}
        tokens.resize(t());in.read(reinterpret_cast<char*>(tokens.data()),tokens.size()*4);if(!in)fail("frame truncated");
    }
};
using Frames=std::vector<std::unique_ptr<Frame>>;
Frames load_list(const char* name){
    std::ifstream in(name);if(!in)fail("frame list not found");std::map<std::pair<int,int>,std::unique_ptr<Frame>> sorted;std::string s;
    while(std::getline(in,s)){if(s.empty()||s.size()>4096||s.find('\r')!=std::string::npos||!std::filesystem::path(s).is_absolute())fail("invalid frame list path");auto f=std::make_unique<Frame>(s);const auto key=std::make_pair(f->layer(),f->half());if(sorted.count(key))fail("duplicate HC layer/half");sorted.emplace(key,std::move(f));}
    if(sorted.empty()||sorted.size()>16)fail("bounded actual HC chain requires one to eight complete layers");
    Frames out;for(auto& [key,f]:sorted){if(!sorted.count({key.first,1-key.second}))fail("both actual HC halves required");out.push_back(std::move(f));}
    const auto& first=*out[0];for(const auto& f:out)if(f->t()!=first.t()||f->h[10]!=first.h[10]||f->h[11]!=first.h[11]||f->h[12]!=first.h[12]||f->tokens!=first.tokens)fail("HC frames do not describe one actual window");
    return out;
}

struct Tensor {int file=0,kind=0,k=0,m=0;uint64_t offset=0,bytes=0;};
class Pack {
    std::filesystem::path root_;std::map<std::string,Tensor> tensors_;
public:
    explicit Pack(const char* path):root_(path){
        std::ifstream index(root_/"index.txt");if(!index)fail("native pack index not found");std::string line;
        while(std::getline(index,line)){if(line.rfind("\xef\xbb\xbf",0)==0)line.erase(0,3);if(line.empty()||line[0]=='#')continue;std::istringstream s(line);std::vector<std::string> f;std::string v;while(s>>v)f.push_back(v);if(f.size()<9||f[0].find(".hc_")==std::string::npos)continue;
            Tensor t;try{t.file=std::stoi(f[1]);t.kind=std::stoi(f[2]);t.offset=std::stoull(f[3]);t.bytes=std::stoull(f[4]);t.k=std::stoi(f[7]);t.m=std::stoi(f[8]);}catch(...){fail("invalid HC native pack record");}if(!tensors_.emplace(f[0],t).second)fail("duplicate native HC tensor");
        }
    }
    std::vector<uint16_t> bf16(const Frame& f,const char* role,int k,int m){
        const std::string name="blk."+std::to_string(f.layer())+".hc_"+(f.half()?"ffn":"attn")+"_"+role+".weight";
        const auto at=tensors_.find(name);if(at==tensors_.end())fail("missing "+name);const auto& t=at->second;
        if((t.file!=0&&t.file!=3)||(t.kind!=1&&t.kind!=4)||t.k!=k||t.m!=m||t.bytes!=size_t(k)*m*(t.kind==1?4:2))fail("native BF16 HC tensor shape/type");
        std::ifstream input(root_/(t.file==0?"dense.bin":"extra.bin"),std::ios::binary|std::ios::ate);if(!input||t.offset>uint64_t(input.tellg())||t.bytes>uint64_t(input.tellg())-t.offset)fail("native HC tensor extent");input.seekg(t.offset);
        std::vector<uint16_t> out(size_t(k)*m);
        if(t.kind==4)input.read(reinterpret_cast<char*>(out.data()),out.size()*2);
        else{std::vector<uint32_t> raw(out.size());input.read(reinterpret_cast<char*>(raw.data()),raw.size()*4);for(size_t i=0;i<raw.size();++i){if(raw[i]&0xffff)fail("F32 HC tensor is not BF16 exact");out[i]=uint16_t(raw[i]>>16);}}
        if(!input)fail("native HC tensor short read");for(uint16_t x:out)if((x&0x7f80u)==0x7f80u)fail("nonfinite native HC tensor");
        std::printf("{\"kind\":\"weight\",\"name\":\"%s\",\"native_kind\":%d,\"file_id\":%d,\"offset\":%llu,\"source_bytes\":%llu,\"runtime_bf16_bytes\":%zu}\n",name.c_str(),t.kind,t.file,(unsigned long long)t.offset,(unsigned long long)t.bytes,out.size()*2);return out;
    }
};

struct Weights {
    std::vector<uint16_t> hd,hu,hi;std::vector<uint32_t> hn;
    Buffer down,up,inject,norm;
    Weights(Pack& pack,const Frame& f):hd(pack.bf16(f,"down",D,L)),hu(pack.bf16(f,"up",L,D)),hi(pack.bf16(f,"inject",D,H)),hn(f.values[NORM]),down(hd.size()*2),up(hu.size()*2),inject(hi.size()*2),norm(hn.size()*4){down.put(hd.data(),down.bytes);up.put(hu.data(),up.bytes);inject.put(hi.data(),inject.bytes);norm.put(hn.data(),norm.bytes);}
    void check()const{down.equals(hd.data(),hd.size()*2,"down weights");up.equals(hu.data(),hu.size()*2,"up weights");inject.equals(hi.data(),hi.size()*2,"inject weights");norm.equals(hn.data(),hn.size()*4,"norm weights");}
    size_t bytes()const{return down.bytes+up.bytes+inject.bytes+norm.bytes;}
};

size_t compared_words=0;
void compare(const std::vector<uint32_t>& actual,const std::vector<uint32_t>& expected,const std::string& label){
    if(actual.size()!=expected.size())fail(label+" comparison extent");
    for(size_t i=0;i<actual.size();++i)if(actual[i]!=expected[i]){char message[256];std::snprintf(message,sizeof message,"%s word=%zu got=%08x expected=%08x",label.c_str(),i,actual[i],expected[i]);fail(message);}
    compared_words+=actual.size();
}
std::vector<uint32_t> padded(const std::vector<uint32_t>& v,size_t words){if(v.size()>words)fail("padding extent");std::vector<uint32_t> p(words,PoisonWord);std::copy(v.begin(),v.end(),p.begin());return p;}

struct State {
    Weights& w;const Frame* frame=nullptr;
    Buffer original{TM*D*4},r{TM*D*4},bo{TM*N*4},ip{TM*H*4},lo{TM*L*4},rs{TM*H*4},io{TM*H*4},mixed{TM*N*4},xn{TM*D*4};
    Buffer& sync;
    State(Weights& weights,Buffer& sync_words):w(weights),sync(sync_words){}
    void upload(const Frame& f){
        if(f.values[NORM]!=w.hn)fail("actual frame changed norm weights");frame=&f;
        const auto rr=padded(f.values[R],TM*D),bb=padded(f.values[BO],TM*N),ii=padded(f.values[IP],TM*H);
        original.put(rr.data(),original.bytes);bo.put(bb.data(),bo.bytes);ip.put(ii.data(),ip.bytes);
    }
    void reset(cudaStream_t stream){
        ck(cudaMemcpyAsync(r.data,original.data,r.bytes,cudaMemcpyDeviceToDevice,stream),"restore inplace R outside timing");
        for(auto* b:{&lo,&rs,&io,&mixed,&xn})ck(cudaMemsetAsync(b->data,Poison,b->bytes,stream),"poison output outside timing");
    }
    void launch(int t,int variant,cudaStream_t stream){
        std::array<K::FusedGrArgs,TM> args;uint32_t epsword=uint32_t(frame->h[16]);float eps;std::memcpy(&eps,&epsword,4);
        for(int row=0;row<t;++row){auto& a=args[row];a.R=r.as<float>()+size_t(row)*D;a.R_out=r.as<float>()+size_t(row)*D;a.apply=(frame->h[14]>>row)&1;a.bo_prev=bo.as<float>()+size_t(row)*N;a.inj_prev=ip.as<float>()+size_t(row)*H;a.w_norm=w.norm.as<float>();a.w_down=w.down.as<uint16_t>();a.w_up=w.up.as<uint16_t>();a.w_inject=frame->h[15]?w.inject.as<uint16_t>():nullptr;a.eps=eps;a.lo=lo.as<float>()+size_t(row)*L;a.rs=rs.as<float>()+size_t(row)*H;a.inject_out=io.as<float>()+size_t(row)*H;a.mixed=mixed.as<float>()+size_t(row)*N;}
        const int selected=variant==9?K::qwen4_hc_direct_variant(t):
            ((variant==10&&t<=4)||(variant==11&&t>=5)?0:variant);
        if(!selected)(void)K::fused_gr_read_multi(args.data(),t,xn.as<float>(),stream,nullptr,0,sync.as<unsigned>());
        else if(selected==11){if(!K::fused_gr_qwen4_narrow_with_sync(args.data(),t,xn.as<float>(),selected,stream,sync.as<unsigned>()))fail("norm/down plus row-up candidate rejected actual frame");}
        else if(!K::fused_gr_qwen4_narrow(args.data(),t,xn.as<float>(),selected,stream))fail("narrow HC candidate rejected actual frame");
        ck(cudaGetLastError(),"launch HC chain");
    }
    std::vector<uint32_t> verify(int t,const std::vector<uint32_t>* expected_xn){
        const auto& f=*frame;const std::string tag="l"+std::to_string(f.layer())+"h"+std::to_string(f.half());
        auto expect_r=padded(f.values[R],TM*D);std::copy_n(f.values[AFTER].begin(),size_t(t)*D,expect_r.begin());compare(r.words(),expect_r,tag+" inplace R");
        const std::array<std::pair<Buffer*,Part>,4> outputs={{{&lo,LO},{&rs,RS},{&io,IO},{&mixed,MIX}}};
        for(const auto& [b,p]:outputs){std::vector<uint32_t> expected(b->bytes/4,PoisonWord);if(p!=IO||f.h[15])std::copy_n(f.values[p].begin(),size_t(t)*Width[p],expected.begin());compare(b->words(),expected,tag+" output"+std::to_string(p));}
        auto normalized=xn.words();for(size_t i=0;i<normalized.size();++i){if(i>=size_t(t)*D){if(normalized[i]!=PoisonWord)fail("HC xn inactive row overwritten");}else if((normalized[i]&0x7f800000u)==0x7f800000u)fail("HC xn nonfinite");}
        if(expected_xn)compare(normalized,*expected_xn,tag+" exact normalized scratch");
        const auto rr=padded(f.values[R],TM*D),bb=padded(f.values[BO],TM*N),ii=padded(f.values[IP],TM*H);
        compare(original.words(),rr,tag+" original R immutable");compare(bo.words(),bb,tag+" block output immutable");compare(ip.words(),ii,tag+" pending inject immutable");
        compare(sync.words(),std::vector<uint32_t>(K::kFusedGrSyncWords,0),tag+" sync recycled");
        for(auto* b:{&original,&r,&bo,&ip,&lo,&rs,&io,&mixed,&xn,&sync})b->guard();return normalized;
    }
};

struct Chain {
    int t,variant;cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;cudaEvent_t begin=nullptr,end=nullptr;
    Buffer sync{K::kFusedGrSyncWords*4};
    std::vector<std::unique_ptr<State>> states;
    Chain(int width,int mode,const Frames& frames,std::vector<std::unique_ptr<Weights>>& weights):t(width),variant(mode){
        ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create HC stream");ck(cudaEventCreate(&begin),"create timing begin");ck(cudaEventCreate(&end),"create timing end");
        ck(cudaMemset(sync.data,0,sync.bytes),"zero shared HC sync once");
        for(size_t i=0;i<frames.size();++i){states.push_back(std::make_unique<State>(*weights[i],sync));states.back()->upload(*frames[i]);}
    }
    ~Chain(){if(stream)(void)cudaStreamSynchronize(stream);if(exec)(void)cudaGraphExecDestroy(exec);if(graph)(void)cudaGraphDestroy(graph);if(begin)(void)cudaEventDestroy(begin);if(end)(void)cudaEventDestroy(end);if(stream)(void)cudaStreamDestroy(stream);}
    void reset(){for(auto& s:states)s->reset(stream);}
    void upload(const Frames& frames){ck(cudaStreamSynchronize(stream),"join before changing payload");for(size_t i=0;i<frames.size();++i)states[i]->upload(*frames[i]);}
    void eager(){reset();for(auto& s:states)s->launch(t,variant,stream);ck(cudaStreamSynchronize(stream),"complete eager HC chain");}
    void capture(){
        ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin full HC chain graph");for(auto& s:states)s->launch(t,variant,stream);ck(cudaStreamEndCapture(stream,&graph),"end full HC chain graph");
        ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate HC chain");ck(cudaGraphUpload(exec,stream),"upload HC chain");ck(cudaStreamSynchronize(stream),"complete HC graph upload");size_t nodes=0;ck(cudaGraphGetNodes(graph,nullptr,&nodes),"count HC graph nodes");
        std::printf("{\"kind\":\"graph\",\"T\":%d,\"variant\":%d,\"actual_HC_reads\":%zu,\"nodes\":%zu,\"inplace_R\":true}\n",t,variant,states.size(),nodes);
    }
    double replay(){reset();ck(cudaEventRecord(begin,stream),"HC begin");ck(cudaGraphLaunch(exec,stream),"replay HC chain");ck(cudaEventRecord(end,stream),"HC end");ck(cudaEventSynchronize(end),"complete HC replay");float ms=0;ck(cudaEventElapsedTime(&ms,begin,end),"HC elapsed");return double(ms)*1000;}
    std::vector<std::vector<uint32_t>> verify(const std::vector<std::vector<uint32_t>>* reference=nullptr){
        std::vector<std::vector<uint32_t>> out;for(size_t i=0;i<states.size();++i)out.push_back(states[i]->verify(t,reference?&(*reference)[i]:nullptr));
        std::printf("{\"kind\":\"parity\",\"T\":%d,\"variant\":%d,\"window\":%lld,\"position\":%lld,\"actual_output_exact\":true,\"scratch_reference_exact\":%s,\"guards\":true,\"sync_recycled\":true}\n",t,variant,(long long)states[0]->frame->h[10],(long long)states[0]->frame->h[11],reference?"true":"false");return out;
    }
};
double median(std::vector<double> x){std::sort(x.begin(),x.end());return (x[(x.size()-1)/2]+x[x.size()/2])/2;}
}

int main(int argc,char** argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    try{
        if(argc!=6&&argc!=7){std::fprintf(stderr,"usage: hc_narrow_probe PACK FIRST_LIST SECOND_LIST DEVICE REPEATS [VARIANTS_CSV]\n");return 2;}
        const int device=number(argv[4],0,3),repeats=number(argv[5],1,100);
        std::vector<int> variants;std::istringstream selection(argc==7?argv[6]:"1,2");std::string selected;
        while(std::getline(selection,selected,',')){const int v=number(selected.c_str(),1,11);if(std::find(variants.begin(),variants.end(),v)!=variants.end())fail("duplicate HC variant");variants.push_back(v);}
        if(variants.empty()||(argc==7&&std::string(argv[6]).back()==','))fail("empty HC variant selection");
        for(const char* key:{"STRATA_GR_V3","STRATA_GR_SPLIT","STRATA_Q4_HC_CHUNK4","STRATA_Q4_HC_DIRECT","STRATA_HC_PERSIST","STRATA_HC_Q8","STRATA_QFUSE"}){const char* v=std::getenv(key);if(v&&std::strcmp(v,"0"))fail(std::string("unqualified baseline override ")+key);}
        const auto first=load_list(argv[2]),second=load_list(argv[3]);if(first.size()!=second.size()||first[0]->t()!=TM||second[0]->t()!=TM||first[0]->h[10]==second[0]->h[10]||first[0]->h[11]==second[0]->h[11])fail("two distinct actual T8 windows required");
        bool first_row_input_changed=false,first_row_output_changed=false;
        for(size_t i=0;i<first.size();++i){const auto& a=*first[i];const auto& b=*second[i];if(a.layer()!=b.layer()||a.half()!=b.half()||a.h[14]!=b.h[14]||a.h[15]!=b.h[15]||a.h[16]!=b.h[16]||a.values[NORM]!=b.values[NORM])fail("actual window changed graph-bound arguments/weights");
            for(int p:{R,BO,IP})if(!std::equal(a.values[p].begin(),a.values[p].begin()+Width[p],b.values[p].begin()))first_row_input_changed=true;
            if(!std::equal(a.values[MIX].begin(),a.values[MIX].begin()+N,b.values[MIX].begin()))first_row_output_changed=true;
        }
        if(!first_row_input_changed||!first_row_output_changed)fail("actual first-row inputs and output must change for prefix replay proof");
        ck(cudaSetDevice(device),"select HC device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"HC device properties");if(std::string(prop.gcnArchName).rfind("gfx906",0)||prop.warpSize!=64)fail("gfx906 wave64 required");
        K::fused_gr_check();K::fused_gr_set_fast(1);ck(cudaGetLastError(),"checked HC baseline");
        Pack pack(argv[1]);std::vector<std::unique_ptr<Weights>> weights;size_t weight_bytes=0;for(const auto& f:first){weights.push_back(std::make_unique<Weights>(pack,*f));weight_bytes+=weights.back()->bytes();}
        std::printf("{\"kind\":\"scope\",\"device\":%d,\"captured_T\":8,\"prefix_widths\":[1,2,3,4,5,6,7],\"actual_HC_reads\":%zu,\"distinct_weight_bytes\":%zu,\"checked_baseline_variant\":%d,\"timing\":\"full norm/down/up graph; reset outside events\",\"TG_claim\":false}\n",device,first.size(),weight_bytes,K::fused_gr_variant());
        for(int t=1;t<=TM;++t){
            Chain reference(t,0,first,weights);reference.eager();const auto eager_a=reference.verify();reference.capture();(void)reference.replay();(void)reference.verify(&eager_a);
            for(int variant:variants){
                Chain candidate(t,variant,first,weights);candidate.eager();(void)candidate.verify(&eager_a);candidate.capture();(void)candidate.replay();(void)candidate.verify(&eager_a);
                reference.upload(second);candidate.upload(second);(void)reference.replay();const auto expected_b=reference.verify();(void)candidate.replay();(void)candidate.verify(&expected_b);
                reference.upload(first);candidate.upload(first);(void)reference.replay();(void)reference.verify(&eager_a);(void)candidate.replay();(void)candidate.verify(&eager_a);
                std::printf("{\"kind\":\"actual_epoch_transition\",\"T\":%d,\"variant\":%d,\"status\":\"PASS\",\"A_B_A\":true,\"same_graphs_allocations\":true}\n",t,variant);
                for(int warm=0;warm<3;++warm){(void)reference.replay();(void)candidate.replay();}
                std::array<std::vector<double>,2> medians;
                for(int round=0;round<4;++round){const bool candidate_first=round==1||round==2;for(int arm=0;arm<2;++arm){const bool use_candidate=(arm==0)==candidate_first;auto& chain=use_candidate?candidate:reference;std::vector<double> times;for(int r=0;r<repeats;++r)times.push_back(chain.replay());const double us=median(times);medians[use_candidate].push_back(us);
                    std::printf("{\"kind\":\"timing\",\"T\":%d,\"candidate_variant\":%d,\"arm\":\"%s\",\"round\":%d,\"first\":%s,\"repeats\":%d,\"full_chain_median_us\":%.6f,\"per_HC_read_us\":%.6f,\"min_us\":%.6f,\"max_us\":%.6f}\n",t,variant,use_candidate?"candidate":"reference",round,arm==0?"true":"false",repeats,us,us/first.size(),*std::min_element(times.begin(),times.end()),*std::max_element(times.begin(),times.end()));
                }}
                (void)reference.verify(&eager_a);(void)candidate.verify(&eager_a);const double a=median(medians[0]),b=median(medians[1]);
                std::printf("{\"kind\":\"summary\",\"T\":%d,\"variant\":%d,\"reference_chain_us\":%.6f,\"candidate_chain_us\":%.6f,\"saved_chain_us\":%.6f,\"ratio\":%.6f}\n",t,variant,a,b,a-b,a/b);
            }
        }
        for(const auto& w:weights)w->check();
        std::printf("{\"kind\":\"closure\",\"status\":\"PASS\",\"compared_words\":%zu,\"actual_captured_outputs\":true,\"inplace_and_guards\":true,\"changed_actual_graph_inputs\":true,\"weights_immutable\":true,\"prefix_widths_are_actual_width_trajectories\":false}\n",compared_words);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"hc_narrow_probe: %s\n",e.what());return 1;}
}
