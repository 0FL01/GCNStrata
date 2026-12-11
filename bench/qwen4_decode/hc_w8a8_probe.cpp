// Model-backed HC W8A8 component: own row arithmetic and complete HC latency.
// Uses retained Q4HCCAP1 frames and original native-pack weights. Never TG.
// Frame/pack/guard readers derive from the retained HC narrow component probe.
#include "strata/kernels/fused_gr.hpp"
#include "strata/core/qwen4_hc_w8a8_policy.hpp"
#include "strata/kernels/qwen4_hc_w8a8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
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

// Component-only entry point: production callers retain the ordinary Rows2 API.
namespace strata::kernels {
bool qwen4_hc_w8a8_read_multi_rows4_probe(const FusedGrArgs*,int,void*,std::size_t,void*);
}
namespace K=strata::kernels;
namespace W8=strata::core::qwen4_hc_w8a8;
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
    std::vector<uint32_t> norm(const Frame& f) {
        const std::string name="blk."+std::to_string(f.layer())+".hc_"+(f.half()?"ffn":"attn")+"_norm.weight";
        const auto at=tensors_.find(name);if(at==tensors_.end())fail("missing "+name);const auto& t=at->second;
        if((t.file!=0&&t.file!=3)||t.kind!=2||t.k!=D||std::max(1,t.m)!=1||t.bytes!=D*4)fail("native norm shape/type");
        std::ifstream input(root_/(t.file==0?"dense.bin":"extra.bin"),std::ios::binary|std::ios::ate);
        if(!input||t.offset>uint64_t(input.tellg())||t.bytes>uint64_t(input.tellg())-t.offset)fail("native norm extent");
        input.seekg(t.offset);std::vector<uint32_t> out(D);input.read(reinterpret_cast<char*>(out.data()),D*4);
        if(!input||out!=f.values[NORM])fail("captured norm does not match model pack");return out;
    }
};


struct HostWeights {
    std::array<std::vector<uint16_t>,3> bf;
    std::array<std::vector<uint8_t>,3> q;
    std::vector<uint32_t> norm;
    HostWeights(Pack& pack,const Frame& f):bf{pack.bf16(f,"down",D,L),pack.bf16(f,"up",L,D),pack.bf16(f,"inject",D,H)},norm(pack.norm(f)) {
        const int k[]={D,L,D},m[]={L,D,H};
        for(int i=0;i<3;++i){W8::PackReport report;std::string error;if(!W8::pack(bf[i].data(),bf[i].size(),k[i],m[i],q[i],report,error))fail(error);}
    }
};
struct Weights {
    const HostWeights& host;
    std::array<std::unique_ptr<Buffer>,3> original,quantized;
    Buffer norm;
    explicit Weights(const HostWeights& h):host(h),norm(h.norm.size()*4) {
        norm.put(h.norm.data(),norm.bytes);
        for(int i=0;i<3;++i){original[i]=std::make_unique<Buffer>(h.bf[i].size()*2);original[i]->put(h.bf[i].data(),original[i]->bytes);
            quantized[i]=std::make_unique<Buffer>(h.q[i].size());quantized[i]->put(h.q[i].data(),quantized[i]->bytes);}
    }
    void bind(K::FusedGrArgs& a,bool w8){a.w_norm=norm.as<float>();auto& bank=w8?quantized:original;
        a.w_down=bank[0]->as<uint16_t>();a.w_up=bank[1]->as<uint16_t>();a.w_inject=bank[2]->as<uint16_t>();}
    void check()const{norm.equals(host.norm.data(),norm.bytes,"norm");for(int i=0;i<3;++i){original[i]->equals(host.bf[i].data(),original[i]->bytes,"original HC");quantized[i]->equals(host.q[i].data(),quantized[i]->bytes,"W8 HC");}}
};
enum Mode {Baseline,Multi,Rows4,Scalar,Batch};
constexpr int OutCount=5,OutWidth[OutCount]={D,L,H,H,N};
using Snapshot=std::array<std::vector<uint32_t>,OutCount>;
using Snapshots=std::vector<Snapshot>;
size_t compared_words=0;
void exact(const std::vector<uint32_t>& a,const std::vector<uint32_t>& b,const char* label){
    if(a.size()!=b.size())fail(std::string(label)+" extent");
    for(size_t i=0;i<a.size();++i)if(a[i]!=b[i])fail(std::string(label)+" mismatch at word "+std::to_string(i));
    compared_words+=a.size();
}
void compare(const Snapshots& actual,const Snapshots& canonical,int rows){
    if(actual.size()!=canonical.size())fail("snapshot inventory");
    for(size_t f=0;f<actual.size();++f)for(int p=0;p<OutCount;++p){const int width=OutWidth[p];
        if(canonical[f][p].size()!=size_t(TM)*width)fail("canonical T8 extent");std::vector<uint32_t> expected(size_t(rows)*width);
        for(int r=0;r<rows;++r)std::copy_n(canonical[f][p].data()+size_t(r%TM)*width,width,expected.data()+size_t(r)*width);
        exact(actual[f][p],expected,"own HC row arithmetic");}
}
struct State {
    Weights& weights;const Frame* frame=nullptr;int rows,cap;Mode mode;int q8mode;
    Buffer source,r,bo,ip,lo,rs,io,mixed,scratch,bf,fp,q8,qref,sync,qcnt;
    std::array<std::vector<uint32_t>,3> inputs;
    static constexpr int QBytes=(N/32)*36,QStride=QBytes+32;
    State(Weights& w,int count,Mode kind,int consumer):weights(w),rows(count),cap(std::max(TM,count+1)),mode(kind),q8mode(consumer),
        source(size_t(cap)*D*4),r(source.bytes),bo(size_t(cap)*N*4),ip(size_t(cap)*H*4),lo(size_t(cap)*L*4),
        rs(size_t(cap)*H*4),io(rs.bytes),mixed(size_t(cap)*N*4),scratch(size_t(cap)*D*4),bf(size_t(cap)*N*2),fp(bf.bytes),
        q8(size_t(cap)*QStride),qref(size_t(cap)*QBytes),sync(K::kFusedGrSyncWords*4),qcnt((N/32)*4){
        if((mode!=Batch&&rows>TM)||rows<1||rows>4096||(mode==Batch&&q8mode))fail("bounded HC probe shape");
        ck(cudaMemset(sync.data,0,sync.bytes),"initialize HC sync");ck(cudaMemset(qcnt.data,0,qcnt.bytes),"initialize Q8 counters");
    }
    void upload(const Frame& f,const Snapshot* materialized=nullptr){
        if(f.values[NORM]!=weights.host.norm||f.t()!=TM||!f.h[15])fail("HC fixture bank mismatch");frame=&f;
        const int widths[]={D,N,H};const Part parts[]={R,BO,IP};
        for(int p=0;p<3;++p){const auto& values=p==0&&materialized?(*materialized)[0]:f.values[parts[p]];
            if(values.size()!=size_t(TM)*widths[p])fail("actual source extent");inputs[p].resize(size_t(cap)*widths[p]);
            for(int row=0;row<cap;++row)std::copy_n(values.data()+size_t(row%TM)*widths[p],widths[p],inputs[p].data()+size_t(row)*widths[p]);}
        source.put(inputs[0].data(),source.bytes);bo.put(inputs[1].data(),bo.bytes);ip.put(inputs[2].data(),ip.bytes);
    }
    void reset(cudaStream_t stream){ck(cudaMemcpyAsync(r.data,source.data,r.bytes,cudaMemcpyDeviceToDevice,stream),"restore input outside events");
        for(auto* b:{&lo,&rs,&io,&mixed,&scratch,&bf,&fp,&q8,&qref})ck(cudaMemsetAsync(b->data,Poison,b->bytes,stream),"poison outputs outside events");}
    void launch(cudaStream_t stream){
        std::array<K::FusedGrArgs,TM> a{};uint32_t bits=uint32_t(frame->h[16]);float eps;std::memcpy(&eps,&bits,4);
        for(int row=0;row<std::min(rows,TM);++row){auto& x=a[row];x.R=r.as<float>()+size_t(row)*D;x.R_out=r.as<float>()+size_t(row)*D;
            x.apply=mode!=Batch&&((frame->h[14]>>row)&1);x.bo_prev=bo.as<float>()+size_t(row)*N;x.inj_prev=ip.as<float>()+size_t(row)*H;
            weights.bind(x,mode!=Baseline);x.eps=eps;x.lo=lo.as<float>()+size_t(row)*L;x.rs=rs.as<float>()+size_t(row)*H;
            x.inject_out=io.as<float>()+size_t(row)*H;x.mixed=mixed.as<float>()+size_t(row)*N;
            if(q8mode){x.q8_mixed=q8.data+size_t(row)*(q8mode==2?QStride:QBytes);x.q8_cnt=qcnt.as<unsigned>();}}
        if(mode==Baseline)(void)K::fused_gr_read_multi(a.data(),rows,scratch.as<float>(),stream,nullptr,0,sync.as<unsigned>());
        else if(mode==Multi)(void)K::qwen4_hc_w8a8_read_multi(a.data(),rows,scratch.data,scratch.bytes,stream);
        else if(mode==Rows4)(void)K::qwen4_hc_w8a8_read_multi_rows4_probe(a.data(),rows,scratch.data,scratch.bytes,stream);
        else if(mode==Scalar)for(int row=0;row<rows;++row)(void)K::qwen4_hc_w8a8_read_multi(&a[row],1,
            scratch.data+size_t(row)*K::hc_w8a8::ScratchRow,K::hc_w8a8::ScratchRow,stream);
        else K::qwen4_hc_w8a8_read_batch(a[0],rows,bf.as<uint16_t>(),fp.as<uint16_t>(),scratch.data,scratch.bytes,stream);
        ck(cudaGetLastError(),"complete HC launch");
    }
    Snapshot check(cudaStream_t stream){
        Snapshot result;Buffer* outputs[]={&r,&lo,&rs,&io,&mixed};
        for(int p=0;p<OutCount;++p){auto values=outputs[p]->words();const size_t count=size_t(rows)*OutWidth[p];
            for(size_t i=0;i<count;++i)if((values[i]&0x7f800000u)==0x7f800000u||values[i]==PoisonWord)fail("nonfinite or unwritten HC output");
            for(size_t i=count;i<values.size();++i)if(values[i]!=(p==0?inputs[0][i]:PoisonWord))fail("HC inactive row overwritten");
            result[p].assign(values.begin(),values.begin()+count);}
        source.equals(inputs[0].data(),source.bytes,"input seed");bo.equals(inputs[1].data(),bo.bytes,"pending block");ip.equals(inputs[2].data(),ip.bytes,"pending injection");
        const size_t used=mode==Baseline?size_t(rows)*D*4:size_t(rows)*K::hc_w8a8::ScratchRow;
        const auto temporary=scratch.get();if(std::any_of(temporary.begin()+used,temporary.end(),[](uint8_t b){return b!=Poison;}))fail("scratch exceeds active rows");
        if(mode==Batch){const auto bi=bf.get(),fi=fp.get();for(size_t i=0;i<size_t(rows)*N;++i){float x;std::memcpy(&x,&result[4][i],4);const uint16_t b=K::bf16_from_f32(x),f=K::f16_from_f32(x);
            uint16_t bg,fg;std::memcpy(&bg,bi.data()+i*2,2);std::memcpy(&fg,fi.data()+i*2,2);if(bg!=b||fg!=f)fail("prefill consumer image mismatch");}
            for(const auto* values:{&bi,&fi})if(std::any_of(values->begin()+size_t(rows)*N*2,values->end(),[](uint8_t b){return b!=Poison;}))fail("prefill image inactive row");}
        if(q8mode){K::native_quantize_q8_1(mixed.as<float>(),qref.data,N,rows,stream);ck(cudaStreamSynchronize(stream),"reference consumer image completion");
            const auto actual=q8.get(),expected=qref.get();const int stride=q8mode==2?QStride:QBytes;
            for(int row=0;row<rows;++row){if(std::memcmp(actual.data()+size_t(row)*stride,expected.data()+size_t(row)*QBytes,QBytes))fail("native Q8_1 consumer mismatch");
                if(q8mode==2)for(int j=QBytes;j<QStride;++j)if(actual[size_t(row)*stride+j]!=Poison)fail("disjoint Q8_1 row padding");}
            if(std::any_of(actual.begin()+size_t(rows)*stride,actual.end(),[](uint8_t b){return b!=Poison;}))fail("native Q8_1 inactive row");}
        for(const auto* b:{&sync,&qcnt})for(auto v:b->words())if(v)fail("HC rendezvous counters not recycled");
        for(const auto* b:{&source,&r,&bo,&ip,&lo,&rs,&io,&mixed,&scratch,&bf,&fp,&q8,&qref,&sync,&qcnt})b->guard();return result;
    }
};
struct Chain {
    int rows;Mode mode;cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;cudaEvent_t begin=nullptr,end=nullptr;
    std::vector<std::unique_ptr<State>> states;
    Chain(int n,Mode kind,const Frames& frames,std::vector<std::unique_ptr<Weights>>& weights,const Snapshots* materialized=nullptr,int q8=0):rows(n),mode(kind){
        ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"HC stream");ck(cudaEventCreate(&begin),"HC begin event");ck(cudaEventCreate(&end),"HC end event");
        for(size_t i=0;i<frames.size();++i){states.push_back(std::make_unique<State>(*weights[i],n,kind,q8));states.back()->upload(*frames[i],materialized?&(*materialized)[i]:nullptr);}
        ck(cudaDeviceSynchronize(),"initial upload handoff");
    }
    ~Chain(){if(stream)(void)cudaStreamSynchronize(stream);if(exec)(void)cudaGraphExecDestroy(exec);if(graph)(void)cudaGraphDestroy(graph);if(begin)(void)cudaEventDestroy(begin);if(end)(void)cudaEventDestroy(end);if(stream)(void)cudaStreamDestroy(stream);}
    void upload(const Frames& frames,const Snapshots* materialized=nullptr){ck(cudaStreamSynchronize(stream),"join changed input");for(size_t i=0;i<frames.size();++i)states[i]->upload(*frames[i],materialized?&(*materialized)[i]:nullptr);ck(cudaDeviceSynchronize(),"changed upload handoff");}
    void reset(){for(auto& s:states)s->reset(stream);}
    Snapshots check(){ck(cudaStreamSynchronize(stream),"read completed HC");Snapshots out;for(auto& s:states)out.push_back(s->check(stream));return out;}
    Snapshots eager(){reset();for(auto& s:states)s->launch(stream);return check();}
    void capture(){ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"capture HC chain");for(auto& s:states)s->launch(stream);ck(cudaStreamEndCapture(stream,&graph),"finish HC capture");ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate HC");ck(cudaGraphUpload(exec,stream),"upload HC graph");ck(cudaStreamSynchronize(stream),"graph ready");}
    double replay(){reset();ck(cudaEventRecord(begin,stream),"HC begin");ck(cudaGraphLaunch(exec,stream),"HC replay");ck(cudaEventRecord(end,stream),"HC end");ck(cudaEventSynchronize(end),"HC completion");float ms=0;ck(cudaEventElapsedTime(&ms,begin,end),"HC elapsed");return double(ms)*1000;}
};
double median(std::vector<double> x){std::sort(x.begin(),x.end());return (x[(x.size()-1)/2]+x[x.size()/2])/2;}
void own_replay(Chain& chain,const Frames& a,const Frames& b,const Snapshots& ca,const Snapshots& cb,bool batch=false){
    compare(chain.eager(),ca,chain.rows);chain.capture();(void)chain.replay();compare(chain.check(),ca,chain.rows);
    chain.upload(b,batch?&cb:nullptr);(void)chain.replay();compare(chain.check(),cb,chain.rows);
    chain.upload(a,batch?&ca:nullptr);(void)chain.replay();compare(chain.check(),ca,chain.rows);
}
}
int main(int argc,char** argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    try{
        const bool rows4=argc>1&&!std::strcmp(argv[argc-1],"--rows4");if(rows4)--argc;
        if(argc!=4&&argc!=6&&argc!=7){std::fprintf(stderr,"usage: hc_w8a8_probe PACK FIRST_LIST SECOND_LIST [DEVICE REPEATS [BULK_ROWS=512]] [--rows4]\nWithout DEVICE/REPEATS: CPU input inspection only. --rows4 compares Rows2 with component-only Rows4 at n3/4 and skips unchanged bulk timings. GPU execution requires an owned window.\n");return 2;}
        const auto a=load_list(argv[2]),b=load_list(argv[3]);if(a.size()!=b.size()||a[0]->t()!=TM||b[0]->t()!=TM||a[0]->h[10]==b[0]->h[10]||a[0]->h[11]==b[0]->h[11])fail("two distinct actual T8 windows required");
        bool changed=false;for(size_t i=0;i<a.size();++i){const auto& x=*a[i];const auto& y=*b[i];
            if(x.layer()!=y.layer()||x.half()!=y.half()||x.h[14]!=y.h[14]||x.h[15]!=1||y.h[15]!=1||x.h[16]!=y.h[16]||x.values[NORM]!=y.values[NORM])fail("changed graph-bound HC metadata");
            for(int p:{R,BO,IP})changed|=!std::equal(x.values[p].begin(),x.values[p].begin()+Width[p],y.values[p].begin());}
        if(!changed)fail("first-row actual inputs must change");
        Pack pack(argv[1]);std::vector<HostWeights> host;host.reserve(a.size());for(const auto& f:a)host.emplace_back(pack,*f);
        std::printf("{\"kind\":\"scope\",\"math\":\"%s\",\"actual_reads\":%zu,\"actual_captured_T\":8,\"narrow_widths_are_prefixes\":true,\"bulk_is_cyclic_actual_row_replay\":true,\"historical_output_bitwise_oracle\":false,\"TG_claim\":false}\n",W8::kMathIdentity,a.size());
        if(rows4)std::printf("{\"kind\":\"rows4_component\",\"runtime_default_rows\":2,\"candidate_widths\":[3,4],\"other_widths_dispatch_unchanged\":true,\"prefill_dispatch_unchanged\":true,\"bulk_timings_skipped\":true}\n");
        if(argc==4){std::printf("{\"kind\":\"closure\",\"status\":\"PASS_CPU_INPUTS\",\"gpu_execution\":false}\n");return 0;}
        const int device=number(argv[4],0,3),repeats=number(argv[5],1,100),bulk=argc==7?number(argv[6],8,4096):512;
        ck(cudaSetDevice(device),"select owned component device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"component device");if(std::string(prop.gcnArchName).rfind("gfx906",0)||prop.warpSize!=64)fail("gfx906 wave64 required");
        if(!rows4){K::fused_gr_check();K::fused_gr_set_fast(1);}
        std::vector<std::unique_ptr<Weights>> weights;for(const auto& h:host)weights.push_back(std::make_unique<Weights>(h));
        Chain canonical(TM,Multi,a,weights);const auto ca=canonical.eager();canonical.capture();(void)canonical.replay();compare(canonical.check(),ca,TM);
        canonical.upload(b);const auto cb=canonical.eager();(void)canonical.replay();compare(canonical.check(),cb,TM);bool changed_mixed=false;
        for(size_t i=0;i<ca.size();++i)changed_mixed|=!std::equal(ca[i][4].begin(),ca[i][4].begin()+N,cb[i][4].begin());if(!changed_mixed)fail("new HC mixed output did not respond to changed actual inputs");
        const Mode candidate_mode=rows4?Rows4:Multi;
        const char* baseline_name=rows4?"W8A8-Rows2":"ordinary";
        const char* candidate_name=rows4?"W8A8-Rows4-n3n4":"W8A8";
        const std::vector<int> widths=rows4?std::vector<int>{1,2,3,4,5,6,7,8}:std::vector<int>{1,2,3,7,8};
        for(int t:widths){
            Chain candidate(t,candidate_mode,a,weights);own_replay(candidate,a,b,ca,cb);
            Chain scalar(t,Scalar,a,weights);own_replay(scalar,a,b,ca,cb);
            for(int q8mode:{1,2}){Chain consumer(t,candidate_mode,a,weights,nullptr,q8mode);own_replay(consumer,a,b,ca,cb);}
            Chain batch(t,Batch,a,weights,&ca);own_replay(batch,a,b,ca,cb,true);
            Chain baseline(t,rows4?Multi:Baseline,a,weights);const auto baseline_a=baseline.eager();if(rows4)compare(baseline_a,ca,t);
            baseline.capture();(void)baseline.replay();if(baseline.check()!=baseline_a)fail("baseline HC own replay");
            for(int warm=0;warm<3;++warm){(void)baseline.replay();(void)candidate.replay();}
            std::array<std::vector<double>,2> rounds;
            for(int round=0;round<4;++round)for(int slot=0;slot<2;++slot){const bool w8=(slot==0)==(round==1||round==2);auto& chain=w8?candidate:baseline;std::vector<double> times;
                for(int rep=0;rep<repeats;++rep)times.push_back(chain.replay());const double us=median(times);rounds[w8].push_back(us);
                std::printf("{\"kind\":\"timing\",\"T\":%d,\"arm\":\"%s\",\"round\":%d,\"complete_chain_us\":%.6f,\"per_HC_read_us\":%.6f,\"q8_consumer_in_timing\":false,\"reset_outside_events\":true}\n",t,w8?candidate_name:baseline_name,round,us,us/a.size());}
            compare(candidate.check(),ca,t);if(baseline.check()!=baseline_a)fail("baseline HC timing changed output");
            if(rows4)std::printf("{\"kind\":\"rows4_summary\",\"T\":%d,\"rows2_us\":%.6f,\"rows4_candidate_us\":%.6f,\"ratio\":%.6f,\"selective_rows4\":%s,\"own_scalar_multi_prefill_and_consumers\":\"PASS\"}\n",t,median(rounds[0]),median(rounds[1]),median(rounds[0])/median(rounds[1]),(t==3||t==4)?"true":"false");
            else std::printf("{\"kind\":\"summary\",\"T\":%d,\"ordinary_us\":%.6f,\"w8a8_us\":%.6f,\"ratio\":%.6f,\"own_scalar_multi_prefill_and_consumers\":\"PASS\"}\n",t,median(rounds[0]),median(rounds[1]),median(rounds[0])/median(rounds[1]));
        }
        std::vector<int> bulk_rows;if(!rows4){bulk_rows={17};if(bulk!=17)bulk_rows.push_back(bulk);}
        for(int t:bulk_rows){Chain batch(t,Batch,a,weights,&ca);own_replay(batch,a,b,ca,cb,true);std::vector<double> times;for(int warm=0;warm<3;++warm)(void)batch.replay();for(int rep=0;rep<repeats;++rep)times.push_back(batch.replay());compare(batch.check(),ca,t);
            std::printf("{\"kind\":\"prefill_component\",\"T\":%d,\"w8a8_complete_chain_us\":%.6f,\"cyclic_actual_rows\":true,\"ordinary_prefill_comparison\":false,\"own_row_invariance\":\"PASS\"}\n",t,median(times));}
        for(const auto& w:weights)w->check();
        std::printf("{\"kind\":\"closure\",\"status\":\"PASS\",\"compared_words\":%zu,\"model_weights_immutable\":true,\"guards\":true,\"changed_actual_graph_inputs\":true,\"GPU_model_quality_claim\":false}\n",compared_words);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"hc_w8a8_probe: %s\n",e.what());return 1;}
}
