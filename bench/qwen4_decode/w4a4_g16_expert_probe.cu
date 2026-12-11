// Same-target G16 bulk control/candidate on retained real prefill activations,
// routes and original Q4_K/Q5_K expert bytes. No legacy GU-only/MMQ dependency.
#include "strata/kernels/qwen4_w4a4_g16_expert.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/artifact/dequant.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace K=strata::kernels;
namespace {
[[noreturn]] void fail(const std::string& s){throw std::runtime_error(s);}
void need(bool x,const char* s){if(!x)fail(s);}
void ck(cudaError_t e,const char* s){if(e!=cudaSuccess)fail(std::string(s)+": "+cudaGetErrorString(e));}
template<class T> void read(std::ifstream& f,T* p,size_t n){
    if(!f.read(reinterpret_cast<char*>(p),n*sizeof(T)))fail("truncated fixture");
}
template<class T>T load(const uint8_t* p){T v;std::memcpy(&v,p,sizeof v);return v;}
template<class T>void wstore(uint8_t* p,T v){std::memcpy(p,&v,sizeof v);}
template<class T>std::vector<uint8_t> bytes(const std::vector<T>& v){
    std::vector<uint8_t> b(v.size()*sizeof(T));std::memcpy(b.data(),v.data(),b.size());return b;
}
float mul(float a,float b){volatile float r=a*b;return r;}
float add(float a,float b){volatile float r=a+b;return r;}
float sub(float a,float b){volatile float r=a-b;return r;}
float divide_rn(float a,float b){volatile float r=a/b;return r;}
int number(const char* s,int lo,int hi){
    char* end=nullptr;long x=std::strtol(s,&end,10);need(*s&&end&&!*end&&x>=lo&&x<=hi,"integer argument");return int(x);
}
struct Frame {
    int t;std::vector<float> x;std::vector<int32_t> ids;
    explicit Frame(const char* path){
        std::ifstream f(path,std::ios::binary);need(bool(f),"open actual prefill");
        int64_t h[3];read(f,h,3);need(h[0]>=32&&h[0]<=4096&&h[1]==2048&&h[2]==8,"actual prefill geometry");
        t=int(h[0]);x.resize(size_t(t)*2048);ids.resize(size_t(t)*8);read(f,x.data(),x.size());read(f,ids.data(),ids.size());
        char extra;need(!f.read(&extra,1),"trailing prefill data");
        for(float v:x)need(std::isfinite(v),"finite actual activation");
        for(int i=0;i<t;++i){std::set<int> unique;for(int k=0;k<8;++k){const int e=ids[i*8+k];need(e>=0&&e<256&&unique.insert(e).second,"actual unique routes");}}
    }
    Frame(const Frame& f,int rows):t(rows),x(size_t(rows)*2048),ids(size_t(rows)*8){
        for(int r=0;r<rows;++r){std::copy_n(f.x.data()+size_t(r%f.t)*2048,2048,x.data()+size_t(r)*2048);std::copy_n(f.ids.data()+size_t(r%f.t)*8,8,ids.data()+size_t(r)*8);}
    }
};
struct Weights {
    int layer;K::NativeExpertLayout layout;std::vector<int32_t> ids;std::array<int,256> slot{};
    std::vector<uint8_t> original,packed;
    explicit Weights(const char* path,int expected_layer){
        slot.fill(-1);std::ifstream f(path,std::ios::binary);need(bool(f),"open actual expert bank");
        char magic[8];uint64_t h[8];read(f,magic,8);read(f,h,8);
        need(!std::memcmp(magic,"Q4W8PK01",8)&&h[0]==1&&h[1]==uint64_t(expected_layer)&&h[2]==12&&h[3]==13&&h[4]==2048&&h[5]==512&&h[6]>=1&&h[6]<=256&&h[7]==1900544,"original Q4_K/Q5_K bank header");
        // The strictly admitted fixture has this original Q4_K/Q5_K layout,
        // also exercised by w4a4_pack_test; do not link every IQ kernel merely
        // to recompute these row lengths and offsets.
        layer=expected_layer;layout={12,13,2048,512,1152,352,589824,1179648,1900544,0};
        need(layout.bytes==h[7],"native original layout");
        ids.resize(size_t(h[6]));read(f,ids.data(),ids.size());
        for(size_t i=0;i<ids.size();++i){int e=ids[i];need(e>=0&&e<256&&slot[e]<0,"bank unique expert");slot[e]=int(i);}
        original.resize(ids.size()*layout.bytes);read(f,original.data(),original.size());char extra;need(!f.read(&extra,1),"trailing bank data");
        packed.resize(ids.size()*K::kQwen4W4A4ExpertBytes);std::string error;
        for(size_t i=0;i<ids.size();++i)need(K::qwen4_w4a4_pack_expert_v1(original.data()+i*layout.bytes,layout.bytes,layout,packed.data()+i*K::kQwen4W4A4ExpertBytes,K::kQwen4W4A4ExpertBytes,error),error.c_str());
    }
};
struct Buffer {
    uint8_t* allocation=nullptr;uint8_t* data=nullptr;size_t n=0;
    ~Buffer(){if(allocation)(void)cudaFree(allocation);}
    void init(size_t size){need(!allocation&&size,"buffer extent");n=size;ck(cudaMalloc(reinterpret_cast<void**>(&allocation),n+512),"allocate");data=allocation+256;ck(cudaMemset(allocation,0xa7,n+512),"initialize guards");ck(cudaStreamSynchronize(nullptr),"join initialized guards before nonblocking work");}
    template<class T>T* as(){return reinterpret_cast<T*>(data);}
    template<class T>void put(const std::vector<T>& v){need(v.size()*sizeof(T)==n,"upload extent");ck(cudaMemcpy(data,v.data(),n,cudaMemcpyHostToDevice),"upload");}
    void poison(int v=0xa7){ck(cudaMemset(data,v,n),"poison");ck(cudaStreamSynchronize(nullptr),"join poison before nonblocking work");}
    std::vector<uint8_t> get(){std::vector<uint8_t> b(n);ck(cudaMemcpy(b.data(),data,n,cudaMemcpyDeviceToHost),"readback");return b;}
    void guards(){uint8_t g[512];ck(cudaMemcpy(g,allocation,256,cudaMemcpyDeviceToHost),"front guard");ck(cudaMemcpy(g+256,data+n,256,cudaMemcpyDeviceToHost),"tail guard");for(uint8_t v:g)need(v==0xa7,"device guard changed");}
};
void exact(Buffer& b,const std::vector<uint8_t>& expected,const char* label){auto got=b.get();if(got!=expected){size_t i=0;while(i<std::min(got.size(),expected.size())&&got[i]==expected[i])++i;fail(std::string(label)+" byte "+std::to_string(i));}}
struct Graph {
    cudaGraphExec_t exec=nullptr;
    ~Graph(){if(exec)(void)cudaGraphExecDestroy(exec);}
    template<class Fn>void make(cudaStream_t s,Fn&& fn){ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal),"capture");fn();cudaGraph_t g=nullptr;ck(cudaStreamEndCapture(s,&g),"end capture");auto e=cudaGraphInstantiate(&exec,g,nullptr,nullptr,0);const auto cleanup=cudaGraphDestroy(g);ck(e,"instantiate");ck(cleanup,"graph close");}
    void run(cudaStream_t s){ck(cudaGraphLaunch(exec,s),"graph launch");}
};
struct HostPlan {
    std::vector<int32_t> starts,token,slot,expert;
    explicit HostPlan(const Frame& f,const Weights& w){
        for(int e=0;e<256;++e){bool used=std::find(f.ids.begin(),f.ids.end(),e)!=f.ids.end();if(!used)continue;need(w.slot[e]>=0,"route missing original bank");expert.push_back(e);starts.push_back(int(token.size()));for(size_t i=0;i<f.ids.size();++i)if(f.ids[i]==e){token.push_back(int32_t(i/8));slot.push_back(int32_t(i));}}
        starts.push_back(int(token.size()));need(token.size()==size_t(f.t)*8&&expert.size()<=256,"complete grouped plan");
    }
};
struct Plan {
    HostPlan host;Buffer ptr,starts,count,token,slot;int cap;
    Plan(const Frame& f,const Weights& w,Buffer& bank):host(f,w),cap(f.t*8+5){
        std::vector<unsigned long long> pointers(host.expert.size());
        for(size_t i=0;i<pointers.size();++i)pointers[i]=reinterpret_cast<unsigned long long>(bank.data+size_t(w.slot[host.expert[i]])*K::kQwen4W4A4ExpertBytes);
        ptr.init(pointers.size()*8);ptr.put(pointers);starts.init(host.starts.size()*4);starts.put(host.starts);count.init(4);restore();
        std::vector<int32_t> tokens(cap,-1),slots(cap,-1);std::copy(host.token.begin(),host.token.end(),tokens.begin());std::copy(host.slot.begin(),host.slot.end(),slots.begin());token.init(tokens.size()*4);token.put(tokens);slot.init(slots.size()*4);slot.put(slots);
    }
    void restore(){count.put(std::vector<int32_t>{int(host.expert.size())});}
    void empty(){count.put(std::vector<int32_t>{0});}
    void guards(){for(auto* p:{&ptr,&starts,&count,&token,&slot})p->guards();}
};
__global__ void scatter_parts(const float* grouped,const int32_t* slot,float* canonical,int entries,int stride){
    const int row=blockIdx.y,c=blockIdx.x*blockDim.x+threadIdx.x;
    if(row<entries&&c<2048)canonical[size_t(slot[row])*2048+c]=grouped[size_t(row)*stride+c];
}
// CPU image uses scalar nearest-even conversion and explicit FP32 division.
// It retains poison in every inactive row/plane and final alignment byte.
struct A4Reference {
    int rows,columns,capacity,groups;
    std::vector<uint8_t> image;
    std::vector<int8_t> values;
    std::vector<float> scales;
    std::vector<int16_t> sums;
    A4Reference(const float* x,int r,int n,int cap):rows(r),columns(n),capacity(cap),groups(n/16),
        image(K::qwen4_w4a4_g16_activation_bytes(cap,n),0xa7),values(size_t(r)*n),
        scales(size_t(r)*groups),sums(size_t(r)*groups) {
        need(r>0&&r<=cap&&!image.empty(),"CPU A4 extent");
        const size_t count=size_t(cap)*groups;
        for(size_t g=0;g<size_t(r)*groups;++g){
            float maximum=0;
            for(int k=0;k<16;++k){const float v=x[g*16+k];need(std::isfinite(v),"finite A4 input");maximum=std::max(maximum,std::fabs(v));}
            const float d=divide_rn(maximum,7.0f);scales[g]=d;
            int total=0;
            for(int word=0;word<2;++word){uint32_t codes=0;
                for(int k=0;k<8;++k){const int i=word*8+k;int q=d==0?0:int(std::nearbyint(divide_rn(x[g*16+i],d)));
                    q=std::clamp(q,-7,7);values[g*16+i]=int8_t(q);total+=q;codes|=uint32_t(q&15)<<(k*4);}
                wstore(image.data()+g*8+word*4,codes);
            }
            sums[g]=int16_t(total);wstore(image.data()+count*8+g*4,d);wstore(image.data()+count*12+g*2,int16_t(total));
        }
    }
};

struct RefMatrix {
    int rows,columns,groups;std::vector<int8_t> codes;std::vector<float> a,b;
    RefMatrix(const uint8_t* original,bool down):rows(down?2048:1024),columns(down?512:2048),groups(columns/32),
        codes(size_t(rows)*columns),a(size_t(rows)*groups),b(a.size()) {
        for(int row=0;row<rows;++row)for(int g=0;g<groups;++g){
            const auto* block=original+size_t(row)*(down?352:1152)+size_t(g/8)*(down?176:144);
            const int j=g&7;uint8_t scale,minimum;strata::get_scale_min_k4(j,block+4,scale,minimum);
            const float aa=mul(strata::fp16_to_fp32(strata::read_u16(block)),float(scale));
            const float mm=mul(strata::fp16_to_fp32(strata::read_u16(block+2)),float(minimum));
            const size_t index=size_t(row)*groups+g;
            a[index]=down?mul(2.0f,aa):aa;b[index]=sub(mul(down?16.5f:8.0f,aa),mm);
            for(int k=0;k<32;++k){const uint8_t pair=block[(down?48:16)+(j/2)*32+k];int q=(pair>>(4*(j&1)))&15;
                if(down){q|=((block[16+k]>>j)&1)<<4;q/=2;}
                codes[size_t(row)*columns+g*32+k]=int8_t(q-8);
            }
        }
    }
    float row(const A4Reference& x,int token,int output)const {
        std::array<float,64> terms{};
        for(int g=0;g<groups;++g){
            const auto* q=x.values.data()+size_t(token)*columns+g*32;
            const auto* w=codes.data()+size_t(output)*columns+g*32;
            const size_t index=size_t(output)*groups+g,xindex=size_t(token)*groups*2+g*2;
            float partial[2];
            for(int half=0;half<2;++half){int dot=0;
                for(int k=0;k<16;++k)dot+=int(q[half*16+k])*int(w[half*16+k]);
                partial[half]=mul(x.scales[xindex+half],std::fma(a[index],float(dot),mul(b[index],float(x.sums[xindex+half]))));
            }
            terms[g]=add(partial[0],partial[1]);
        }
        std::array<float,32> lane{};const int lanes=groups==64?32:16;
        for(int k=0;k<lanes;++k)lane[k]=groups==64?add(terms[k],terms[k+32]):terms[k];
        for(int delta=lanes/2;delta;delta>>=1){const auto previous=lane;for(int k=0;k<lanes;++k)lane[k]=add(previous[k],previous[k^delta]);}
        return lane[0];
    }
};

struct Arm {
    Frame& f;Plan& plan;cudaStream_t stream;bool candidate;int layout,stride,input_cap;
    Buffer x,prepared,gu,hidden,parts,canonical,weights,output;
    Arm(Frame& frame,Plan& p,cudaStream_t s,bool on,int l=1,int st=2048):f(frame),plan(p),stream(s),candidate(on),layout(l),stride(st),input_cap(f.t+3){
        x.init(f.x.size()*4);x.put(f.x);prepared.init(K::qwen4_w4a4_g16_activation_bytes(input_cap,2048));
        gu.init(size_t(plan.cap)*1024*4);hidden.init(K::qwen4_w4a4_g16_activation_bytes(plan.cap,512));
        parts.init(size_t(plan.cap)*stride*4);canonical.init(size_t(f.t)*8*2048*4);
        weights.init(size_t(f.t)*8*4);weights.put(std::vector<float>(size_t(f.t)*8,0.125f));output.init(size_t(f.t)*2048*4);
    }
    K::Qwen4AffineGuOutput view(){if(layout==0)return {gu.as<float>(),gu.as<float>()+size_t(plan.cap)*512,512,1};if(layout==1)return {gu.as<float>(),gu.as<float>()+512,1024,1};return {gu.as<float>(),gu.as<float>()+1,1024,2};}
    void run(int phase=0){
        if(!phase)need(K::qwen4_w4a4_g16_prepare_f32(x.as<float>(),f.t,2048,prepared.data,input_cap,stream),"prepare");
        if(phase==0||phase==1){
            auto fn=candidate?K::qwen4_w4a4_g16_gu_grouped_prefill:K::qwen4_w4a4_g16_gu_grouped_bulk4;
            need(fn(plan.ptr.as<unsigned long long>(),plan.starts.as<int32_t>(),plan.count.as<int32_t>(),plan.token.as<int32_t>(),int(plan.host.expert.size()),plan.cap,prepared.data,input_cap,view(),stream),"GU");
        }
        if(phase==0||phase==2)need(K::qwen4_w4a4_g16_swiglu_grouped(view(),plan.starts.as<int32_t>(),plan.count.as<int32_t>(),plan.cap,hidden.data,stream),"hidden A4");
        if(phase==0||phase==3){
            auto fn=candidate?K::qwen4_w4a4_g16_down_grouped_prefill:K::qwen4_w4a4_g16_down_grouped_bulk4;
            need(fn(plan.ptr.as<unsigned long long>(),plan.starts.as<int32_t>(),plan.count.as<int32_t>(),nullptr,int(plan.host.expert.size()),plan.cap,hidden.data,parts.as<float>(),stride,stream),"Down");
        }
        if(!phase){scatter_parts<<<dim3(8,f.t*8),256,0,stream>>>(parts.as<float>(),plan.slot.as<int32_t>(),canonical.as<float>(),f.t*8,stride);ck(cudaGetLastError(),"canonical scatter");K::native_moe_combine_multi(canonical.as<float>(),weights.as<float>(),nullptr,output.as<float>(),2048,8,f.t,stream);}
    }
    void guards(){for(auto* p:{&x,&prepared,&gu,&hidden,&parts,&canonical,&weights,&output})p->guards();}
    size_t gu_offset(int entry,int row)const {
        return layout==0?size_t(row/512)*plan.cap*512+size_t(entry)*512+row%512:
               layout==1?size_t(entry)*1024+row:size_t(entry)*1024+2*(row%512)+row/512;
    }
    std::vector<uint8_t> canonical_gu(){
        auto raw=gu.get();std::vector<uint8_t> b(size_t(f.t)*8*1024*4);
        for(int e=0;e<f.t*8;++e)for(int r=0;r<1024;++r)std::memcpy(b.data()+(size_t(e)*1024+r)*4,raw.data()+gu_offset(e,r)*4,4);return b;
    }
};
__global__ void reference_swiglu(K::Qwen4AffineGuOutput gu,float* values,int entries){
    const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=int64_t(entries)*512)return;
    const int64_t p=(i/512)*gu.row_stride+(i%512)*gu.column_stride;const float g=gu.gate[p];
    values[i]=__fmul_rn(g/__fadd_rn(1.0f,__expf(-g)),gu.up[p]);
}
size_t oracle_words=0,image_bytes=0;
void own_oracle(const Weights& bank,Arm& a,Arm& control){
    A4Reference x(a.f.x.data(),a.f.t,2048,a.input_cap);exact(a.prepared,x.image,"CPU input A4");image_bytes+=x.image.size();
    Buffer raw;raw.init(size_t(a.f.t)*8*512*4);raw.poison(0xff);
    reference_swiglu<<<unsigned(a.f.t)*16,256,0,a.stream>>>(a.view(),raw.as<float>(),a.f.t*8);ck(cudaGetLastError(),"unfused SwiGLU");ck(cudaStreamSynchronize(a.stream),"oracle join");
    auto hb=raw.get();std::vector<float> hf(hb.size()/4);std::memcpy(hf.data(),hb.data(),hb.size());A4Reference h(hf.data(),a.f.t*8,512,a.plan.cap);
    const auto got=a.hidden.get(),old=control.hidden.get();need(got==old,"old/new hidden image before independent oracle");
    if(got!=h.image){
        // Keep exact rejection and expose the first affected A4 group. This
        // separates raw SwiGLU/code/scale/sum errors from a new-only error.
        Buffer split;split.init(got.size());
        need(K::qwen4_w4a4_g16_prepare_f32(raw.as<float>(),a.f.t*8,512,split.data,a.plan.cap,a.stream),"separate hidden quantization");
        ck(cudaStreamSynchronize(a.stream),"split quantization join");const auto separated=split.get();
        size_t at=0;while(at<got.size()&&got[at]==h.image[at])++at;
        const size_t count=size_t(a.plan.cap)*32,code_bytes=count*8,sum_offset=count*12;
        const char* field=at<code_bytes?"codes":at<sum_offset?"scale":at<count*14?"sum":"padding";
        const size_t group=at<code_bytes?at/8:at<sum_offset?(at-code_bytes)/4:at<count*14?(at-sum_offset)/2:0;
        std::printf("{\"kind\":\"g16_hidden_oracle_mismatch\",\"T\":%d,\"byte\":%zu,\"field\":\"%s\",\"group\":%zu,\"old_new_equal\":true,\"CPU_equals_split_quantization\":%s,\"fused_equals_split_quantization\":%s,\"expected_code\":[%u,%u],\"actual_code\":[%u,%u],\"expected_scale_bits\":%u,\"actual_scale_bits\":%u,\"expected_sum\":%d,\"actual_sum\":%d,\"raw_swiglu_bits\":[",a.f.t,at,field,group,separated==h.image?"true":"false",separated==got?"true":"false",load<uint32_t>(h.image.data()+group*8),load<uint32_t>(h.image.data()+group*8+4),load<uint32_t>(got.data()+group*8),load<uint32_t>(got.data()+group*8+4),load<uint32_t>(h.image.data()+code_bytes+group*4),load<uint32_t>(got.data()+code_bytes+group*4),int(load<int16_t>(h.image.data()+sum_offset+group*2)),int(load<int16_t>(got.data()+sum_offset+group*2)));
        for(int k=0;k<16;++k)std::printf("%s%u",k?",":"",load<uint32_t>(hb.data()+(group*16+k)*4));
        std::printf("]}\n");std::fflush(stdout);split.guards();
    }
    exact(a.hidden,h.image,"CPU hidden A4");image_bytes+=h.image.size();raw.guards();
    const auto gu=a.canonical_gu(),parts=a.parts.get();
    for(size_t i=0;i<gu.size();i+=4)need(std::isfinite(load<float>(gu.data()+i)),"finite every live GU value");
    for(int e=0;e<a.f.t*8;++e)for(int r=0;r<2048;++r)need(std::isfinite(load<float>(parts.data()+(size_t(e)*a.stride+r)*4)),"finite every live Down value");
    const int gu_rows[]={0,1,7,8,15,16,31,32,63,64,127,255,511,512,767,1023};
    const int down_rows[]={0,1,15,16,31,32,63,64,127,255,511,512,1023,1024,1535,2047};
    for(size_t i=0;i<a.plan.host.expert.size();++i){
        const int e=a.plan.host.expert[i],entry=a.plan.host.starts[i],token=a.plan.host.token[entry];
        const auto* original=bank.original.data()+size_t(bank.slot[e])*bank.layout.bytes;
        RefMatrix gm(original,false),dm(original+bank.layout.down_off,true);
        for(int r:gu_rows){float expected=gm.row(x,token,r),got=load<float>(gu.data()+(size_t(entry)*1024+r)*4);need(std::isfinite(got)&&!std::memcmp(&got,&expected,4),"independent original-byte GU row");++oracle_words;}
        for(int r:down_rows){float expected=dm.row(h,entry,r),got=load<float>(parts.data()+(size_t(entry)*a.stride+r)*4);need(std::isfinite(got)&&!std::memcmp(&got,&expected,4),"independent original-byte Down row");++oracle_words;}
    }
    std::vector<float> expected(size_t(a.f.t)*2048);
    auto canonical=a.canonical.get();
    for(int t=0;t<a.f.t;++t)for(int col=0;col<2048;++col){const uint8_t* base=canonical.data()+(size_t(t)*8*2048+col)*4;float v=mul(load<float>(base),0.125f);for(int k=1;k<8;++k)v=std::fma(load<float>(base+size_t(k)*2048*4),0.125f,v);expected[size_t(t)*2048+col]=v;}
    for(float v:expected)need(std::isfinite(v),"finite every combined output");
    exact(a.output,bytes(expected),"ordered native combine");
}
// Device maps are graph inputs. Check actual nonidentity destinations, both
// invalid-map sentinels, unchanged inactive bytes and restoration in-place.
void mapped_guards(Arm& a,Arm& b){
    Plan& p=a.plan;const int entries=a.f.t*8;
    const auto gu=a.gu.get(),parts=a.parts.get();
    std::vector<int32_t> tokens(p.cap,-1),slots(p.cap,-1);
    std::copy(p.host.token.begin(),p.host.token.end(),tokens.begin());
    std::copy(p.host.slot.begin(),p.host.slot.end(),slots.begin());
    const auto original_tokens=tokens;
    tokens[0]=-1;tokens[1]=a.input_cap;p.token.put(tokens);
    for(auto* arm:{&a,&b}){arm->gu.poison();arm->run(1);}
    ck(cudaStreamSynchronize(a.stream),"invalid token map join");
    auto expected=gu;for(int e:{0,1})for(int r=0;r<1024;++r)std::memset(expected.data()+a.gu_offset(e,r)*4,0xa7,4);
    exact(a.gu,expected,"old invalid token map");exact(b.gu,expected,"new invalid token map");
    p.token.put(original_tokens);for(auto* arm:{&a,&b})arm->run(1);
    ck(cudaStreamSynchronize(a.stream),"token map restore");exact(a.gu,gu,"old token map restore");exact(b.gu,gu,"new token map restore");
    for(bool invalid:{false,true}){
        if(invalid){slots[0]=-1;slots[1]=p.cap;}p.slot.put(slots);
        expected.assign(a.parts.n,0xa7);
        for(int e=0;e<entries;++e)if(slots[e]>=0&&slots[e]<p.cap)std::memcpy(expected.data()+size_t(slots[e])*a.stride*4,parts.data()+size_t(e)*a.stride*4,2048*4);
        for(auto* arm:{&a,&b}){
            arm->parts.poison();auto fn=arm->candidate?K::qwen4_w4a4_g16_down_grouped_prefill:K::qwen4_w4a4_g16_down_grouped_bulk4;
            need(fn(p.ptr.as<unsigned long long>(),p.starts.as<int32_t>(),p.count.as<int32_t>(),p.slot.as<int32_t>(),int(p.host.expert.size()),p.cap,arm->hidden.data,arm->parts.as<float>(),arm->stride,arm->stream),"mapped Down");
        }
        ck(cudaStreamSynchronize(a.stream),"destination map join");exact(a.parts,expected,"old mapped Down");exact(b.parts,expected,"new mapped Down");
    }
    std::copy(p.host.slot.begin(),p.host.slot.end(),slots.begin());p.slot.put(slots);
    for(auto* arm:{&a,&b}){arm->parts.poison();arm->run(3);}
    ck(cudaStreamSynchronize(a.stream),"destination map restore");exact(a.parts,parts,"old destination map restore");exact(b.parts,parts,"new destination map restore");
}
void paired_exact(Arm& a,Arm& b){
    for(auto pair:{std::pair{&a.prepared,&b.prepared},std::pair{&a.gu,&b.gu},std::pair{&a.hidden,&b.hidden},std::pair{&a.parts,&b.parts},std::pair{&a.canonical,&b.canonical},std::pair{&a.output,&b.output}})
        exact(*pair.second,pair.first->get(),"same-target old/new full image");
}
double timed(Graph& g,cudaStream_t s,int iterations){
    cudaEvent_t b,e;ck(cudaEventCreate(&b),"timing event");ck(cudaEventCreate(&e),"timing event");
    for(int i=0;i<3;++i)g.run(s);ck(cudaEventRecord(b,s),"timing start");
    for(int i=0;i<iterations;++i)g.run(s);ck(cudaEventRecord(e,s),"timing end");ck(cudaEventSynchronize(e),"timing join");
    float ms=0;ck(cudaEventElapsedTime(&ms,b,e),"timing elapsed");ck(cudaEventDestroy(b),"timing start close");ck(cudaEventDestroy(e),"timing end close");return double(ms)/iterations;
}
void run_case(const Frame& seed,const Weights& bank,Buffer& weights,int rows,int iterations,bool full_checks,int layout=1,int stride=2048){
    Frame f(seed,rows);cudaStream_t s=nullptr;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"component stream");
    {
        Plan plan(f,bank,weights);Arm old(f,plan,s,false,layout,stride),candidate(f,plan,s,true,layout,stride);
        old.run();candidate.run();ck(cudaStreamSynchronize(s),"eager join");paired_exact(old,candidate);
        if(full_checks){own_oracle(bank,candidate,old);mapped_guards(old,candidate);}
        const auto original_x=f.x;const auto expected_output=old.output.get();
        Graph graphs[2][4];for(int arm=0;arm<2;++arm)for(int phase=0;phase<4;++phase)graphs[arm][phase].make(s,[&,arm,phase]{(arm?candidate:old).run(phase);});
        for(auto* a:{&old,&candidate})for(auto* b:{&a->prepared,&a->gu,&a->hidden,&a->parts,&a->canonical,&a->output})b->poison();
        for(int arm:{0,1,1,0})graphs[arm][0].run(s);ck(cudaStreamSynchronize(s),"graph replay");paired_exact(old,candidate);exact(candidate.output,expected_output,"eager/graph output");
        if(layout==1&&stride==2048){
            for(int phase=0;phase<4;++phase){double ms[2][2];for(int pass=0;pass<2;++pass)for(int j=0;j<2;++j){int arm=pass?1-j:j;ms[arm][pass]=timed(graphs[arm][phase],s,iterations);}
                std::printf("{\"kind\":\"g16_bulk_timing\",\"T\":%d,\"captured_T\":%d,\"repeated_input\":%s,\"groups\":%zu,\"phase\":%d,\"old_ms\":[%.9g,%.9g],\"rows2_ms\":[%.9g,%.9g],\"order\":\"old,new,new,old\",\"complete_includes_prepare_GU_SwiGLU_Down_scatter_combine\":%s,\"plan_upload_included\":false}\n",rows,seed.t,rows>seed.t?"true":"false",plan.host.expert.size(),phase,ms[0][0],ms[0][1],ms[1][0],ms[1][1],phase==0?"true":"false");std::fflush(stdout);}
        }
        for(float& v:f.x)v=mul(-0.75f,v);old.x.put(f.x);candidate.x.put(f.x);for(int arm:{0,1})graphs[arm][0].run(s);ck(cudaStreamSynchronize(s),"changed input");paired_exact(old,candidate);need(candidate.output.get()!=expected_output,"changed input consumed");
        f.x=original_x;old.x.put(f.x);candidate.x.put(f.x);for(int arm:{0,1})graphs[arm][0].run(s);ck(cudaStreamSynchronize(s),"A/B/A restore");paired_exact(old,candidate);exact(candidate.output,expected_output,"A/B/A output");
        plan.empty();for(auto* a:{&old,&candidate}){for(auto* b:{&a->gu,&a->hidden,&a->parts})b->poison(0xcd);a->run(1);a->run(2);a->run(3);}ck(cudaStreamSynchronize(s),"empty plan");
        for(auto* a:{&old,&candidate})for(auto* b:{&a->gu,&a->hidden,&a->parts})exact(*b,std::vector<uint8_t>(b->n,0xcd),"empty plan untouched");
        plan.restore();for(auto* a:{&old,&candidate})for(auto* b:{&a->gu,&a->hidden,&a->parts})b->poison();
        for(int arm:{0,1})graphs[arm][0].run(s);ck(cudaStreamSynchronize(s),"restore plan");paired_exact(old,candidate);exact(candidate.output,expected_output,"empty/valid output restore");
        exact(old.x,bytes(original_x),"original input immutable");exact(candidate.x,bytes(original_x),"candidate input immutable");old.guards();candidate.guards();plan.guards();
        std::printf("{\"kind\":\"g16_bulk_case_pass\",\"T\":%d,\"captured_T\":%d,\"actual_activation_routes\":%s,\"prefix_of_actual\":%s,\"repeated_input\":%s,\"layout\":%d,\"down_stride\":%d,\"same_target_full_bytes\":true,\"independent_sampled_GU_Down_words\":%zu,\"independent_image_bytes\":%zu,\"synthetic_routing_weights_and_combine_scaffold\":true}\n",rows,seed.t,rows==seed.t?"true":"false",rows<seed.t?"true":"false",rows>seed.t?"true":"false",layout,stride,oracle_words,image_bytes);std::fflush(stdout);
    }
    ck(cudaStreamDestroy(s),"component stream close");
}
}
int main(int argc,char** argv)try{
    need(std::fesetround(FE_TONEAREST)==0,"host RNE");
    if(argc==5&&std::string(argv[1])=="--host-check"){
        const int layer=number(argv[4],8,31);Frame frame(argv[3]);Weights weights(argv[2],layer);HostPlan p(frame,weights);
        std::printf("{\"status\":\"PASS_G16_ACTUAL_HOST_INPUTS\",\"T\":%d,\"layer\":%d,\"groups\":%zu,\"original_experts\":%zu,\"entries\":%zu,\"packed_bytes\":%zu,\"GPU_executed\":false}\n",frame.t,layer,p.expert.size(),weights.ids.size(),p.token.size(),weights.packed.size());return 0;
    }
    need(argc==6||argc==7,"usage: DEVICE ITERATIONS ORIGINAL_BANK ACTUAL_PREFILL LAYER [ROWS]; or --host-check ORIGINAL_BANK ACTUAL_PREFILL LAYER");
    const int dev=number(argv[1],0,3),iterations=number(argv[2],1,1000),layer=number(argv[5],8,31);
    Frame frame(argv[4]);Weights weights(argv[3],layer);ck(cudaSetDevice(dev),"select GPU");
    cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev),"device properties");need(std::string(prop.gcnArchName).find("gfx906")==0,"gfx906 only");
    Buffer bank;bank.init(weights.packed.size());bank.put(weights.packed);
    if(argc==7){const int rows=number(argv[6],1,4096);run_case(frame,weights,bank,rows,iterations,true);}
    else{
        for(int rows:{1,2,3,7,8,15,16,17,31,32})run_case(frame,weights,bank,rows,std::min(iterations,10),rows==3||rows==17);
        run_case(frame,weights,bank,frame.t,iterations,true);
        for(int layout:{0,2})run_case(frame,weights,bank,17,1,true,layout,2057);
    }
    exact(bank,weights.packed,"packed bank immutable");bank.guards();
    std::printf("{\"status\":\"PASS_G16_BULK_OWN_INVARIANCE\",\"math\":\"%s\",\"runtime_dispatch_changed\":false,\"model_quality_claim\":false}\n",K::kQwen4W4A4G16Math);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
