// Complete HC discriminator: lossless BF16->FP16 weights, one/two activation planes.
// Independent component evidence only; no serving dispatch or model-speed claim.
#include "strata/kernels/fused_gr.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int N=2048,HC=4,D=N*HC,LR=256,PR=LR+HC,DownRows=4,DownThreads=256,UpRows=32,UpSplit=4,UpThreads=512;
void need(bool x,const std::string& why){if(!x)throw std::runtime_error(why);}
void ck(hipError_t x,const char* why){if(x!=hipSuccess)throw std::runtime_error(std::string(why)+": "+hipGetErrorString(x));}
uint64_t hash(const void* ptr,size_t n){uint64_t h=1469598103934665603ull;const auto* p=static_cast<const unsigned char*>(ptr);for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;}
template<class T>struct Buffer {
    T* p=nullptr;size_t n=0;
    explicit Buffer(size_t count):n(count){ck(hipMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)),"buffer allocate");}
    ~Buffer(){if(p)(void)hipFree(p);}
    void put(const T* x,size_t count){need(count<=n,"upload extent");ck(hipMemcpy(p,x,count*sizeof(T),hipMemcpyHostToDevice),"upload");}
    std::vector<T> get(size_t count)const{need(count<=n,"read extent");std::vector<T> x(count);ck(hipMemcpy(x.data(),p,count*sizeof(T),hipMemcpyDeviceToHost),"readback");return x;}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
};
struct Args {
    const float* R;float* R_after;const float* bo;const float* inj_prev;const float* norm;
    const uint16_t* down;const uint16_t* inject;const uint32_t* up_pairs;
    float* xn;float* partial;float* lo;float* rs;float* inject_out;float* mixed;
    int tokens;unsigned apply_mask;float eps;
};
__device__ float bf16(uint16_t x){return __uint_as_float(uint32_t(x)<<16);}
__device__ float sum64(float x){
#pragma unroll
    for(int s=32;s;s>>=1)x=__fadd_rn(x,__shfl_xor(x,s,64));return x;
}
__device__ float sum4(float a,float b,float c,float d){return __fadd_rn(__fadd_rn(a,b),__fadd_rn(c,d));}
__device__ float silu(float x){return x/(1.f+__expf(-x));}


constexpr int PlaneElements=8*D;
const char* arm_name(int mode){return mode==0?"selected":mode==1?"dot2-single-plane":"dot2-dual-plane";}
__host__ __device__ uint16_t half_bits(float x){return __half_as_ushort(__float2half_rn(x));}
__host__ __device__ float half_value(uint16_t x){return __half2float(__ushort_as_half(x));}
__device__ float dot2(uint32_t w,uint32_t x,float acc) {
    float out;asm("v_dot2_f32_f16 %0, %1, %2, %3" : "=v"(out) : "v"(w),"v"(x),"v"(acc));return out;
}
// One CTA/token/channel owns every R reader/writer, including R_after==R.
// Preserve the fixed RMS tree and FP32 XN used by the gate/mix. Projection
// operands are RN16(XN), plus RN16(XN-F32(high)) in the dual-plane arm.
template<bool Low>__global__ __launch_bounds__(DownThreads) void hc_dot2_norm_once(Args a) {
    const int c=blockIdx.x,token=blockIdx.y,tid=threadIdx.x,lane=tid%64,wave=tid/64;
    __shared__ float red[4],inv;
    float weighted[N/DownThreads],sq=0.f;
    const bool apply=(a.apply_mask>>token)&1u;
    const float gate=apply?2.f/(1.f+__expf(-a.inj_prev[token*HC+c]*.25f)):0.f;
#pragma unroll
    for(int i=0;i<N/DownThreads;++i) {
        const int k=tid+i*DownThreads;const size_t at=size_t(token)*D+c*N+k;
        const float r=apply?__fmaf_rn(a.bo[size_t(token)*N+k],gate,a.R[at]):a.R[at];
        sq=__fmaf_rn(r,r,sq);weighted[i]=__fmul_rn(r,a.norm[c*N+k]);a.R_after[at]=r;
    }
    const float sum=sum64(sq);if(lane==0)red[wave]=sum;__syncthreads();
    if(tid==0){inv=rsqrtf(__fadd_rn(sum4(red[0],red[1],red[2],red[3])*(1.f/N),a.eps));a.rs[token*HC+c]=inv;}
    __syncthreads();
    auto* high=reinterpret_cast<uint16_t*>(a.xn+PlaneElements);auto* low=high+PlaneElements;
#pragma unroll
    for(int i=0;i<N/DownThreads;++i) {
        const size_t at=size_t(token)*D+c*N+tid+i*DownThreads;
        const float v=__fmul_rn(weighted[i],inv);a.xn[at]=v;const uint16_t hi=half_bits(v);high[at]=hi;
        if constexpr(Low)low[at]=half_bits(__fsub_rn(v,half_value(hi)));
    }
}
// Same channel split and row ownership as the F32 norm-once discriminator.
// Weights are proved bit-exact FP16 before upload. High/low accumulate in
// separate FP32 registers, combine once per lane, then use one fixed wave tree.
template<int TK,bool Low>__global__ __launch_bounds__(DownThreads) void hc_dot2_down(Args a,int first) {
    const int c=blockIdx.y,row=int(blockIdx.x)*DownRows+int(threadIdx.x)/64,lane=threadIdx.x%64;
    const uint16_t* w=row<LR?a.down+size_t(row)*D+c*N:
                           (a.inject?a.inject+size_t(row-LR)*D+c*N:nullptr);
    const auto* high=reinterpret_cast<const uint16_t*>(a.xn+PlaneElements);const auto* low=high+PlaneElements;
    float hi[TK]={},lo[TK]={};
    if(w){
#pragma unroll 1
    for(int k=lane*4;k<N;k+=64*4) {
        const uint2 b=*reinterpret_cast<const uint2*>(w+k);
#pragma unroll
        for(int t=0;t<TK;++t) {
            const size_t at=size_t(first+t)*D+c*N+k;
            const uint2 x=*reinterpret_cast<const uint2*>(high+at);
            hi[t]=dot2(b.x,x.x,hi[t]);hi[t]=dot2(b.y,x.y,hi[t]);
            if constexpr(Low){const uint2 y=*reinterpret_cast<const uint2*>(low+at);
                lo[t]=dot2(b.x,y.x,lo[t]);lo[t]=dot2(b.y,y.y,lo[t]);}
        }
    }}
#pragma unroll
    for(int t=0;t<TK;++t){float v=hi[t];if constexpr(Low)v=__fadd_rn(v,lo[t]);v=sum64(v);
        if(lane==0)a.partial[(size_t(first+t)*HC+c)*PR+row]=v;}
}
// Up weights are [K/2,D] packed original pairs. Coalesced uint32 reads replace
// two strided/converted BF16 scalars. Each K split owns32 pairs. Materialize
// lo/inject and complete gate/mix here; the extra planes remain private scratch.
template<int TK,bool Low>__global__ __launch_bounds__(UpThreads) void hc_dot2_up_mix(Args a,int first) {
    const int tid=threadIdx.x,col=tid%UpRows,split=(tid/UpRows)%UpSplit,c=tid/(UpRows*UpSplit);
    const int d=int(blockIdx.x)*UpRows+col;
    __shared__ uint32_t high[TK][LR/2],low[TK][LR/2];
    __shared__ float part[TK][HC][UpSplit][UpRows];
    if(tid<LR)for(int t=0;t<TK;++t) {
        const float* p=a.partial+size_t(first+t)*HC*PR;
        const float v=silu(sum4(p[tid],p[PR+tid],p[2*PR+tid],p[3*PR+tid])*.25f);
        const uint16_t h=half_bits(v);uint16_t l=0;if constexpr(Low)l=half_bits(__fsub_rn(v,half_value(h)));
        const uint32_t own=uint32_t(h)|(uint32_t(l)<<16),other=__shfl_xor(own,1,64);
        if(!(tid&1)){high[t][tid/2]=(own&65535u)|(other<<16);
            if constexpr(Low)low[t][tid/2]=(own>>16)|(other&0xffff0000u);}
        if(blockIdx.x==0)a.lo[size_t(first+t)*LR+tid]=v;
    }
    if(blockIdx.x==0&&tid<HC&&a.inject)for(int t=0;t<TK;++t) {
        const float* p=a.partial+size_t(first+t)*HC*PR+LR+tid;
        a.inject_out[(first+t)*HC+tid]=sum4(p[0],p[PR],p[2*PR],p[3*PR]);
    }
    __syncthreads();float hi[TK]={},lo[TK]={};
    for(int k=split*(LR/2/UpSplit);k<(split+1)*(LR/2/UpSplit);++k) {
        const uint32_t w=a.up_pairs[size_t(k)*D+c*N+d];
#pragma unroll
        for(int t=0;t<TK;++t){hi[t]=dot2(w,high[t][k],hi[t]);if constexpr(Low)lo[t]=dot2(w,low[t][k],lo[t]);}
    }
#pragma unroll
    for(int t=0;t<TK;++t){float v=hi[t];if constexpr(Low)v=__fadd_rn(v,lo[t]);part[t][c][split][col]=v;}
    __syncthreads();
    if(tid<UpRows)for(int t=0;t<TK;++t) {
        float value[HC];
#pragma unroll
        for(int h=0;h<HC;++h) {
            const float gate=sum4(part[t][h][0][tid],part[t][h][1][tid],part[t][h][2][tid],part[t][h][3][tid]);
            value[h]=a.xn[size_t(first+t)*D+h*N+int(blockIdx.x)*UpRows+tid]/(1.f+__expf(-gate));
        }
        a.mixed[size_t(first+t)*N+int(blockIdx.x)*UpRows+tid]=sum4(value[0],value[1],value[2],value[3])*.25f;
    }
}
template<int TK,bool Low>void launch_chunk(const Args& a,int first,hipStream_t stream) {
    hc_dot2_down<TK,Low><<<dim3(PR/DownRows,HC),DownThreads,0,stream>>>(a,first);
    hc_dot2_up_mix<TK,Low><<<N/UpRows,UpThreads,0,stream>>>(a,first);
}
template<bool Low>void dot2_candidate(const Args& a,hipStream_t stream) {
    hc_dot2_norm_once<Low><<<dim3(HC,a.tokens),DownThreads,0,stream>>>(a);
    for(int first=0;first<a.tokens;first+=4)switch(std::min(4,a.tokens-first)) {
        case 1:launch_chunk<1,Low>(a,first,stream);break;case 2:launch_chunk<2,Low>(a,first,stream);break;
        case 3:launch_chunk<3,Low>(a,first,stream);break;case 4:launch_chunk<4,Low>(a,first,stream);break;
    }
}
void candidate(const Args& a,int mode,hipStream_t stream){if(mode==1)dot2_candidate<false>(a,stream);else dot2_candidate<true>(a,stream);}

struct Frame {
    std::array<int64_t,18> h{};std::array<std::vector<float>,9> f;std::vector<int32_t> ids;
    explicit Frame(const char* path) {
        std::ifstream in(path,std::ios::binary|std::ios::ate);need(bool(in),"actual HC frame");const auto bytes=in.tellg();
        need(bytes>152&&bytes<4000000,"bounded HC frame size");std::vector<unsigned char> raw(static_cast<size_t>(bytes));in.seekg(0);need(bool(in.read(reinterpret_cast<char*>(raw.data()),raw.size())),"HC frame read");
        need(std::memcmp(raw.data(),"Q4HCCAP1",8)==0,"HC frame magic");std::memcpy(h.data(),raw.data()+8,144);
        need(h[0]==1&&h[6]>=1&&h[6]<=8&&h[7]==N&&h[8]==HC&&h[9]==LR&&h[4]>=0&&h[4]<40&&(h[5]==0||h[5]==1)&&h[15]>=0&&h[15]<=1,"HC frame geometry");
        constexpr int widths[]={D,N,HC,D,LR,HC,HC,N,D};size_t at=152;
        for(int a=0;a<9;++a){const size_t n=size_t(widths[a])*(a==8?1:size_t(h[6]));need(at+n*4<=raw.size(),"HC frame array extent");f[a].resize(n);std::memcpy(f[a].data(),raw.data()+at,n*4);at+=n*4;for(float x:f[a])need(std::isfinite(x),"finite HC frame");}
        ids.resize(size_t(h[6]));need(at+ids.size()*4==raw.size(),"HC frame exact extent");std::memcpy(ids.data(),raw.data()+at,ids.size()*4);
        std::printf("{\"kind\":\"actual_frame\",\"layer\":%lld,\"half\":%lld,\"captured_T\":%lld,\"position\":%lld,\"window\":%lld,\"bytes\":%zu,\"fnv\":\"%016llx\"}\n",(long long)h[4],(long long)h[5],(long long)h[6],(long long)h[11],(long long)h[10],raw.size(),(unsigned long long)hash(raw.data(),raw.size()));
    }
    float eps()const{uint32_t b=uint32_t(h[16]);float f;std::memcpy(&f,&b,4);return f;}
    Frame row(int token)const {
        need(token>=0&&token<h[6],"canonical captured HC row");Frame one=*this;
        constexpr int widths[]={D,N,HC,D,LR,HC,HC,N};
        for(int i=0;i<8;++i)one.f[i].assign(f[i].begin()+size_t(token)*widths[i],f[i].begin()+size_t(token+1)*widths[i]);
        one.h[6]=1;one.h[14]=(uint64_t(h[14])>>token)&1u;one.h[11]+=token;one.ids={ids[size_t(token)]};return one;
    }
};
struct Pack {
    struct Tensor{int file,kind;uint64_t offset,bytes,k,m;};
    std::filesystem::path root;std::map<std::string,Tensor> tensors;
    explicit Pack(const char* path):root(path){std::ifstream in(root/"index.txt");need(bool(in),"native pack index");std::string line;
        while(std::getline(in,line)){if(line.empty()||line[0]=='#')continue;std::istringstream s(line);std::vector<std::string> f;std::string x;while(s>>x)f.push_back(x);if(f.size()<9)continue;
            need(tensors.emplace(f[0],Tensor{std::stoi(f[1]),std::stoi(f[2]),std::stoull(f[3]),std::stoull(f[4]),std::stoull(f[7]),std::stoull(f[8])}).second,"unique pack tensors");}}
    std::vector<uint16_t> bf16(const std::string& name,int k,int m){const auto it=tensors.find(name);need(it!=tensors.end(),"missing "+name);const auto& t=it->second;
        need((t.file==0||t.file==3)&&(t.kind==4||t.kind==1)&&t.k==uint64_t(k)&&std::max<uint64_t>(1,t.m)==uint64_t(m),"original BF16 shape "+name);
        const size_t n=size_t(k)*m;need(t.bytes==n*(t.kind==4?2:4),"original tensor bytes");std::ifstream in(root/(t.file==0?"dense.bin":"extra.bin"),std::ios::binary|std::ios::ate);
        need(bool(in)&&t.offset<=uint64_t(in.tellg())&&t.bytes<=uint64_t(in.tellg())-t.offset,"pack tensor range");in.seekg(t.offset);std::vector<uint8_t> raw(size_t(t.bytes));need(bool(in.read(reinterpret_cast<char*>(raw.data()),raw.size())),"pack tensor read");
        std::vector<uint16_t> out(n);if(t.kind==4)std::memcpy(out.data(),raw.data(),raw.size());else for(size_t i=0;i<n;++i){uint32_t x;std::memcpy(&x,raw.data()+4*i,4);need(!(x&65535),"exact BF16 source");out[i]=uint16_t(x>>16);}
        std::printf("{\"kind\":\"weight\",\"name\":\"%s\",\"original_bytes\":%llu,\"runtime_bytes\":%zu,\"bf16_fnv\":\"%016llx\"}\n",name.c_str(),(unsigned long long)t.bytes,out.size()*2,(unsigned long long)hash(out.data(),out.size()*2));return out;}
};
float host_bf16(uint16_t u){const uint32_t bits=uint32_t(u)<<16;float f;std::memcpy(&f,&bits,4);return f;}
uint16_t lossless_half(uint16_t u) {
    const float original=host_bf16(u);need(std::isfinite(original),"finite original BF16 weight");
    const uint16_t h=half_bits(original);const float f=half_value(h);uint32_t bits;std::memcpy(&bits,&f,4);
    need(bits==(uint32_t(u)<<16),"original BF16 weight is not exactly representable in FP16");return h;
}
struct Weights {
    std::vector<uint16_t> down,up,inject,fp_down,fp_inject;std::vector<uint32_t> fp_up_pairs;
    Buffer<uint16_t> d_down{size_t(LR)*D},d_up{size_t(D)*LR},d_inject{size_t(HC)*D};
    Buffer<uint16_t> d_fp_down{size_t(LR)*D},d_fp_inject{size_t(HC)*D};
    Buffer<uint32_t> d_fp_up_pairs{size_t(D)*LR/2};
    Weights(Pack& p,const Frame& f){const std::string stem="blk."+std::to_string(f.h[4])+"."+(f.h[5]?"hc_ffn_":"hc_attn_");
        down=p.bf16(stem+"down.weight",D,LR);up=p.bf16(stem+"up.weight",LR,D);inject=p.bf16(stem+"inject.weight",D,HC);
        fp_down.resize(down.size());for(size_t i=0;i<down.size();++i)fp_down[i]=lossless_half(down[i]);
        fp_inject.resize(inject.size());for(size_t i=0;i<inject.size();++i)fp_inject[i]=lossless_half(inject[i]);
        fp_up_pairs.resize(up.size()/2);for(int d=0;d<D;++d)for(int k=0;k<LR/2;++k)
            fp_up_pairs[size_t(k)*D+d]=uint32_t(lossless_half(up[size_t(d)*LR+2*k]))|(uint32_t(lossless_half(up[size_t(d)*LR+2*k+1]))<<16);
        d_down.put(down.data(),down.size());d_up.put(up.data(),up.size());d_inject.put(inject.data(),inject.size());
        d_fp_down.put(fp_down.data(),fp_down.size());d_fp_inject.put(fp_inject.data(),fp_inject.size());d_fp_up_pairs.put(fp_up_pairs.data(),fp_up_pairs.size());
        std::printf("{\"kind\":\"weight_format_gate\",\"original_bf16_elements\":%zu,\"fp16_roundtrip_bit_exact_all\":true,\"up_layout\":\"Kpair,D\",\"activation_planes\":[1,2],\"weight_conversion_error\":0}\n",down.size()+up.size()+inject.size());}
};
struct Snapshot {std::array<std::vector<float>,5> f;};
void exact(const Snapshot& a,const Snapshot& b,const char* why){for(int i=0;i<5;++i)need(a.f[i].size()==b.f[i].size()&&std::memcmp(a.f[i].data(),b.f[i].data(),a.f[i].size()*4)==0,why);}
double expanded_operand(float v,bool low) {
    const float h=half_value(half_bits(v));return double(h)+(low?double(half_value(half_bits(v-h))):0.);
}
// Independent scalar FP64 projection reference from original row-major BF16
// weights. It shares no pair packing, K split or lane mapping with GPU code.
// Canonical FP32 R_after/rs are inputs; their own-state/alias gates are separate.
Snapshot projection_reference(const Frame& f,const Weights& w,const Snapshot& canonical,int t,bool low) {
    Snapshot r;r.f={canonical.f[0],std::vector<float>(t*LR),canonical.f[2],std::vector<float>(t*HC),std::vector<float>(t*N)};
    std::vector<float> xn(size_t(t)*D);std::vector<double> x(size_t(t)*D);
    for(int token=0;token<t;++token)for(int c=0;c<HC;++c)for(int k=0;k<N;++k) {
        const size_t i=size_t(token)*D+c*N+k;
        xn[i]=(canonical.f[0][i]*f.f[8][c*N+k])*canonical.f[2][token*HC+c];
        x[i]=expanded_operand(xn[i],low);
    }
    for(int token=0;token<t;++token) {
        for(int row=0;row<PR;++row) {
            if(row>=LR&&!f.h[15])continue;
            const uint16_t* weights=(row<LR?w.down.data()+size_t(row)*D:w.inject.data()+size_t(row-LR)*D);
            double sum=0;for(int k=0;k<D;++k)sum+=double(host_bf16(weights[k]))*x[size_t(token)*D+k];
            if(row<LR){sum*=.25;r.f[1][size_t(token)*LR+row]=float(sum/(1.+std::exp(-sum)));}
            else r.f[3][token*HC+row-LR]=float(sum);
        }
        double lo[LR];for(int k=0;k<LR;++k)lo[k]=expanded_operand(r.f[1][size_t(token)*LR+k],low);
        for(int d=0;d<N;++d) {
            double mixed=0;
            for(int c=0;c<HC;++c) {
                const uint16_t* weights=w.up.data()+size_t(c*N+d)*LR;double sum=0;
                for(int k=0;k<LR;++k)sum+=double(host_bf16(weights[k]))*lo[k];
                mixed+=double(xn[size_t(token)*D+c*N+d])/(1.+std::exp(-sum));
            }
            r.f[4][size_t(token)*N+d]=float(mixed*.25);
        }
    }
    return r;
}

struct Op {
    int mode,T,repeats;Weights& w;hipStream_t stream=nullptr;hipGraph_t graph=nullptr;hipGraphExec_t exec=nullptr;hipEvent_t begin=nullptr,end=nullptr;
    Buffer<float> R{8*D},R_after{8*D},bo{8*N},inj{8*HC},norm{D},xn{2*PlaneElements},part{8*HC*PR},lo{8*LR},rs{8*HC},inject_out{8*HC},mixed{8*N};
    Buffer<unsigned> sync{strata::kernels::kFusedGrSyncWords};Args a{};
    Op(int m,int t,int count,Weights& weights,const Frame& f):mode(m),T(t),repeats(count),w(weights) {
        ck(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking),"HC stream");ck(hipEventCreate(&begin),"HC begin event");ck(hipEventCreate(&end),"HC end event");
        ck(hipMemset(sync.p,0,sync.n*4),"HC sync init");
        ck(hipMemset(inject_out.p,0,inject_out.n*4),"empty inject output init");
        a={R.p,R_after.p,bo.p,inj.p,norm.p,mode?w.d_fp_down.p:w.d_down.p,
            f.h[15]?(mode?w.d_fp_inject.p:w.d_inject.p):nullptr,w.d_fp_up_pairs.p,xn.p,part.p,lo.p,rs.p,inject_out.p,mixed.p,T,unsigned(f.h[14]),f.eps()};
        bind(f);execute();ck(hipStreamSynchronize(stream),"HC eager warm");
        ck(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal),"HC capture begin");for(int i=0;i<repeats;++i)execute();
        ck(hipStreamEndCapture(stream,&graph),"HC capture end");ck(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0),"HC graph instantiate");
    }
    ~Op(){if(stream)(void)hipStreamSynchronize(stream);if(exec)(void)hipGraphExecDestroy(exec);if(graph)(void)hipGraphDestroy(graph);if(begin)(void)hipEventDestroy(begin);if(end)(void)hipEventDestroy(end);if(stream)(void)hipStreamDestroy(stream);}
    void bind(const Frame& f){need(f.h[6]>=T,"actual frame prefix");R.put(f.f[0].data(),T*D);R_after.put(f.f[0].data(),T*D);bo.put(f.f[1].data(),T*N);inj.put(f.f[2].data(),T*HC);norm.put(f.f[8].data(),D);}
    void execute(){if(mode){candidate(a,mode,stream);return;}std::array<strata::kernels::FusedGrArgs,8> q{};
        for(int t=0;t<T;++t){auto& x=q[t];x.R=R.p+size_t(t)*D;x.R_out=R_after.p+size_t(t)*D;x.apply=(a.apply_mask>>t)&1u;x.bo_prev=bo.p+size_t(t)*N;x.inj_prev=inj.p+t*HC;
            x.w_norm=norm.p;x.w_down=w.d_down.p;x.w_up=w.d_up.p;x.w_inject=a.inject;x.eps=a.eps;x.lo=lo.p+t*LR;x.rs=rs.p+t*HC;x.inject_out=inject_out.p+t*HC;x.mixed=mixed.p+t*N;}
        (void)strata::kernels::fused_gr_read_multi(q.data(),T,xn.p,stream,nullptr,0,sync.p);}
    double run(){ck(hipEventRecord(begin,stream),"HC mark begin");ck(hipGraphLaunch(exec,stream),"HC graph replay");ck(hipEventRecord(end,stream),"HC mark end");ck(hipStreamSynchronize(stream),"HC complete drain");float ms=0;ck(hipEventElapsedTime(&ms,begin,end),"HC elapsed");return double(ms)*1000./repeats;}
    Snapshot snapshot()const{Snapshot s;s.f={R_after.get(T*D),lo.get(T*LR),rs.get(T*HC),inject_out.get(T*HC),mixed.get(T*N)};for(const auto& a:s.f)for(float x:a)need(std::isfinite(x),"finite full HC output");return s;}
    void alias_check(const Frame& first,const Frame& second,const Snapshot& expected_a,const Snapshot& expected_b) {
        need(mode==1||mode==2,"candidate alias check");Args alias=a;alias.R_after=R.p;
        hipGraph_t alias_graph=nullptr;hipGraphExec_t alias_exec=nullptr;
        ck(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal),"in-place capture begin");candidate(alias,mode,stream);
        ck(hipStreamEndCapture(stream,&alias_graph),"in-place capture end");
        ck(hipGraphInstantiate(&alias_exec,alias_graph,nullptr,nullptr,0),"in-place graph instantiate");
        for(int i=0;i<3;++i) {
            bind(i==1?second:first);ck(hipGraphLaunch(alias_exec,stream),"in-place graph replay");
            ck(hipStreamSynchronize(stream),"in-place HC drain");
            auto got=snapshot();got.f[0]=R.get(T*D);exact(got,i==1?expected_b:expected_a,"own in-place A/B/A differs");
        }
        bind(first);candidate(alias,mode,stream);ck(hipStreamSynchronize(stream),"in-place eager drain");
        auto got=snapshot();got.f[0]=R.get(T*D);exact(got,expected_a,"own in-place eager/graph differs");
        ck(hipGraphExecDestroy(alias_exec),"in-place graph exec destroy");ck(hipGraphDestroy(alias_graph),"in-place graph destroy");bind(first);
        std::printf("{\"kind\":\"in_place_gate\",\"arm\":\"%s\",\"T\":%d,\"half\":%lld,\"apply_mask\":%u,\"pending_injection_exercised\":%s,\"same_graph_ABA_rebind\":true,\"eager_graph_exact\":true,\"all5_visible_arrays_exact\":true}\n",arm_name(mode),T,(long long)first.h[5],a.apply_mask,(a.apply_mask&((1u<<T)-1u))?"true":"false");
    }
};
double percentile(std::vector<double> x,double q){std::sort(x.begin(),x.end());return x[std::min(x.size()-1,size_t(q*double(x.size()-1)))];}
void errors(const Snapshot& candidate,const Snapshot& selected,int t,int mode,const char* reference,double tolerance) {
    constexpr const char* names[]={"R_after","lo","rs","inject","mixed"};
    for(int i=0;i<5;++i){double absolute=0,scale=0,rms=0;
        for(size_t j=0;j<candidate.f[i].size();++j){need(std::isfinite(candidate.f[i][j])&&std::isfinite(selected.f[i][j]),"finite candidate and independent HC reference");
            const double d=double(candidate.f[i][j])-selected.f[i][j];absolute=std::max(absolute,std::abs(d));scale=std::max(scale,std::abs(double(selected.f[i][j])));rms+=d*d;}
        std::printf("{\"kind\":\"arithmetic_difference\",\"arm\":\"%s\",\"reference\":\"%s\",\"T\":%d,\"array\":\"%s\",\"max_abs\":%.9g,\"reference_max_abs\":%.9g,\"rms\":%.9g,\"max_abs_bound\":%.9g,\"old_target_identity_required\":false}\n",
            arm_name(mode),reference,t,names[i],absolute,scale,std::sqrt(rms/candidate.f[i].size()),tolerance*(1.+scale));
        need(absolute<=tolerance*(1.+scale),"gross HC arithmetic error; component bound is not model quality");
    }
}
__global__ void stamp(unsigned long long* b,int i){b[i]=wall_clock64()*40ull;}
}
namespace strata::kernels {void gpu_stamp(unsigned long long* b,int i,void* stream){stamp<<<1,1,0,reinterpret_cast<hipStream_t>(stream)>>>(b,i);}}

int main(int argc,char** argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        need(argc>=5&&argc<=7,"usage: hc_dot2_planes_probe PACK FRAME_A FRAME_B CYCLES [DEVICE0] [GRAPH_REPEATS32]");
        const int cycles=std::stoi(argv[4]),dev=argc>5?std::stoi(argv[5]):0,repeats=argc>6?std::stoi(argv[6]):32;
        need(cycles>=3&&cycles<=64&&dev>=0&&dev<4&&repeats>=1&&repeats<=80,"bounded HC run");ck(hipSetDevice(dev),"HC device");
        Frame a(argv[2]),b(argv[3]);for(int i:{4,5,6,7,8,9,14,15,16})need(a.h[i]==b.h[i],"matching actual A/B frames");
        need(a.f[8]==b.f[8]&&a.f[0]!=b.f[0],"matching norm and distinct actual residual");
        Pack pack(argv[1]);Weights weights(pack,a);strata::kernels::fused_gr_check();
        std::printf("{\"kind\":\"identity\",\"selected_hc_variant\":%d,\"new_math\":\"lossless-weight-fp16-activation-planes-dot2-f32-v1\",\"activation_planes\":[1,2],\"weight_conversion_error\":0,\"norm_once\":true,\"graph_repeats\":%d,\"complete_norm_down_inject_up_gate_materialization\":true,\"independent_same_input_HC_repeats\":true,\"host_fp64_reference\":\"original row-major BF16 matrices and independently rounded operands; uses candidate FP32 R_after/rs\",\"model_speed_claim\":false}\n",strata::kernels::fused_gr_variant(),repeats);
        std::vector<int> widths=a.h[6]==8?std::vector<int>{2,3,8}:std::vector<int>{int(a.h[6])};
        // Each captured row is evaluated independently at T1. This is a
        // canonical HC operator check, not an independently generated model
        // trajectory. Compare every active row in each batched instantiation.
        std::array<Snapshot,3> canonical;
        for(int mode=1;mode<=2;++mode)for(int row=0;row<a.h[6];++row) {
            const Frame f=a.row(row);Op one(mode,1,1,weights,f);one.run();const auto value=one.snapshot();
            for(int i=0;i<5;++i)canonical[mode].f[i].insert(canonical[mode].f[i].end(),value.f[i].begin(),value.f[i].end());
        }
        for(int t:widths) {
            std::array<std::unique_ptr<Op>,3> op;std::array<Snapshot,3> own;
            for(int mode=0;mode<3;++mode){op[mode]=std::make_unique<Op>(mode,t,repeats,weights,a);op[mode]->run();own[mode]=op[mode]->snapshot();}
            constexpr int capture_array[]={3,4,5,6,7};bool selected_capture_exact=true;
            for(int i=0;i<5;++i)selected_capture_exact=selected_capture_exact&&std::memcmp(own[0].f[i].data(),a.f[capture_array[i]].data(),own[0].f[i].size()*4)==0;
            std::printf("{\"kind\":\"selected_capture_check\",\"T\":%d,\"capture_exact_all_visible_arrays\":%s,\"scope\":\"%s\"}\n",t,selected_capture_exact?"true":"false",t==a.h[6]?"actual captured width":"prefix of actual T8 frame; not actual-width trajectory");
            need(selected_capture_exact,"selected baseline must reproduce original captured HC arrays");
            for(int mode=1;mode<=2;++mode) {
                auto& native=*op[mode];errors(own[mode],own[0],t,mode,"selected-original-BF16",.002);
                const auto reference=projection_reference(a,weights,own[mode],t,mode==2);
                errors(own[mode],reference,t,mode,"independent-FP64-projection-chain",.0002);
                for(int i=0;i<5;++i)need(std::memcmp(canonical[mode].f[i].data(),own[mode].f[i].data(),own[mode].f[i].size()*4)==0,"own row-wise T1/width semantics differs");
                native.bind(b);native.run();const auto own_b=native.snapshot();need(own_b.f[4]!=own[mode].f[4],"changed actual B must change output");
                native.bind(a);native.run();exact(native.snapshot(),own[mode],"own A/B/A differs");
                native.alias_check(a,b,own[mode],own_b);
                native.execute();ck(hipStreamSynchronize(native.stream),"own eager drain");exact(native.snapshot(),own[mode],"own eager/graph differs");
            }
            for(int warm=0;warm<3;++warm)for(auto& arm:op)arm->run();
            std::array<std::vector<double>,3> samples;
            for(int c=0;c<cycles;++c)for(int slot:{0,1,2,2,1,0}) {
                const int mode=(c&1)&&slot?3-slot:slot;const double cost=op[mode]->run();samples[mode].push_back(cost);
                std::printf("{\"kind\":\"sample\",\"T\":%d,\"cycle\":%d,\"arm\":\"%s\",\"complete_HC_us\":%.6f}\n",t,c,arm_name(mode),cost);
            }
            for(int mode=0;mode<3;++mode)exact(op[mode]->snapshot(),own[mode],"timed own output differs");
            for(int mode=1;mode<=2;++mode)std::printf("{\"kind\":\"cost\",\"arm\":\"%s\",\"T\":%d,\"samples_per_arm\":%zu,\"selected_p50_us\":%.6f,\"native_p50_us\":%.6f,\"selected_p95_us\":%.6f,\"native_p95_us\":%.6f,\"ratio\":%.9f,\"own_ABA_eager_graph\":true,\"own_T1_width_exact\":true,\"alias_ABA_exact\":true,\"native_kernels_per_HC\":%d,\"actual_width\":%s}\n",
                arm_name(mode),t,samples[0].size(),percentile(samples[0],.5),percentile(samples[mode],.5),percentile(samples[0],.95),percentile(samples[mode],.95),percentile(samples[mode],.5)/percentile(samples[0],.5),1+2*((t+3)/4),t==a.h[6]?"true":"false");
        }
        std::puts("{\"kind\":\"closure\",\"status\":\"PASS_REAL_HC_DOT2_PLANES_SCREEN\",\"runtime_dispatch_changed\":false,\"AgentOps_qualified\":false}");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"hc_dot2_planes_probe: %s\n",e.what());return 1;}
}
