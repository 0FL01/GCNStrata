// Bench-only Qwen4 fc_hidden: four independent nc8 groups, exact stock wave64 math.
// Usage: qwen4_mtp_hidden_probe MTP_PACK NORMALIZED_HN_F32 [samples=9] [device=0]
//        [CAPTURED_H2_F32]
// Raw activations are32x2048 float32, token-major then HC-major, no header.
// This target is never linked into strata. No runtime graph/tail/KV policy is changed.
#include "mtp_hidden_shadow.cuh"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace K=strata::kernels;
namespace D=strata::kernels::mtp_hidden_probe_detail;
namespace {
constexpr int N=2048, NC=8, GROUPS=4, ROWS=NC*GROUPS, REPLAYS=64;
constexpr size_t VALUES=size_t(N)*ROWS, QROW=size_t(N/32)*36, QBYTES=ROWS*QROW;
constexpr size_t WBYTES=size_t(N)*N/32*34, GUARD=32;

void ck(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool value,const char* msg) { if(!value) throw std::runtime_error(msg); }
template<class T> T* allocate(size_t count) {
    T* p=nullptr;ck(cudaMalloc((void**)&p,count*sizeof(T)));return p;
}
std::vector<uint8_t> bytes(const std::string& path,size_t expected) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    require(bool(f),"cannot open input");
    require(f.tellg()==std::streamoff(expected),"input extent mismatch");
    f.seekg(0);std::vector<uint8_t> b(expected);
    require(bool(f.read((char*)b.data(),std::streamsize(expected))),"truncated input");return b;
}
uint64_t fingerprint(const void* data,size_t size) {
    const auto* p=(const uint8_t*)data;uint64_t v=14695981039346656037ull;
    for(size_t i=0;i<size;i++){v^=p[i];v*=1099511628211ull;}return v;
}
std::vector<uint8_t> weights(const std::string& pack) {
    std::ifstream idx(pack+"/dense.txt");require(bool(idx),"cannot open dense.txt");
    std::string line;bool found=false;uint64_t offset=0,count=0;
    while(std::getline(idx,line)) {
        std::istringstream in(line);std::string name,kind,extra;int64_t rows,cols;uint64_t off,len;
        if(!(in>>name))continue;
        require(bool(in>>kind>>rows>>cols>>off>>len)&&!(in>>extra),"malformed dense index");
        if(name!="fc_hidden.weight")continue;
        require(!found,"duplicate fc_hidden tensor");found=true;
        require(kind=="q8_0"&&rows==N&&cols==N&&len==WBYTES,"fc_hidden must be native Q8_0 2048x2048");
        offset=off;count=len;
    }
    require(found,"missing fc_hidden.weight");
    std::ifstream bin(pack+"/dense.bin",std::ios::binary|std::ios::ate);require(bool(bin),"cannot open dense.bin");
    const auto extent=bin.tellg();require(extent>=0&&offset<=uint64_t(extent)&&count<=uint64_t(extent)-offset,"tensor outside dense.bin");
    bin.seekg(std::streamoff(offset));std::vector<uint8_t> b(count);
    require(bool(bin.read((char*)b.data(),std::streamsize(count))),"truncated weight tensor");
    for(size_t i=0;i<b.size();i+=34) {
        uint16_t scale;std::memcpy(&scale,b.data()+i,2);
        require((scale&0x7c00)!=0x7c00,"nonfinite Q8_0 weight scale");
    }
    return b;
}
struct Comparison {
    size_t different=0,nonfinite=0;
    bool exact()const{return different==0&&nonfinite==0;}
};
Comparison compare(const std::vector<float>& x,const std::vector<float>& ref) {
    require(x.size()==ref.size(),"oracle extent mismatch");Comparison c;
    for(size_t i=0;i<x.size();i++) {
        c.different+=std::memcmp(&x[i],&ref[i],sizeof(float))!=0;
        c.nonfinite+=!std::isfinite(x[i]);
    }
    return c;
}

struct Buffers {
    void* w=nullptr;
    float* input=nullptr;
    uint8_t* q=nullptr;
    uint8_t* reuse_q=nullptr;
    float* output_base=nullptr;
    float* y()const{return output_base+GUARD;}
    explicit Buffers(const std::vector<uint8_t>& wb,const std::vector<uint8_t>& input_bytes) {
        w=allocate<uint8_t>(WBYTES);input=allocate<float>(VALUES);
        q=allocate<uint8_t>(QBYTES);reuse_q=allocate<uint8_t>(NC*QROW);
        output_base=allocate<float>(VALUES+2*GUARD);
        ck(cudaMemcpy(w,wb.data(),WBYTES,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(input,input_bytes.data(),input_bytes.size(),cudaMemcpyHostToDevice));
    }
    ~Buffers(){cudaFree(output_base);cudaFree(reuse_q);cudaFree(q);cudaFree(input);cudaFree(w);}
    void poison(cudaStream_t s) {
        ck(cudaMemsetAsync(output_base,0xff,(VALUES+2*GUARD)*sizeof(float),s));
        ck(cudaMemsetAsync(q,0xa5,QBYTES,s));
    }
    std::vector<float> download()const {
        std::vector<uint32_t> all(VALUES+2*GUARD);
        ck(cudaMemcpy(all.data(),output_base,all.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
        for(size_t i=0;i<GUARD;i++)require(all[i]==0xffffffffu&&all[VALUES+GUARD+i]==0xffffffffu,"output guard overwritten");
        std::vector<float> out(VALUES);std::memcpy(out.data(),all.data()+GUARD,VALUES*sizeof(float));return out;
    }
    std::vector<uint8_t> quant_download()const {
        std::vector<uint8_t> out(QBYTES);ck(cudaMemcpy(out.data(),q,out.size(),cudaMemcpyDeviceToHost));return out;
    }
};

enum Mode { SerialReuse,ExpandedSerial,BatchGrouped,BatchInterleaved,AllQuantGrouped,AllQuantInterleaved,
            GemmSerial,GemmGrouped,GemmInterleaved,QuantSerial,QuantAll };
const char* names[]={"chain_serial_reuse","chain_expanded_serial","chain_batch_grouped","chain_batch_interleaved",
    "chain_quant32_batch_grouped","chain_quant32_batch_interleaved","gemm_serial4","gemm_batch_grouped",
    "gemm_batch_interleaved","quant_serial4","quant_all32"};
bool quant_only(Mode m){return m==QuantSerial||m==QuantAll;}
bool gemm_only(Mode m){return m>=GemmSerial&&m<=GemmInterleaved;}
void quant_serial(Buffers& b,cudaStream_t s) {
    for(int g=0;g<GROUPS;g++)K::native_quantize_q8_1(b.input+size_t(g)*NC*N,b.q+size_t(g)*NC*QROW,N,NC,s);
}
void quant_all(Buffers& b,cudaStream_t s) {
    // Copy of stock quant kernel. Four NC8 calls concatenate on32-value blocks;
    // n_total changes grid extent only. No public native API validation is bypassed.
    D::quantize_all_rows_kernel<<<VALUES/256,256,0,s>>>(b.input,(D::Q81Block*)b.q,int(VALUES));
    ck(cudaGetLastError());
}
template<bool Interleaved> void batched(Buffers& b,cudaStream_t s) {
    using F=D::SmallTraits<D::Q80Block,8>;
    const dim3 grid=Interleaved?dim3(GROUPS,N/4):dim3(N/4,GROUPS);
    D::batched_nc8_wave_kernel<F,NC,1,Interleaved><<<grid,256,0,s>>>((const D::Q80Block*)b.w,
        (const D::Q81Block*)b.q,b.y(),N,N,N);
    ck(cudaGetLastError());
}
void gemm_serial(Buffers& b,cudaStream_t s) {
    for(int g=0;g<GROUPS;g++)K::native_mmvq(8,b.w,b.q+size_t(g)*NC*QROW,b.y()+size_t(g)*NC*N,N,N,NC,s);
}
void call(Mode m,Buffers& b,cudaStream_t s) {
    if(m==SerialReuse||m==ExpandedSerial) {
        for(int g=0;g<GROUPS;g++) {
            auto* q=m==SerialReuse?b.reuse_q:b.q+size_t(g)*NC*QROW;
            K::native_quantize_q8_1(b.input+size_t(g)*NC*N,q,N,NC,s);
            K::native_mmvq(8,b.w,q,b.y()+size_t(g)*NC*N,N,N,NC,s);
        }
        return;
    }
    if(!gemm_only(m)) {
        if(m==AllQuantGrouped||m==AllQuantInterleaved||m==QuantAll)quant_all(b,s);
        else quant_serial(b,s);
    }
    if(quant_only(m))return;
    if(m==GemmSerial)gemm_serial(b,s);
    else if(m==BatchInterleaved||m==AllQuantInterleaved||m==GemmInterleaved)batched<true>(b,s);
    else batched<false>(b,s);
}
int nodes_per_call(Mode m) {
    if(m==SerialReuse||m==ExpandedSerial)return 8;
    if(m==BatchGrouped||m==BatchInterleaved)return 5;
    if(m==AllQuantGrouped||m==AllQuantInterleaved)return 2;
    if(m==GemmSerial||m==QuantSerial)return 4;
    return 1;
}
struct Graph {
    cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;Mode mode;size_t nodes=0;
    std::vector<float> times;
    Graph(Mode m,Buffers& b,cudaStream_t s):mode(m) {
        call(m,b,s);ck(cudaStreamSynchronize(s)); // resolve stock lazy dispatch before capture
        ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<REPLAYS;i++)call(m,b,s);
        ck(cudaStreamEndCapture(s,&graph));
        ck(cudaGraphGetNodes(graph,nullptr,&nodes));
        require(nodes==size_t(nodes_per_call(m)*REPLAYS),"unexpected captured node count");
        ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    }
    ~Graph(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);}
    void run(cudaStream_t s){ck(cudaGraphLaunch(exec,s));}
};

void validate(Mode m,Buffers& b,cudaStream_t s,const std::vector<float>& ref,const std::vector<uint8_t>& qref) {
    b.poison(s);
    if(gemm_only(m))quant_serial(b,s);
    call(m,b,s);ck(cudaStreamSynchronize(s));
    if(!quant_only(m))require(compare(b.download(),ref).exact(),"float output parity failed");
    if(m!=SerialReuse)require(b.quant_download()==qref,"Q8_1 byte parity failed");
}
void validate_graph(Graph& g,Buffers& b,cudaStream_t s,const std::vector<float>& ref,const std::vector<uint8_t>& qref) {
    b.poison(s);
    if(gemm_only(g.mode))quant_serial(b,s);
    g.run(s);ck(cudaStreamSynchronize(s));
    if(!quant_only(g.mode))require(compare(b.download(),ref).exact(),"graph float output parity failed");
    if(g.mode!=SerialReuse)require(b.quant_download()==qref,"graph Q8_1 byte parity failed");
}
void resource(bool interleaved) {
    using F=D::SmallTraits<D::Q80Block,8>;hipFuncAttributes a{};
    if(interleaved)ck(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(D::batched_nc8_wave_kernel<F,NC,1,true>)));
    else ck(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(D::batched_nc8_wave_kernel<F,NC,1,false>)));
    std::printf("{\"kind\":\"resource\",\"interleaved\":%s,\"vgpr_reported\":%d,\"local_bytes\":%zu,\"shared_bytes\":%zu,\"threads\":256,\"ctas\":2048}\n",
        interleaved?"true":"false",a.numRegs,a.localSizeBytes,a.sharedSizeBytes);
}
} // namespace

int main(int argc,char** argv) {
    try {
        require(argc>=3&&argc<=6,"usage: probe MTP_PACK NORMALIZED_HN_F32 [samples=9] [device=0] [CAPTURED_H2_F32]");
        const int samples=argc>3?std::stoi(argv[3]):9,device=argc>4?std::stoi(argv[4]):0;
        require(samples>=3&&samples<=101&&device>=0,"invalid samples/device");
        for(const char* key:{"STRATA_MMVQ_WAVE","STRATA_MMVQ_WAVE_LDS"}) {
            const char* e=std::getenv(key);if(!e)continue;
            require(std::strcmp(e,std::strcmp(key,"STRATA_MMVQ_WAVE")==0?"1":"0")==0,"probe requires default wave64 without LDS");
        }
        require(K::native_mmvq_multi_exact(),"exact native layout required");
        ck(cudaSetDevice(device));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device));
        require(prop.warpSize==64&&K::gfx_arch_is(prop.gcnArchName,"gfx906"),"gfx906 wave64 required");
        auto wb=weights(argv[1]);auto xb=bytes(argv[2],VALUES*sizeof(float));
        size_t nonzero=0;
        for(size_t i=0;i<VALUES;i++){float v;std::memcpy(&v,xb.data()+i*4,4);require(std::isfinite(v),"nonfinite hidden input");nonzero+=v!=0.0f;}
        require(nonzero>0,"all-zero input is not an informative actual-input probe");
        cudaStream_t stream=nullptr;ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        Buffers b(wb,xb);b.poison(stream);quant_serial(b,stream);gemm_serial(b,stream);ck(cudaStreamSynchronize(stream));
        const auto ref=b.download();const auto qref=b.quant_download();require(compare(ref,ref).exact(),"nonfinite reference output");
        // Strong second stock oracle: each column alone has the same wave/K order.
        b.poison(stream);ck(cudaMemcpyAsync(b.q,qref.data(),QBYTES,cudaMemcpyHostToDevice,stream));
        for(int c=0;c<ROWS;c++)K::native_mmvq(8,b.w,b.q+size_t(c)*QROW,b.y()+size_t(c)*N,N,N,1,stream);
        ck(cudaStreamSynchronize(stream));require(compare(b.download(),ref).exact(),"stock nc1/nc8 oracle differs");
        auto corrupt=ref;uint32_t bits0;std::memcpy(&bits0,&corrupt[VALUES/2],4);bits0^=1;std::memcpy(&corrupt[VALUES/2],&bits0,4);
        require(!compare(corrupt,ref).exact(),"negative oracle control did not reject corruption");
        bool captured=false;
        if(argc==6){auto raw=bytes(argv[5],VALUES*sizeof(float));std::vector<float> expected(VALUES);std::memcpy(expected.data(),raw.data(),raw.size());require(compare(ref,expected).exact(),"captured runtime h2 does not match stock oracle");captured=true;}
        std::printf("{\"kind\":\"identity\",\"scope\":\"MICRO_ONLY\",\"type\":8,\"K\":2048,\"N\":2048,\"nc\":8,\"groups\":4,\"Xq_old_bytes\":18432,\"Xq_new_bytes\":73728,\"weights_fnv1a64\":\"%016llx\",\"hn_fnv1a64\":\"%016llx\",\"runtime_h2_compared\":%s,\"source_math_pin\":\"51e1ec894ad97e1f82776d9d496d87be9114acdff5fc6ad4c235685b3c10a579\"}\n",
            (unsigned long long)fingerprint(wb.data(),wb.size()),(unsigned long long)fingerprint(xb.data(),xb.size()),captured?"true":"false");
        resource(false);resource(true);
        std::vector<Graph*> graphs;
        for(int i=SerialReuse;i<=QuantAll;i++) {
            auto mode=Mode(i);validate(mode,b,stream,ref,qref);
            graphs.push_back(new Graph(mode,b,stream));
            validate_graph(*graphs.back(),b,stream,ref,qref);
        }
        for(auto* g:graphs)for(int j=0;j<3;j++)g->run(stream);
        ck(cudaStreamSynchronize(stream));cudaEvent_t begin,end;ck(cudaEventCreate(&begin));ck(cudaEventCreate(&end));
        for(int r=0;r<samples;r++) {
            for(size_t i=0;i<graphs.size();i++) {
                auto* g=graphs[(r&1)?graphs.size()-1-i:i];
                ck(cudaEventRecord(begin,stream));g->run(stream);ck(cudaEventRecord(end,stream));ck(cudaEventSynchronize(end));
                float elapsed;ck(cudaEventElapsedTime(&elapsed,begin,end));g->times.push_back(elapsed/REPLAYS);
            }
        }
        for(auto* g:graphs) {
            validate_graph(*g,b,stream,ref,qref);auto sorted=g->times;std::sort(sorted.begin(),sorted.end());
            std::printf("{\"kind\":\"result\",\"mode\":\"%s\",\"nodes_per_call\":%d,\"serial_calls_per_graph\":%d,\"samples\":%d,\"median_ms\":%.9g,\"min_ms\":%.9g,\"max_ms\":%.9g,\"parity\":\"BITWISE\",\"sample_ms\":[",
                names[g->mode],nodes_per_call(g->mode),REPLAYS,samples,sorted[sorted.size()/2],sorted.front(),sorted.back());
            for(size_t i=0;i<g->times.size();i++) {
                std::printf("%s%.9g",i?",":"",g->times[i]);
            }
            std::puts("]}");
            delete g;
        }
        ck(cudaEventDestroy(begin));ck(cudaEventDestroy(end));ck(cudaStreamDestroy(stream));
        std::puts("{\"kind\":\"status\",\"status\":\"MICRO_BITWISE_PASS\",\"e2e_claim\":false}");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"mtp_hidden_probe: %s\n",e.what());return 1;}
}
