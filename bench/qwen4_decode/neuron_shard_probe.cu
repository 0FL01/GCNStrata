// Actual native Q4_K/Q5_K MoE discriminator. This is a component, not a TG score.
// Every rank owns 128 intermediate neurons of every expert. Q5_K symbols and
// scales are sliced from original 256-value blocks, never requantized.
#include "ep_common.cuh"
#include "strata/core/qwen4_ep4_exchange.hpp"
#include <cuda_fp16.h>
#include <exception>
#include <numeric>

using namespace qwen4_ep_bench;
namespace {
constexpr int N=2048, NF=512, SH=128, TOP=8;
template<class T> T load(const uint8_t* p) {T x;std::memcpy(&x,p,sizeof x);return x;}
float fp16(uint16_t h) {
    const uint32_t sign=uint32_t(h&0x8000)<<16;uint32_t e=(h>>10)&31,m=h&1023,b;
    if(e==0) {if(!m)b=sign;else {int ee=-14;while(!(m&1024)){m<<=1;--ee;}b=sign|(uint32_t(ee+127)<<23)|((m&1023)<<13);}}
    else if(e==31)b=sign|0x7f800000|(m<<13);
    else b=sign|((e+112)<<23)|(m<<13);
    float f;std::memcpy(&f,&b,4);return f;
}
uint64_t hash_bytes(const void* ptr,size_t n) {
    auto* p=static_cast<const uint8_t*>(ptr);uint64_t h=1469598103934665603ull;
    for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;
}
void scale_min(const uint8_t* block,int group,int& s,int& m) {
    const auto* q=block+4;
    if(group<4){s=q[group]&63;m=q[group+4]&63;}
    else{s=(q[group+4]&15)|((q[group-4]>>6)<<4);m=(q[group+4]>>4)|((q[group]>>6)<<4);}
}
int original_q5(const uint8_t* block,int i) {
    return ((block[48+(i/64)*32+i%32]>>(4*((i/32)&1)))&15)|(((block[16+i%32]>>(i/32))&1)<<4);
}
struct alignas(16) Down128 {
    uint16_t d,minimum;uint8_t scale[4],mins[4],low[64],high[16];uint32_t padding;
};
static_assert(sizeof(Down128)==96);
int packed_q5(const Down128& b,int i) {
    return ((b.low[(i/64)*32+i%32]>>(4*((i/32)&1)))&15)|(((b.high[i%16]>>((i%32/16)*4+i/32))&1)<<4);
}
struct Sliced {
    K::NativeExpertLayout layout;std::vector<uint8_t> bytes;uint64_t checked=0;
    Sliced(const Weights& w,int rank) {
        layout=w.layout;layout.n_ff=SH;layout.up_off=SH*layout.gu_row;layout.down_off=2*layout.up_off;
        layout.d_row=sizeof(Down128);layout.bytes=layout.down_off+N*layout.d_row;layout.tail_off=0;
        bytes.resize(256*layout.bytes,0);
        for(int e=0;e<256;++e){const uint8_t* src=w.blobs.data()+e*w.layout.bytes;auto* dst=bytes.data()+e*layout.bytes;
            std::memcpy(dst,src+rank*SH*w.layout.gu_row,layout.up_off);
            std::memcpy(dst+layout.up_off,src+w.layout.up_off+rank*SH*w.layout.gu_row,layout.up_off);
            for(int row=0;row<N;++row){const uint8_t* orig=src+w.layout.down_off+row*w.layout.d_row+(rank/2)*176;
                Down128 p{};p.d=load<uint16_t>(orig);p.minimum=load<uint16_t>(orig+2);
                for(int g=0;g<4;++g){int s,m;scale_min(orig,(rank%2)*4+g,s,m);p.scale[g]=uint8_t(s);p.mins[g]=uint8_t(m);}
                std::memcpy(p.low,orig+48+(rank%2)*64,64);
                for(int j=0;j<16;++j)p.high[j]=uint8_t(((orig[16+j]>>((rank%2)*4))&15)|(((orig[32+j]>>((rank%2)*4))&15)<<4));
                for(int j=0;j<SH;++j){if(packed_q5(p,j)!=original_q5(orig,(rank%2)*SH+j))fail("original Q5 symbol slice mismatch");++checked;}
                std::memcpy(dst+layout.down_off+row*sizeof p,&p,sizeof p);
            }
        }
    }
};

// Original token-slot destinations make local weighted partials independent of
// the route partition. Slot order is preserved within each expert's group.
__global__ void make_plan(const int32_t* ids,int entries,int mode,int rank,const uint8_t* bank,uint64_t blob,EpPlan* p) {
    if(threadIdx.x)return;int groups=0,rows=0;p->counts[2]=0;
    for(int i=0;i<entries;++i){const int e=ids[i];if(e<0||e>=256){p->counts[2]=1;continue;}
        if(mode==1&&e%4!=rank)continue;bool first=true;for(int j=0;j<i;++j)if(ids[j]==e)first=false;if(!first)continue;
        const int slot=mode==1?e/4:e;p->ptr[groups]=(unsigned long long)(bank+uint64_t(slot)*blob);p->start[groups]=rows;
        for(int j=i;j<entries;++j)if(ids[j]==e){p->dst[rows]=j;p->row[rows]=j;p->tok[rows]=j/TOP;++rows;}++groups;
    }
    p->start[groups]=rows;p->counts[0]=groups;p->counts[1]=rows;p->counts[3]=0;
}
// One physical wave cooperates on the original first-occurrence order. The
// r1 thread0 planner repeatedly read global ids and wrote global metadata in
// quadratic serial loops; this keeps the route census in LDS and assigns one
// expert's row list to each first-occurrence lane. No atomics or host readback.
__global__ void make_plan64(const int32_t* ids,int entries,int mode,int rank,const uint8_t* bank,uint64_t blob,EpPlan* p) {
    __shared__ int route[64],first[64],count[64];
    const int lane=threadIdx.x;route[lane]=lane<entries?ids[lane]:-1;first[lane]=0;count[lane]=0;__syncthreads();
    const int e=route[lane];bool take=lane<entries&&e>=0&&e<256&&(mode!=1||e%4==rank);
    if(take)for(int j=0;j<lane;++j)if(route[j]==e)take=false;
    if(take){first[lane]=1;int n=0;for(int j=lane;j<entries;++j)n+=route[j]==e;count[lane]=n;}
    __syncthreads();
    if(take){int group=0,start=0;for(int j=0;j<lane;++j){group+=first[j];start+=count[j];}
        const int slot=mode==1?e/4:e;p->ptr[group]=(unsigned long long)(bank+uint64_t(slot)*blob);p->start[group]=start;
        for(int j=lane;j<entries;++j)if(route[j]==e){p->dst[start]=j;p->row[start]=j;p->tok[start]=j/TOP;++start;}}
    if(lane==0){int groups=0,rows=0,error=0;for(int j=0;j<entries;++j){groups+=first[j];rows+=count[j];error|=route[j]<0||route[j]>=256;}
        p->start[groups]=rows;p->counts[0]=groups;p->counts[1]=rows;p->counts[2]=error;p->counts[3]=0;}
}
__device__ float half_value(uint16_t h){return __half2float(__ushort_as_half(h));}
__device__ int q5_code(const Down128& b,int i) {
    return ((b.low[(i/64)*32+i%32]>>(4*((i/32)&1)))&15)|(((b.high[i%16]>>((i%32/16)*4+i/32))&1)<<4);
}
// Eight lanes/output, four Q8_1 groups, exactly 128 original down symbols.
// Weights live in registers across all token entries selecting this expert.
template<bool Stride=false>
__global__ void neuron_down(const EpPlan* p,const uint8_t* hq,size_t down_offset,float* out) {
    const int ng=p->counts[0];if(blockIdx.y>=ng)return;
    const int lane=threadIdx.x&7,row=blockIdx.x*32+threadIdx.x/8;
    for(int group=blockIdx.y;group<ng;group+=gridDim.y){
    const auto* b=reinterpret_cast<const Down128*>(reinterpret_cast<const uint8_t*>(p->ptr[group])+down_offset)+row;
    int qw[4];float ds[4],ms[4];
    for(int g=0;g<4;++g){int q=0;for(int j=0;j<4;++j)q|=q5_code(*b,g*32+lane*4+j)<<(j*8);qw[g]=q;
        ds[g]=__fmul_rn(half_value(b->d),float(b->scale[g]));ms[g]=__fmul_rn(half_value(b->minimum),float(b->mins[g]));}
    for(int e=p->start[group];e<p->start[group+1];++e){float sum=0;
        for(int g=0;g<4;++g){const uint8_t* x=hq+(size_t(e)*4+g)*36;const int a=*reinterpret_cast<const int*>(x+4+lane*4);
            const int dot=__dp4a(qw[g],a,0),as=__dp4a(0x01010101,a,0);
            const float dx=half_value(*reinterpret_cast<const uint16_t*>(x));
            sum=__fadd_rn(sum,__fsub_rn(__fmul_rn(__fmul_rn(ds[g],dx),float(dot)),__fmul_rn(__fmul_rn(ms[g],dx),float(as))));
        }
        for(int d=4;d;d>>=1)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,d,8));
        if(lane==0)out[size_t(p->dst[e])*N+row]=sum;
    }
    if constexpr(!Stride)break;
    }
}
__global__ void weighted_partial(const float* parts,const float* w,const int32_t* ids,int t,int mode,int rank,float* out) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t*N)return;const int token=i/N,col=i%N;float sum=0;bool first=true;
    for(int k=0;k<TOP;++k){const int slot=token*TOP+k;if(mode==1&&ids[slot]%4!=rank)continue;
        const float value=parts[size_t(slot)*N+col];sum=first?__fmul_rn(value,w[slot]):__fmaf_rn(value,w[slot],sum);first=false;}
    out[i]=sum;
}
__global__ void add_shared(const float* partial,const float* shared,int n,float* out) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=__fadd_rn(partial[i],shared[i]);
}
struct PhaseEvents {
    int dev=-1;std::array<cudaEvent_t,8> event{};
    ~PhaseEvents(){if(dev>=0){On on(dev);for(auto e:event)if(e)(void)cudaEventDestroy(e);}}
    void init(int d){dev=d;On on(d);for(auto& e:event)ck(cudaEventCreate(&e),"phase event");}
};
constexpr const char* phase_names[7]={"input_quant","route_plan","gate_up","silu","hidden_quant","down","weighted_combine"};
constexpr const char* variant_names[3]={"base","plan64","plan64_grid8"};
struct DeviceArm {
    Shared input;int mode,rank,entries,variant;K::NativeExpertLayout layout;std::vector<uint8_t> bank_bytes;
    Buffer bank,plan,scratch,parts,partial,sum,out;PhaseEvents marks;Graph local,complete,phases;
    DeviceArm(const Frame& f,int m,int r,const Weights& weights,int v):input(f,r),mode(m),rank(r),entries(f.t*TOP),variant(v),layout(weights.layout) {
        if(mode==2){Sliced sliced(weights,rank);layout=sliced.layout;bank_bytes=std::move(sliced.bytes);
            std::printf("{\"kind\":\"lossless_slice\",\"rank\":%d,\"symbols_checked\":%llu,\"bytes\":%zu,\"hash\":\"%016llx\"}\n",rank,
                        (unsigned long long)sliced.checked,bank_bytes.size(),(unsigned long long)hash_bytes(bank_bytes.data(),bank_bytes.size()));}
        else if(mode==1)bank_bytes=weights.rank_bank(4,rank,false);else bank_bytes=weights.blobs;
        bank.init(rank,bank_bytes.size());bank.put(bank_bytes);plan.init(rank,sizeof(EpPlan));
        scratch.init(rank,K::native_expert_scratch_bytes(entries,layout.n_ff));parts.init(rank,size_t(entries)*N*4);
        for(Buffer* b:{&partial,&sum,&out})b->init(rank,size_t(f.t)*N*4);
    }
    void compute() {
        input.quantize();
        if(variant)make_plan64<<<1,64,0,input.stream>>>(input.ids.as<int32_t>(),entries,mode,rank,bank.data,layout.bytes,plan.as<EpPlan>());
        else make_plan<<<1,32,0,input.stream>>>(input.ids.as<int32_t>(),entries,mode,rank,bank.data,layout.bytes,plan.as<EpPlan>());
        const int grid=variant==2?std::min(entries,8):entries;
        auto* p=plan.as<EpPlan>();K::native_expert_set_mode(7,mode==2?1:0);
        K::native_expert_grouped(layout,p->ptr,p->start,p->counts,p->dst,p->tok,entries,entries,
                                 input.q.data,scratch.data,parts.as<float>(),input.stream,grid);
        K::native_expert_set_mode(7,0);
        if(mode==2){const size_t plane=(size_t(entries)*SH*4+255)&~size_t(255);
            if(variant==2)neuron_down<true><<<dim3(N/32,grid),256,0,input.stream>>>(p,scratch.data+3*plane,layout.down_off,parts.as<float>());
            else neuron_down<false><<<dim3(N/32,grid),256,0,input.stream>>>(p,scratch.data+3*plane,layout.down_off,parts.as<float>());}
        if(mode==0)input.combine(parts,out);
        else weighted_partial<<<(input.f.t*N+255)/256,256,0,input.stream>>>(parts.as<float>(),input.w.as<float>(),input.ids.as<int32_t>(),input.f.t,mode,rank,partial.as<float>());
        ck(cudaGetLastError(),"local kernels");
    }
    void make_phases(const char* arm) {
        // Inspect the existing captured linear chain, then insert timestamps
        // around its seven unchanged kernels. Clean graphs stay untouched.
        On on(rank);marks.init(rank);ck(cudaStreamBeginCapture(input.stream,cudaStreamCaptureModeThreadLocal),"phase capture begin");
        compute();cudaGraph_t graph=nullptr;ck(cudaStreamEndCapture(input.stream,&graph),"phase capture end");
        size_t count=0;ck(hipGraphGetNodes(graph,nullptr,&count),"phase node count");if(count!=7)fail("expected seven native local kernel nodes");
        size_t roots=0;ck(hipGraphGetRootNodes(graph,nullptr,&roots),"phase roots");if(roots!=1)fail("expected linear local graph");
        std::array<hipGraphNode_t,7> node{};ck(hipGraphGetRootNodes(graph,node.data(),&roots),"phase root");
        for(int i=0;i<7;++i){hipGraphNodeType type;ck(hipGraphNodeGetType(node[i],&type),"phase node type");if(type!=hipGraphNodeTypeKernel)fail("phase chain contains nonkernel");
            hipKernelNodeParams params{};ck(hipGraphKernelNodeGetParams(node[i],&params),"phase kernel params");
            hipFuncAttributes attributes{};ck(hipFuncGetAttributes(&attributes,params.func),"phase kernel attributes");
            const char* kernel=hipKernelNameRefByPtr(params.func,input.stream);
            std::printf("{\"kind\":\"phase_dispatch\",\"arm\":\"%s\",\"rank\":%d,\"phase\":\"%s\",\"kernel\":%s,\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"registers\":%d,\"static_lds_bytes\":%zu,\"dynamic_lds_bytes\":%u,\"private_bytes\":%zu}\n",
                arm,rank,phase_names[i],json_string(kernel?kernel:"unavailable").c_str(),params.gridDim.x,params.gridDim.y,params.gridDim.z,
                params.blockDim.x,params.blockDim.y,params.blockDim.z,attributes.numRegs,attributes.sharedSizeBytes,params.sharedMemBytes,attributes.localSizeBytes);
            size_t children=0;ck(hipGraphNodeGetDependentNodes(node[i],nullptr,&children),"phase children");
            if(children!=size_t(i==6?0:1))fail("phase graph is not a single chain");
            if(i<6)ck(hipGraphNodeGetDependentNodes(node[i],&node[i+1],&children),"phase child");
        }
        for(int i=0;i<8;++i){hipGraphNode_t stamp=nullptr;ck(hipGraphAddEventRecordNode(&stamp,graph,i?&node[i-1]:nullptr,i?1:0,marks.event[i]),"phase timestamp node");
            if(i<7)ck(hipGraphAddDependencies(graph,&stamp,&node[i],1),"phase timestamp edge");}
        phases.dev=rank;ck(cudaGraphInstantiate(&phases.exec,graph,nullptr,nullptr,0),"instantiate phase graph");ck(cudaGraphDestroy(graph),"destroy phase definition");
    }
    void check_inputs(){input.integrity();bank.equal(bank_bytes.data(),bank_bytes.size(),"native bank");
        for(Buffer* b:{&bank,&plan,&scratch,&parts,&partial,&sum,&out})b->check();}
};
struct Measurement {double host_us=0,gpu_us=0;std::array<double,4> ranks{};};
struct Arm {
    const Frame& frame;int mode,ranks;const char* name;
    std::array<std::unique_ptr<DeviceArm>,4> d;
    // The destructor clears graphs explicitly; exchange then dies before the
    // DeviceArm streams which its destructor drains.
    strata::core::Qwen4EP4Exchange exchange;
    Arm(const Frame& f,int m,const Weights& weights,int variant,bool profile):frame(f),mode(m),ranks(m==0?1:4),name(m==0?"original_owner":m==1?"modulo_ep4":"neuron128_tp4") {
        for(int r=0;r<ranks;++r)d[r]=std::make_unique<DeviceArm>(f,m,r,weights,variant);
        std::string error;
        if(mode){std::array<void*,4> streams;for(int r=0;r<4;++r)streams[r]=d[r]->input.stream;
            if(!exchange.init(streams,f.t,1,error))fail("exchange init: "+error);}
        for(int r=0;r<ranks;++r){auto& a=*d[r];a.local.make(r,a.input.stream,[&]{a.compute();},0);
            a.complete.make(r,a.input.stream,[&]{a.compute();if(mode){
                if(!exchange.record(r,0,f.t,15,a.partial.as<float>(),a.sum.as<float>(),error))fail("exchange record: "+error);
                add_shared<<<(f.t*N+255)/256,256,0,a.input.stream>>>(a.sum.as<float>(),a.input.sh.as<float>(),f.t*N,a.out.as<float>());
                ck(cudaGetLastError(),"shared add");}},0);}
        if(mode&&!exchange.seal(error))fail("exchange seal: "+error);
        if(profile)for(int r=0;r<ranks;++r)d[r]->make_phases(name);
    }
    ~Arm() {
        if(mode&&std::uncaught_exceptions())exchange.cancel();
        bool joined=true;
        for(int r=0;r<ranks;++r){if(cudaSetDevice(r)!=cudaSuccess)joined=false;
            else if(cudaStreamSynchronize(d[r]->input.stream)!=cudaSuccess)joined=false;}
        if(!joined){
            // A failed join cannot prove peers stopped using these operands.
            // Keep graph, bank and stream ownership until process teardown;
            // exchange independently quarantines its arenas on failed join.
            if(mode)exchange.cancel();
            for(auto& arm:d)(void)arm.release();
            std::fprintf(stderr,"neuron_shard_probe: failed join; quarantined device arms until process teardown\n");
            return;
        }
        for(int r=0;r<ranks;++r){On on(r);for(Graph* g:{&d[r]->local,&d[r]->complete,&d[r]->phases})if(g->exec){
            (void)cudaGraphExecDestroy(g->exec);g->exec=nullptr;}}
    }
    Measurement run(bool full,bool profile=false) {
        Measurement result;std::string error;const auto start=std::chrono::steady_clock::now();
        if(mode&&full&&!exchange.begin(error))fail("exchange begin: "+error);
        for(int r=0;r<ranks;++r){On on(r);auto& a=*d[r];ck(cudaEventRecord(a.input.begin,a.input.stream),"timer begin");
            ck(cudaGraphLaunch(profile?a.phases.exec:(full?a.complete.exec:a.local.exec),a.input.stream),"graph launch");ck(cudaEventRecord(a.input.end,a.input.stream),"timer end");}
        if(mode&&full){if(!exchange.finish(error))fail("exchange finish: "+error);}
        else for(int r=0;r<ranks;++r){On on(r);ck(cudaStreamSynchronize(d[r]->input.stream),"drain");}
        result.host_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        for(int r=0;r<ranks;++r){On on(r);float ms;ck(cudaEventElapsedTime(&ms,d[r]->input.begin,d[r]->input.end),"timer read");
            result.ranks[r]=1000.0*ms;result.gpu_us=std::max(result.gpu_us,result.ranks[r]);}
        return result;
    }
    void profile(int sample) {
        const auto whole=run(false,true);
        for(int r=0;r<ranks;++r){On on(r);for(int phase=0;phase<7;++phase){float ms=0;
            ck(cudaEventElapsedTime(&ms,d[r]->marks.event[phase],d[r]->marks.event[phase+1]),"phase elapsed");
            std::printf("{\"kind\":\"phase_timing\",\"sample\":%d,\"actual_tokens\":%d,\"arm\":\"%s\",\"variant\":\"%s\",\"rank\":%d,\"phase\":\"%s\",\"gpu_us\":%.3f,\"instrumented_graph_gpu_us\":%.3f}\n",
                sample,frame.t,name,variant_names[d[r]->variant],r,phase_names[phase],1000.0*ms,whole.ranks[r]);}}
    }
    void print_routes() {
        for(int r=0;r<ranks;++r){const auto bytes=d[r]->plan.get();auto p=load<EpPlan>(bytes.data());
            if(p.counts[2]||p.counts[0]<0||p.counts[1]<0)fail("route plan invalid");
            int groups=0,rows=0;std::array<bool,256> seen{};
            for(int i=0;i<frame.t*TOP;++i){const int e=frame.ids[i];if((mode==1&&e%4!=r)||seen[e])continue;seen[e]=true;
                const int slot=mode==1?e/4:e;
                if(p.start[groups]!=rows||p.ptr[groups]!=(unsigned long long)(d[r]->bank.data+size_t(slot)*d[r]->layout.bytes))fail("plan pointer/start oracle");
                for(int j=i;j<frame.t*TOP;++j)if(frame.ids[j]==e){if(p.dst[rows]!=j||p.row[rows]!=j||p.tok[rows]!=j/TOP)fail("plan row oracle");++rows;}
                ++groups;}
            if(p.counts[0]!=groups||p.counts[1]!=rows||p.start[groups]!=rows)fail("plan count oracle");
            std::printf("{\"kind\":\"route_plan\",\"arm\":\"%s\",\"rank\":%d,\"groups\":%d,\"entries\":%d,\"local_neurons\":%lld}\n",name,r,p.counts[0],p.counts[1],(long long)d[r]->layout.n_ff);}
    }
    void deterministic() {
        run(true);std::array<std::vector<uint8_t>,4> expected;
        for(int r=0;r<ranks;++r)expected[r]=d[r]->out.get();
        for(int repeat=0;repeat<3;++repeat){run(true);for(int r=0;r<ranks;++r)if(d[r]->out.get()!=expected[r])fail(std::string(name)+" repeat mismatch");}
        std::vector<float> alternate=frame.x;for(float& x:alternate)x=-0.75f*x;
        for(int r=0;r<ranks;++r)d[r]->input.x.put(alternate);run(true);
        if(d[0]->out.get()==expected[0])fail(std::string(name)+" A/B input mutation had no effect");
        for(int r=0;r<ranks;++r)d[r]->input.x.put(frame.x);run(true);
        for(int r=0;r<ranks;++r){if(d[r]->out.get()!=expected[r])fail(std::string(name)+" A/B/A mismatch");
            if(mode&&expected[r]!=expected[0])fail("rank output mismatch");}
        std::printf("{\"kind\":\"determinism\",\"arm\":\"%s\",\"repeat_exact\":true,\"aba_exact\":true,\"all_ranks_exact\":true,\"hash\":\"%016llx\"}\n",name,
                    (unsigned long long)hash_bytes(expected[0].data(),expected[0].size()));
    }
};
void compare_numerical(const Buffer& actual,const std::vector<float>& reference,const char* label) {
    const auto a=actual.get();double err2=0,ref2=0,max_abs=0,max_ref=0;
    for(size_t i=0;i<reference.size();++i){const float x=load<float>(a.data()+i*4);if(!std::isfinite(x))fail(std::string(label)+" nonfinite");
        const double e=double(x)-reference[i];err2+=e*e;ref2+=double(reference[i])*reference[i];max_abs=std::max(max_abs,std::abs(e));max_ref=std::max(max_ref,std::abs(double(reference[i])));}
    const double nrmse=std::sqrt(err2/std::max(ref2,1e-30));
    std::printf("{\"kind\":\"numeric\",\"label\":%s,\"nrmse\":%.9g,\"max_abs\":%.9g,\"max_ref\":%.9g}\n",json_string(label).c_str(),nrmse,max_abs,max_ref);
    if(nrmse>2e-5||max_abs>2e-4*std::max(1.0,max_ref))fail(std::string(label)+" numeric gate");
}
// Original 256-block decoder is deliberately independent of the packed GPU
// decoder. It tests original weights with the actual locally quantized hidden.
void verify_neuron(const Weights& w,Arm& owner,Arm& neuron) {
    const int entries=owner.frame.t*TOP;const size_t full_plane=(size_t(entries)*NF*4+255)&~size_t(255);
    const auto original_scratch=owner.d[0]->scratch.get();const auto pbytes=owner.d[0]->plan.get();const auto plan=load<EpPlan>(pbytes.data());
    for(int r=0;r<4;++r){auto& a=*neuron.d[r];const auto local=a.scratch.get();const auto lpbytes=a.plan.get();const auto lp=load<EpPlan>(lpbytes.data());
        if(lp.counts[0]!=plan.counts[0]||lp.counts[1]!=entries)fail("neuron route inventory mismatch");
        const size_t plane=(size_t(entries)*SH*4+255)&~size_t(255);
        for(int e=0;e<entries;++e){if(lp.dst[e]!=plan.dst[e]||lp.tok[e]!=plan.tok[e])fail("neuron entry order mismatch");
            for(int role=0;role<3;++role)if(std::memcmp(local.data()+role*plane+size_t(e)*SH*4,
                original_scratch.data()+role*full_plane+(size_t(e)*NF+r*SH)*4,SH*4))fail("native GU/SiLU slice differs from original");
            if(std::memcmp(local.data()+3*plane+size_t(e)*4*36,original_scratch.data()+3*full_plane+(size_t(e)*16+r*4)*36,4*36))fail("native Q8 activation slice differs");}
        std::vector<float> reference(size_t(entries)*N,0);
        for(int e=0;e<entries;++e){const int slot=plan.dst[e],expert=owner.frame.ids[slot];const uint8_t* hq=local.data()+3*plane+size_t(e)*4*36;
            const uint8_t* blob=w.blobs.data()+size_t(expert)*w.layout.bytes;
            for(int row=0;row<N;++row){const uint8_t* block=blob+w.layout.down_off+size_t(row)*w.layout.d_row+(r/2)*176;double sum=0;
                for(int i=0;i<SH;++i){int s,m;scale_min(block,(r%2)*4+i/32,s,m);const int q=original_q5(block,(r%2)*SH+i);
                    const uint8_t* x=hq+(i/32)*36;const int8_t ax=load<int8_t>(x+4+i%32);
                    sum+=(double(fp16(load<uint16_t>(block)))*s*q-double(fp16(load<uint16_t>(block+2)))*m)*double(fp16(load<uint16_t>(x)))*ax;}
                reference[size_t(slot)*N+row]=float(sum);}
        }
        compare_numerical(a.parts,reference,("original_q5_scalar_rank"+std::to_string(r)).c_str());
    }
    // Full result uses this architecture's fixed rank tree, followed by shared
    // once. CPU volatile additions prevent compiler contraction/reassociation.
    std::array<std::vector<uint8_t>,4> partial;
    for(int r=0;r<4;++r)partial[r]=neuron.d[r]->partial.get();
    std::vector<float> expected(size_t(owner.frame.t)*N);
    for(size_t i=0;i<expected.size();++i){volatile float lo=load<float>(partial[0].data()+i*4)+load<float>(partial[1].data()+i*4);
        volatile float hi=load<float>(partial[2].data()+i*4)+load<float>(partial[3].data()+i*4);volatile float total=lo+hi;
        volatile float value=total+owner.frame.shared[i];expected[i]=value;}
    for(int r=0;r<4;++r)require_exact(neuron.d[r]->out,expected,"neuron_ranktree_plus_shared");
    compare_numerical(neuron.d[0]->out,owner.frame.output,"neuron_vs_captured_original");
}
void sample(const char* pair,int cycle,int order,Arm& arm,bool full) {
    const auto m=arm.run(full);
    std::printf("{\"kind\":\"timing\",\"pair\":\"%s\",\"cycle\":%d,\"order\":%d,\"arm\":\"%s\",\"variant\":\"%s\",\"scope\":\"%s\",\"host_us\":%.3f,\"max_gpu_us\":%.3f,\"rank_gpu_us\":[%.3f,%.3f,%.3f,%.3f]}\n",
        pair,cycle,order,arm.name,variant_names[arm.d[0]->variant],full?"full_one_output_reduce":"local_compute",m.host_us,m.gpu_us,m.ranks[0],m.ranks[1],m.ranks[2],m.ranks[3]);
}
void paired(Arm& baseline,Arm& candidate,int cycles,bool full) {
    for(int warm=0;warm<3;++warm){baseline.run(full);candidate.run(full);}
    for(int cycle=0;cycle<cycles;++cycle){sample(baseline.name,cycle,0,baseline,full);sample(baseline.name,cycle,1,candidate,full);
        sample(baseline.name,cycle,2,candidate,full);sample(baseline.name,cycle,3,baseline,full);}
}
} // namespace
int main(int argc,char** argv) {
    try {
        if(argc!=6)fail("usage: neuron_shard_probe GGUF_CSV ACTUAL_CAPTURE_CSV CYCLES base|plan64|plan64_grid8 clean|phases");
        const int cycles=number(argv[3],1,1000);
        int variant=-1;for(int v=0;v<3;++v)if(std::string(argv[4])==variant_names[v])variant=v;
        if(variant<0)fail("unknown kernel variant");const bool profile=std::string(argv[5])=="phases";
        if(!profile&&std::string(argv[5])!="clean")fail("unknown timing mode");
        std::printf("{\"kind\":\"configuration\",\"variant\":\"%s\",\"timing_mode\":\"%s\",\"phase_graph_instrumented\":%s}\n",variant_names[variant],argv[5],profile?"true":"false");
        // These dispatch overrides could invalidate the GU-only view or the
        // parity oracle. The benchmark supplies its own mode7 phase explicitly.
        for(const char* key:{"STRATA_EXPERT_V2","STRATA_EXPERT_V2K","STRATA_EXP_MODE","STRATA_GROUPED_V1","STRATA_EXPDEC","STRATA_TSUM",
                            "STRATA_HIP_SWIGLU_FUSED","STRATA_Q4_KQUANT_REUSE","STRATA_QWEN4_KQUANT_REUSE","STRATA_LEGACY_EXP"})
            if(const char* value=std::getenv(key);value&&*value)fail(std::string("unset dispatch override: ")+key);
        K::native_grouped_set_v1(false);K::native_expert_set_mode(7,0);
        int devices=0;ck(cudaGetDeviceCount(&devices),"device count");if(devices!=4)fail("exactly four visible devices required");
        for(int r=0;r<4;++r){cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,r),"device properties");
            if(std::string(p.gcnArchName).find("gfx906")==std::string::npos)fail("gfx906 required");
            std::printf("{\"kind\":\"device\",\"rank\":%d,\"name\":%s,\"arch\":%s}\n",r,json_string(p.name).c_str(),json_string(p.gcnArchName).c_str());}
        Weights weights(argv[1],10);if(weights.layout.gu_type!=12||weights.layout.d_type!=13)fail("layer10 actual Q4_K GU / Q5_K down required");
        std::printf("{\"kind\":\"weights\",\"layer\":10,\"bytes\":%zu,\"hash\":\"%016llx\",\"gu_type\":12,\"down_type\":13,\"mode\":7}\n",
            weights.blobs.size(),(unsigned long long)hash_bytes(weights.blobs.data(),weights.blobs.size()));
        for(const auto& path:split(argv[2])){
            Frame frame(path.c_str());if(frame.layer!=10||frame.h[12]!=65536)fail("actual layer10 all-resident, already-gated shared capture required");
            std::printf("{\"kind\":\"capacity\",\"capture_capacity_tokens\":%lld,\"probe_capacity_tokens\":%d,\"matched_all_arms\":true}\n",(long long)frame.h[10],frame.t);
            std::printf("{\"kind\":\"fixture\",\"path\":%s,\"actual_tokens\":%d,\"x_hash\":\"%016llx\",\"route_hash\":\"%016llx\",\"original_gu_row_bytes\":%zu,\"original_down_row_bytes\":%zu,\"input_placement\":\"already_replicated\",\"timed\":\"quantize_plan_gu_silu_q8_down_weighted_ranktree_shared\",\"not_included\":\"upstream_input_replication_shared_expert_matmul\"}\n",
                json_string(path).c_str(),frame.t,(unsigned long long)hash_bytes(frame.x.data(),frame.x.size()*4),
                (unsigned long long)hash_bytes(frame.ids.data(),frame.ids.size()*4),weights.layout.gu_row,weights.layout.d_row);
            Arm owner(frame,0,weights,variant,profile),ep(frame,1,weights,variant,profile),neuron(frame,2,weights,variant,profile);
            for(Arm* arm:{&owner,&ep,&neuron}){arm->deterministic();arm->print_routes();}
            require_exact(owner.d[0]->out,frame.output,"original_owner_vs_capture");
            compare_numerical(ep.d[0]->out,frame.output,"modulo_ep4_vs_capture");
            verify_neuron(weights,owner,neuron);
            if(profile){for(int warm=0;warm<3;++warm)for(Arm* arm:{&owner,&ep,&neuron})arm->run(false,true);
                for(int sample=0;sample<cycles;++sample)for(Arm* arm:{&owner,&ep,&neuron})arm->profile(sample);}
            else for(bool full:{true,false}){paired(owner,neuron,cycles,full);paired(ep,neuron,cycles,full);}
            // Timing must not corrupt data, change its trajectory, or reuse a
            // stale mailbox. Repeat the numerical gate after all graph replays.
            owner.run(true);ep.run(true);neuron.run(true);verify_neuron(weights,owner,neuron);
            require_exact(owner.d[0]->out,frame.output,"original_owner_post_timing");
            for(Arm* arm:{&owner,&ep,&neuron})for(int r=0;r<arm->ranks;++r)arm->d[r]->check_inputs();
            std::printf("{\"kind\":\"fixture_pass\",\"actual_tokens\":%d,\"cycles\":%d}\n",frame.t,cycles);
        }
        std::puts("{\"kind\":\"pass\",\"scope\":\"actual_weight_component_only\"}");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"neuron_shard_probe: %s\n",e.what());return 1;}
}
