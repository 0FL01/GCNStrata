// Actual-weight fused-neuron component. No serving dispatch is changed.
// Reuse the reviewed P1 fixture/packers and K1/K16 exchange/lifetime machinery.
#define STRATA_NEURON_CHAIN_NO_MAIN
#include "neuron_shard_chain_probe.cu"
#include "strata/kernels/q8_1_finite.hpp"

namespace {
struct alignas(4) FusedQ8 {half2 ds;int8_t qs[32];};
static_assert(sizeof(FusedQ8)==36&&offsetof(FusedQ8,qs)==4);

// Same per-row logical32 Q4_K terms as native mode7's Q4 fallback. Gate and
// up are paired for one neuron; token grouping is deliberately removed here.
__device__ __forceinline__ float fused_q4_term(const uint8_t* row,const FusedQ8* x,int k) {
    const int block=k/16,part=k%16,group=2*(part/4),lane4=part%4;
    const uint8_t* b=row+block*144;const auto* sc=reinterpret_cast<const uint16_t*>(b+4);
    const int j=group/2,jm=j&1;
    const uint32_t s0=sc[jm],s2=sc[jm+2],s4=sc[jm+4],hi=uint32_t(-int(j>=2));
    const uint32_t scales=((s0&0x3f3f)&~hi)|(((s4&0x0f0f)|((s0&0xc0c0)>>2))&hi);
    const uint32_t mins=((s2&0x3f3f)&~hi)|((((s4>>4)&0x0f0f)|((s2&0xc0c0)>>2))&hi);
    const auto* q4=reinterpret_cast<const int*>(b+16+16*group+4*lane4);
    const int v0=q4[0],v1=q4[4];float sd=0,sm=0;
#pragma unroll
    for(int h=0;h<2;++h){const FusedQ8& ax=x[block*8+group+h];
        const auto* q8=reinterpret_cast<const int*>(ax.qs)+lane4;
        const int u0=q8[0],u1=q8[4];
        const int dot=__dp4a((v1>>(4*h))&0x0f0f0f0f,u1,__dp4a((v0>>(4*h))&0x0f0f0f0f,u0,0));
        const int sum=__dp4a(0x01010101,u1,__dp4a(0x01010101,u0,0));
        const float dx=__low2float(ax.ds);
        sd+=dx*(dot*int((scales>>(8*h))&255));sm+=dx*(sum*int((mins>>(8*h))&255));
    }
    return half_value(*reinterpret_cast<const uint16_t*>(b))*sd-half_value(*reinterpret_cast<const uint16_t*>(b+2))*sm;
}
__device__ __forceinline__ float fused_sum32(float x) {
#pragma unroll
    for(int offset=16;offset;offset>>=1)x+=__shfl_xor_sync(0xffffffffu,x,offset,32);
    return x;
}

// One CTA owns one routed entry and a 32/64-neuron GU tile. The monolithic
// path keeps Q8 hidden in LDS and reads only its Down128 groups. GuOnly stores
// just the Q8 image, for the separate output-parallel Down128 grid.
template<int Tile,bool Debug=false,bool GuOnly=false>
__global__ void __launch_bounds__(256) fused_neuron_tile(const uint8_t* bank,K::NativeExpertLayout layout,
        const int32_t* ids,const uint8_t* input_q,float* slices,float* debug_gu,uint8_t* global_hidden) {
    static_assert(Tile==32||Tile==64);
    static_assert(!GuOnly||Tile==32);
    constexpr int Tiles=SH/Tile;
    __shared__ __align__(16) uint32_t sx[64*9];
    __shared__ float gate[Tile],up[Tile];
    __shared__ FusedQ8 hq[Tile/32];
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int entry=blockIdx.y,tile=blockIdx.x,first=tile*Tile,token=entry/TOP;
    const uint8_t* blob=bank+size_t(ids[entry])*layout.bytes;
    const auto* x=reinterpret_cast<const uint32_t*>(input_q)+size_t(token)*64*9;
    for(int i=tid;i<64*9;i+=256)sx[i]=x[i];
    __syncthreads();
#pragma unroll
    for(int base=0;base<Tile;base+=8){const int neuron=first+base+warp;
        const uint8_t* grow=blob+size_t(neuron)*layout.gu_row;
        const uint8_t* urow=blob+layout.up_off+size_t(neuron)*layout.gu_row;
        float g=0,u=0;
#pragma unroll
        for(int k=lane;k<128;k+=32){g+=fused_q4_term(grow,reinterpret_cast<const FusedQ8*>(sx),k);
            u+=fused_q4_term(urow,reinterpret_cast<const FusedQ8*>(sx),k);}
        g=fused_sum32(g);u=fused_sum32(u);
        if(lane==0){gate[base+warp]=g;up[base+warp]=u;
            if constexpr(Debug){const size_t i=size_t(entry)*SH+neuron,plane=size_t(gridDim.y)*SH;
                debug_gu[i]=g;debug_gu[plane+i]=u;}}
    }
    __syncthreads();
    if(tid<Tile){const float g=gate[tid],h=(g/(1.f+__expf(-g)))*up[tid];float amax=fabsf(h),sum=h;
#pragma unroll
        for(int offset=16;offset;offset>>=1){amax=fmaxf(amax,__shfl_xor_sync(0xffffffffu,amax,offset,32));
            sum+=__shfl_xor_sync(0xffffffffu,sum,offset,32);}
        FusedQ8* hidden=hq+tid/32;
        if constexpr(GuOnly)hidden=reinterpret_cast<FusedQ8*>(global_hidden)+size_t(entry)*4+first/32;
        const float d=K::q8_1_finite(amax/127.f);hidden->qs[tid%32]=K::q8_1_quant(h,d,amax);
        if(tid%32==0)hidden->ds=K::q8_1_ds(d,sum);
        if constexpr(Debug)debug_gu[2*size_t(gridDim.y)*SH+size_t(entry)*SH+first+tid]=h;
    }
    if constexpr(!GuOnly) {
        __syncthreads();
        if constexpr(Debug){const auto* words=reinterpret_cast<const uint32_t*>(hq);
            auto* dest=reinterpret_cast<uint32_t*>(global_hidden)+(size_t(entry)*4+first/32)*9;
            if(tid<(Tile/32)*9)dest[tid]=words[tid];}
        const int lane8=tid&7,row0=tid/8;
        for(int row=row0;row<N;row+=32){const auto& b=reinterpret_cast<const Down128*>(blob+layout.down_off)[row];float sum=0;
#pragma unroll
            for(int g=0;g<Tile/32;++g){uint32_t q=0;
#pragma unroll
                for(int i=0;i<4;++i)q|=uint32_t(q5_code(b,first+g*32+lane8*4+i))<<(8*i);
                const int ax=*reinterpret_cast<const int*>(hq[g].qs+lane8*4);
                const int dot=__dp4a(int(q),ax,0),as=__dp4a(0x01010101,ax,0);
                const float dx=__low2float(hq[g].ds);
                const float ds=__fmul_rn(half_value(b.d),float(b.scale[first/32+g]));
                const float ms=__fmul_rn(half_value(b.minimum),float(b.mins[first/32+g]));
                sum=__fadd_rn(sum,__fsub_rn(__fmul_rn(__fmul_rn(ds,dx),float(dot)),__fmul_rn(__fmul_rn(ms,dx),float(as))));
            }
#pragma unroll
            for(int offset=4;offset;offset>>=1)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,offset,8));
            if(lane8==0)slices[(size_t(entry)*Tiles+tile)*N+row]=sum;
        }
    }
}

// One CTA owns 32 output rows for one original routed entry. The 64 output
// row groups issue independently, rather than forming a serial loop in GU.
// A Down128 symbol quartet is one low-word nibble plus one high-word bit
// plane. Preserve the native neuron128 lane/FP32 sum order and Q5 bytes.
__global__ void __launch_bounds__(256) split_neuron_down(const uint8_t* bank,K::NativeExpertLayout layout,
        const int32_t* ids,const FusedQ8* hidden,float* parts) {
    static_assert(offsetof(Down128,low)%4==0&&offsetof(Down128,high)%4==0);
    const int lane=threadIdx.x&7,row=blockIdx.x*32+threadIdx.x/8,entry=blockIdx.y;
    const auto& b=reinterpret_cast<const Down128*>(bank+size_t(ids[entry])*layout.bytes+layout.down_off)[row];
    const auto* lo=reinterpret_cast<const uint32_t*>(b.low)+lane;
    const auto hi=reinterpret_cast<const uint32_t*>(b.high)[lane&3];
    const uint32_t lo0=lo[0],lo1=lo[8];
    const float d=half_value(b.d),m=half_value(b.minimum);
    float sum=0;
#pragma unroll
    for(int g=0;g<4;++g){const auto& x=hidden[size_t(entry)*4+g];
        const auto low=((g<2?lo0:lo1)>>(4*(g&1)))&0x0f0f0f0fu;
        const auto high=((hi>>(4*(lane/4)+g))&0x01010101u)<<4;
        const int ax=reinterpret_cast<const int*>(x.qs)[lane];
        const int dot=__dp4a(int(low|high),ax,0),as=__dp4a(0x01010101,ax,0);
        const float dx=__low2float(x.ds);
        const float ds=__fmul_rn(d,float(b.scale[g])),ms=__fmul_rn(m,float(b.mins[g]));
        sum=__fadd_rn(sum,__fsub_rn(__fmul_rn(__fmul_rn(ds,dx),float(dot)),__fmul_rn(__fmul_rn(ms,dx),float(as))));
    }
    for(int offset=4;offset;offset>>=1)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,offset,8));
    if(lane==0)parts[size_t(entry)*N+row]=sum;
}

template<int Tile>
__global__ void fused_neuron_reduce(const float* slices,const float* weights,int tokens,float* partial) {
    constexpr int Tiles=SH/Tile;const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=tokens*N)return;
    const int token=i/N,row=i%N;float sum=0;
#pragma unroll
    for(int k=0;k<TOP;++k){const int entry=token*TOP+k;const float* p=slices+size_t(entry)*Tiles*N+row;
        float value;
        if constexpr(Tiles==4)value=__fadd_rn(__fadd_rn(p[0],p[N]),__fadd_rn(p[2*N],p[3*N]));
        else value=__fadd_rn(p[0],p[N]);
        sum=k?__fmaf_rn(value,weights[entry],sum):__fmul_rn(value,weights[entry]);}
    partial[i]=sum;
}

// Do not leave an active stream capture on an error path. Validate the same
// strict kernel-only inventory used for the inter-rank chain.
template<class Record>
void capture_local(Graph& exec,DeviceArm& a,size_t kernels,Record&& record) {
    On on(a.rank);Definition definition(a.rank);auto stream=a.input.stream;
    ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"local capture begin");
    try {record();}
    catch(...){(void)cudaStreamEndCapture(stream,&definition.graph);throw;}
    ck(cudaStreamEndCapture(stream,&definition.graph),"local capture end");
    (void)linear_kernels(definition.graph,kernels);
    exec.dev=a.rank;
    ck(cudaGraphInstantiate(&exec.exec,definition.graph,nullptr,nullptr,0),"local instantiate");
}

struct FusedDevice {
    DeviceArm& a;int tile;bool split_down;const char* name;
    Buffer slices,debug_gu,hidden;
    Graph local,diagnostic;
    int kernels() const {return split_down?4:3;}
    FusedDevice(DeviceArm& arm,int t,bool split=false):a(arm),tile(t),split_down(split),
        name(split?"split_gu32_down128":t==32?"fused_neuron32":"fused_neuron64") {
        if(a.mode!=2||(tile!=32&&tile!=64)||(split_down&&tile!=32))fail("fused requires a 128-neuron rank bank");
        const int r=a.rank,entries=a.entries;
        slices.init(r,size_t(entries)*(split_down?1:SH/tile)*N*4);
        debug_gu.init(r,size_t(entries)*SH*3*4);hidden.init(r,size_t(entries)*4*36);
        capture_local(local,a,kernels(),[&]{compute(false);});capture_local(diagnostic,a,kernels(),[&]{compute(true);});
        for(bool dbg:{false,true}){hipFuncAttributes at{};const void* f;
            if(split_down)f=dbg?reinterpret_cast<const void*>(fused_neuron_tile<32,true,true>):reinterpret_cast<const void*>(fused_neuron_tile<32,false,true>);
            else if(tile==32)f=dbg?reinterpret_cast<const void*>(fused_neuron_tile<32,true>):reinterpret_cast<const void*>(fused_neuron_tile<32,false>);
            else f=dbg?reinterpret_cast<const void*>(fused_neuron_tile<64,true>):reinterpret_cast<const void*>(fused_neuron_tile<64,false>);
            On on(r);ck(hipFuncGetAttributes(&at,f),"fused attributes");int active=0;
            ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,f,256,0),"fused occupancy");
            std::printf("{\"kind\":\"fused_dispatch\",\"arm\":\"%s\",\"rank\":%d,\"debug\":%s,\"CTA\":%d,\"threads\":256,\"registers\":%d,\"static_lds_bytes\":%zu,\"private_bytes\":%zu,\"active_CTA_per_CU\":%d,\"partial_bytes\":%zu}\n",
                name,r,dbg?"true":"false",entries*(SH/tile),at.numRegs,at.sharedSizeBytes,at.localSizeBytes,active,slices.bytes);}
        if(split_down){On on(r);hipFuncAttributes at{};int active=0;const void* f=reinterpret_cast<const void*>(split_neuron_down);
            ck(hipFuncGetAttributes(&at,f),"split down attributes");
            ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,f,256,0),"split down occupancy");
            std::printf("{\"kind\":\"split_down_dispatch\",\"arm\":\"%s\",\"rank\":%d,\"CTA\":%d,\"threads\":256,\"registers\":%d,\"static_lds_bytes\":%zu,\"private_bytes\":%zu,\"active_CTA_per_CU\":%d,\"global_hidden_bytes\":%zu}\n",
                name,r,entries*(N/32),at.numRegs,at.sharedSizeBytes,at.localSizeBytes,active,hidden.bytes);}
    }
    void compute(bool debug,int begin=0,int count=0) {
        if(!count)count=a.input.f.t;
        if(begin<0||count<1||begin+count>a.input.f.t)fail("fused row range");
        auto& in=a.input;K::quantize_q8_1_rows(in.x.as<float>()+size_t(begin)*N,count,N,in.q.data,in.stream);
        const dim3 grid(SH/tile,count*TOP);const auto* ids=in.ids.as<int32_t>()+begin*TOP;
#define FUSED_LAUNCH(T,D,S) fused_neuron_tile<T,D,S><<<grid,256,0,in.stream>>>(a.bank.data,a.layout,ids,in.q.data,slices.as<float>(),debug_gu.as<float>(),hidden.data)
        if(split_down){
            if(debug)FUSED_LAUNCH(32,true,true);else FUSED_LAUNCH(32,false,true);
            split_neuron_down<<<dim3(N/32,count*TOP),256,0,in.stream>>>(a.bank.data,a.layout,ids,hidden.as<FusedQ8>(),slices.as<float>());
            weighted_partial<<<(count*N+255)/256,256,0,in.stream>>>(slices.as<float>(),in.w.as<float>()+begin*TOP,ids,count,2,a.rank,a.partial.as<float>());
        }else{
            if(tile==32){if(debug)FUSED_LAUNCH(32,true,false);else FUSED_LAUNCH(32,false,false);}
            else{if(debug)FUSED_LAUNCH(64,true,false);else FUSED_LAUNCH(64,false,false);}
            if(tile==32)fused_neuron_reduce<32><<<(count*N+255)/256,256,0,in.stream>>>(slices.as<float>(),in.w.as<float>()+begin*TOP,count,a.partial.as<float>());
            else fused_neuron_reduce<64><<<(count*N+255)/256,256,0,in.stream>>>(slices.as<float>(),in.w.as<float>()+begin*TOP,count,a.partial.as<float>());
        }
#undef FUSED_LAUNCH
        ck(cudaGetLastError(),"fused local kernels");
    }
    double run(bool debug=false) {
        On on(a.rank);auto& in=a.input;ck(cudaEventRecord(in.begin,in.stream),"fused timer begin");
        ck(cudaGraphLaunch(debug?diagnostic.exec:local.exec,in.stream),"fused local graph");ck(cudaEventRecord(in.end,in.stream),"fused timer end");
        ck(cudaStreamSynchronize(in.stream),"fused local join");float ms=0;ck(cudaEventElapsedTime(&ms,in.begin,in.end),"fused local elapsed");return double(ms)*1000;
    }
    void width_gate(const std::vector<uint8_t>& batched) {
        for(int row=0;row<a.input.f.t;++row){Graph one;capture_local(one,a,kernels(),[&]{compute(false,row,1);});
            On on(a.rank);ck(cudaGraphLaunch(one.exec,a.input.stream),"fused T1 graph");ck(cudaStreamSynchronize(a.input.stream),"fused T1 join");
            const auto got=a.partial.get();if(std::memcmp(got.data(),batched.data()+size_t(row)*N*4,N*4))fail("fused T1/batched token differs");}
        run();if(a.partial.get()!=batched)fail("fused width gate restore");
    }
    void guards(){for(Buffer* b:{&slices,&debug_gu,&hidden})b->check();a.check_inputs();}
};

struct FusedRig {
    Arm& arm;std::array<std::unique_ptr<FusedDevice>,4> d;
    FusedRig(Arm& a,int tile,bool split=false):arm(a){try{for(int r=0;r<4;++r)d[r]=std::make_unique<FusedDevice>(*arm.d[r],tile,split);}catch(...){cleanup();throw;}}
    ~FusedRig(){cleanup();}
    void cleanup() noexcept {bool joined=true;for(int r=0;r<4;++r){if(cudaSetDevice(r)!=cudaSuccess)joined=false;
            else if(cudaStreamSynchronize(arm.d[r]->input.stream)!=cudaSuccess)joined=false;}
        if(!joined){for(auto& p:d)(void)p.release();std::fprintf(stderr,"fused_neuron_probe: failed join; quarantined fused operands/graphs\n");}}
    static void record(DeviceArm& a,void* context){auto& self=*static_cast<FusedRig*>(context);if(&a!=self.arm.d[a.rank].get())fail("fused callback wrong rank");self.d[a.rank]->compute(false);}
    const char* name() const {return d[0]->name;}
    Measurement run() {
        Measurement result;const auto start=std::chrono::steady_clock::now();
        for(int r=0;r<4;++r){On on(r);auto& in=arm.d[r]->input;ck(cudaEventRecord(in.begin,in.stream),"fused all begin");
            ck(cudaGraphLaunch(d[r]->local.exec,in.stream),"fused all launch");ck(cudaEventRecord(in.end,in.stream),"fused all end");}
        for(int r=0;r<4;++r){On on(r);ck(cudaStreamSynchronize(arm.d[r]->input.stream),"fused all join");}
        result.host_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        for(int r=0;r<4;++r){On on(r);float ms;ck(cudaEventElapsedTime(&ms,arm.d[r]->input.begin,arm.d[r]->input.end),"fused all elapsed");
            result.ranks[r]=double(ms)*1000;result.gpu_us=std::max(result.gpu_us,result.ranks[r]);}
        return result;
    }
    std::vector<uint8_t> reference() {
        run();std::array<std::vector<uint8_t>,4> partial;for(int r=0;r<4;++r)partial[r]=arm.d[r]->partial.get();
        std::vector<uint8_t> out(partial[0].size());for(size_t i=0;i<out.size()/4;++i){
            volatile float lo=load<float>(partial[0].data()+4*i)+load<float>(partial[1].data()+4*i);
            volatile float hi=load<float>(partial[2].data()+4*i)+load<float>(partial[3].data()+4*i);
            volatile float total=lo+hi;volatile float value=total+arm.frame.shared[i];const float v=value;
            if(!std::isfinite(v))fail("fused own reference nonfinite");std::memcpy(out.data()+4*i,&v,4);}
        return out;
    }
};

void compare_vectors(const std::vector<float>& actual,const std::vector<float>& reference,const std::string& label) {
    if(actual.size()!=reference.size())fail("fused comparison extent");double err2=0,ref2=0,max_abs=0,max_ref=0;
    for(size_t i=0;i<actual.size();++i){if(!std::isfinite(actual[i])||!std::isfinite(reference[i]))fail(label+" nonfinite");
        const double error=double(actual[i])-reference[i];err2+=error*error;ref2+=double(reference[i])*reference[i];
        max_abs=std::max(max_abs,std::abs(error));max_ref=std::max(max_ref,std::abs(double(reference[i])));}
    const double nrmse=std::sqrt(err2/std::max(ref2,1e-30));
    std::printf("{\"kind\":\"fused_numeric\",\"label\":%s,\"nrmse\":%.9g,\"max_abs\":%.9g,\"max_ref\":%.9g}\n",json_string(label).c_str(),nrmse,max_abs,max_ref);
    if(nrmse>2e-5||max_abs>2e-4*std::max(1.0,max_ref))fail(label+" numerical gate");
}
std::vector<float> floats(const std::vector<uint8_t>& bytes) {
    if(bytes.size()%4)fail("float byte extent");std::vector<float> result(bytes.size()/4);std::memcpy(result.data(),bytes.data(),bytes.size());return result;
}
float cpu_slice_sum(const std::vector<uint8_t>& slices,int entry,int row,int tile) {
    const int nt=SH/tile;const uint8_t* p=slices.data()+(size_t(entry)*nt*N+row)*4;
    volatile float low=load<float>(p)+load<float>(p+N*4);
    if(nt==2)return low;
    volatile float high=load<float>(p+2*N*4)+load<float>(p+3*N*4);volatile float total=low+high;return total;
}
void verify_fused(const Weights& weights,FusedDevice& fused,bool width) {
    auto& a=fused.a;const auto& f=a.input.f;const int entries=a.entries;
    // Independent native graph materializes GU/SiLU/Q8 in plan order. Read the
    // route plan and compare all values after remapping into original slots.
    {On on(a.rank);ck(cudaGraphLaunch(a.local.exec,a.input.stream),"native local oracle");ck(cudaStreamSynchronize(a.input.stream),"native oracle join");}
    const auto native=a.scratch.get(),plan_bytes=a.plan.get();const auto plan=load<EpPlan>(plan_bytes.data());
    std::vector<uint8_t> native_parts,native_partial;
    if(fused.split_down){native_parts=a.parts.get();native_partial=a.partial.get();}
    if(plan.counts[1]!=entries||plan.counts[2])fail("native oracle route count");
    fused.run();const auto clean=a.partial.get();fused.run(true);
    if(a.partial.get()!=clean)fail("fused diagnostic/clean output differs");
    const auto gu=fused.debug_gu.get(),hq=fused.hidden.get(),slice=fused.slices.get();

    const size_t native_plane=(size_t(entries)*SH*4+255)&~size_t(255),plane=size_t(entries)*SH*4;
    std::array<size_t,3> gu_words{};size_t q8_bytes=0;std::array<bool,Cap> seen{};
    for(int e=0;e<entries;++e){const int slot=plan.dst[e];
        if(slot<0||slot>=entries||seen[slot]||plan.tok[e]!=slot/TOP)fail("native oracle slot");
        seen[slot]=true;
        for(int role=0;role<3;++role)for(int j=0;j<SH;++j)
            gu_words[role]+=std::memcmp(gu.data()+role*plane+(size_t(slot)*SH+j)*4,native.data()+role*native_plane+(size_t(e)*SH+j)*4,4)!=0;
        const uint8_t* expected=native.data()+3*native_plane+size_t(e)*4*36;const uint8_t* got=hq.data()+size_t(slot)*4*36;
        for(int j=0;j<4*36;++j)q8_bytes+=expected[j]!=got[j];}
    std::printf("{\"kind\":\"fused_gu_oracle\",\"arm\":\"%s\",\"rank\":%d,\"actual_tokens\":%d,\"different_gu_silu_words\":%zu,\"different_gate_words\":%zu,\"different_up_words\":%zu,\"different_silu_words\":%zu,\"different_q8_bytes\":%zu,\"diagnostic_clean_exact\":true}\n",fused.name,a.rank,f.t,gu_words[0]+gu_words[1]+gu_words[2],gu_words[0],gu_words[1],gu_words[2],q8_bytes);
    if(gu_words[0]||gu_words[1]||gu_words[2]||q8_bytes)fail("fused GU/SiLU/Q8 differs from native row arithmetic");
    if(fused.split_down){
        if(slice!=native_parts||clean!=native_partial)fail("split Down128 / weighted slots differ from native neuron128");
        std::printf("{\"kind\":\"split_down_native_exact\",\"rank\":%d,\"actual_tokens\":%d,\"per_entry_down_exact\":true,\"local_partial_exact\":true}\n",a.rank,f.t);
    }
    std::vector<float> scalar(size_t(entries)*N),actual(scalar.size()),partial(size_t(f.t)*N);
    for(int entry=0;entry<entries;++entry){const auto* blob=weights.blobs.data()+size_t(f.ids[entry])*weights.layout.bytes;
        for(int row=0;row<N;++row){const auto* b=blob+weights.layout.down_off+size_t(row)*weights.layout.d_row+(a.rank/2)*176;
            double sum=0;for(int g=0;g<4;++g){int scale,minimum;scale_min(b,(a.rank%2)*4+g,scale,minimum);int dot=0,axsum=0;
                const auto* x=hq.data()+(size_t(entry)*4+g)*36;
                for(int j=0;j<32;++j){const int ax=load<int8_t>(x+4+j);dot+=original_q5(b,(a.rank%2)*SH+g*32+j)*ax;axsum+=ax;}
                sum+=(double(fp16(load<uint16_t>(b)))*scale*dot-double(fp16(load<uint16_t>(b+2)))*minimum*axsum)*fp16(load<uint16_t>(x));}
            scalar[size_t(entry)*N+row]=float(sum);actual[size_t(entry)*N+row]=fused.split_down?load<float>(slice.data()+(size_t(entry)*N+row)*4):cpu_slice_sum(slice,entry,row,fused.tile);}
    }
    compare_vectors(actual,scalar,std::string(fused.name)+"_original_Q5_scalar_rank"+std::to_string(a.rank));
    // CPU volatile FP32 tree and fmaf test the exact fixed local reduction.
    for(int token=0;token<f.t;++token)for(int row=0;row<N;++row){float sum=0;
        for(int k=0;k<TOP;++k){const int entry=token*TOP+k;const float value=actual[size_t(entry)*N+row];
            if(k)sum=std::fma(value,f.w[entry],sum);else{volatile float first=value*f.w[entry];sum=first;}}
        partial[size_t(token)*N+row]=sum;}
    require_exact(a.partial,partial,"fused_cpu_slice_tree_and_weighted_slots");
    fused.run();if(a.partial.get()!=clean)fail("fused repeat differs");
    std::vector<float> alternate=f.x;for(float& x:alternate)x=-.75f*x;a.input.x.put(alternate);fused.run();const auto other=a.partial.get();
    if(other==clean)fail("fused B input had no effect");fused.run();if(a.partial.get()!=other)fail("fused B repeat differs");
    a.input.x.put(f.x);fused.run();if(a.partial.get()!=clean)fail("fused local A/B/A differs");
    if(width)fused.width_gate(clean);fused.guards();
    std::printf("{\"kind\":\"fused_local_gate\",\"arm\":\"%s\",\"rank\":%d,\"actual_tokens\":%d,\"same_graph_ABA\":true,\"every_T1_row_exact\":%s,\"partial_hash\":\"%016llx\"}\n",
        fused.name,a.rank,f.t,width?"true":"false",(unsigned long long)hash_bytes(clean.data(),clean.size()));
}

void dispatch_contract() {
    for(const char* key:{"STRATA_EXPERT_V2","STRATA_EXPERT_V2K","STRATA_EXP_MODE","STRATA_GROUPED_V1","STRATA_EXPDEC","STRATA_TSUM",
                        "STRATA_HIP_SWIGLU_FUSED","STRATA_GFX906_Q5_DOWN_LDS","STRATA_Q4_KQUANT_REUSE","STRATA_QWEN4_KQUANT_REUSE","STRATA_LEGACY_EXP"})
        if(const char* value=std::getenv(key);value&&*value)fail(std::string("unset dispatch override: ")+key);
    K::native_grouped_set_v1(false);K::native_expert_set_mode(7,0);
}
struct LocalOwner {
    std::unique_ptr<DeviceArm> arm;std::unique_ptr<FusedDevice> fused;
    ~LocalOwner() {
        if(!arm)return;
        const bool joined=cudaSetDevice(arm->rank)==cudaSuccess&&cudaStreamSynchronize(arm->input.stream)==cudaSuccess;
        if(!joined){(void)fused.release();(void)arm.release();
            std::fprintf(stderr,"fused_neuron_probe: local failed join; quarantined graph/stream/operands\n");}
    }
};
void local_diagnostic(const Weights& weights,const Frame& frame,int cycles,const std::string& variant,int rank) {
    const bool native=variant=="neuron"||variant=="ep";
    if(!native&&variant!="tile32"&&variant!="tile64"&&variant!="split32")fail("local arm must be ep|neuron|tile32|tile64|split32");
    LocalOwner owner;owner.arm=std::make_unique<DeviceArm>(frame,variant=="ep"?1:2,rank,weights,variant=="ep"?2:1);auto& a=*owner.arm;
    capture_local(a.local,a,7,[&]{a.compute();});
    if(!native)owner.fused=std::make_unique<FusedDevice>(a,variant=="tile64"?64:32,variant=="split32");auto* fused=owner.fused.get();
    if(fused)verify_fused(weights,*fused,true);
    auto run=[&](){if(fused)return fused->run();On on(rank);auto& in=a.input;
        ck(cudaEventRecord(in.begin,in.stream),"local native begin");ck(cudaGraphLaunch(a.local.exec,in.stream),"local native graph");
        ck(cudaEventRecord(in.end,in.stream),"local native end");ck(cudaStreamSynchronize(in.stream),"local native join");float ms;
        ck(cudaEventElapsedTime(&ms,in.begin,in.end),"local native elapsed");return double(ms)*1000;};
    run();const auto expected=a.partial.get();run();if(a.partial.get()!=expected)fail("local native/fused repeat");
    std::vector<float> alternate=frame.x;for(float& x:alternate)x=-.75f*x;a.input.x.put(alternate);run();if(a.partial.get()==expected)fail("local B no effect");
    a.input.x.put(frame.x);run();if(a.partial.get()!=expected)fail("local native/fused ABA");
    for(int warm=0;warm<3;++warm)run();
    std::printf("{\"kind\":\"local_diagnostic_scope\",\"rank\":%d,\"arm\":%s,\"actual_tokens\":%d,\"peer_exchange\":false,\"only_selected_device_allocated\":true,\"setup_oracle_kernels_precede_timing\":true,\"clean_kernels_per_replay\":%d}\n",rank,json_string(variant).c_str(),frame.t,fused?fused->kernels():7);
    for(int sample=0;sample<cycles;++sample){const uint64_t mono=clock_ns(CLOCK_MONOTONIC),real=clock_ns(CLOCK_REALTIME);const double gpu=run();
        std::printf("{\"kind\":\"local_diagnostic_timing\",\"sample\":%d,\"rank\":%d,\"actual_tokens\":%d,\"arm\":%s,\"gpu_us\":%.6f,\"host_us\":%.6f,\"monotonic_ns\":%llu,\"realtime_ns\":%llu}\n",
            sample,rank,frame.t,json_string(variant).c_str(),gpu,us(mono,clock_ns(CLOCK_MONOTONIC)),(unsigned long long)mono,(unsigned long long)real);}
    if(a.partial.get()!=expected)fail("local post timing differs");if(fused)fused->guards();else a.check_inputs();
}

void require_fixture_layout(const Weights& weights) {
    if(weights.layout.gu_type!=12||weights.layout.d_type!=13||weights.layout.gu_row!=1152||weights.layout.d_row!=352)
        fail("actual original Q4_K/Q5_K layout required");
}
void print_fixture(const std::string& path,const Frame& frame) {
    if(frame.layer!=10||frame.h[12]!=65536||(frame.t!=2&&frame.t!=3&&frame.t!=8))
        fail("actual layer10 T2/T3/T8 all-resident capture required");
    std::printf("{\"kind\":\"fused_fixture\",\"path\":%s,\"actual_tokens\":%d,\"capture_capacity\":%lld,\"probe_capacity\":%d,\"x_hash\":\"%016llx\",\"route_hash\":\"%016llx\"}\n",
        json_string(path).c_str(),frame.t,(long long)frame.h[10],frame.t,
        (unsigned long long)hash_bytes(frame.x.data(),frame.x.size()*4),(unsigned long long)hash_bytes(frame.ids.data(),frame.ids.size()*4));
}

} // namespace

int main(int argc,char** argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        if(argc==4&&std::string(argv[1])=="--check-fixtures") {
            Weights weights(argv[2],10);require_fixture_layout(weights);
            for(const auto& path:split(argv[3]))print_fixture(path,Frame(path.c_str()));
            std::printf("{\"kind\":\"pass\",\"scope\":\"host-only fixture parsing\",\"weight_bytes\":%zu,\"weights_hash\":\"%016llx\"}\n",
                weights.blobs.size(),(unsigned long long)hash_bytes(weights.blobs.data(),weights.blobs.size()));
            return 0;
        }
        if(argc<6||argc>8)fail("usage: qwen4_fused_neuron_probe GGUF_CSV ACTUAL_CAPTURE_CSV CYCLES current|push8 clean|stages [LAUNCH_ORDER [split32]] OR ... CYCLES local ep|neuron|tile32|tile64|split32 RANK OR --check-fixtures GGUF_CSV ACTUAL_CAPTURE_CSV");
        const int cycles=number(argv[3],1,64);const bool local=std::string(argv[4])=="local";
        Transport transport=Transport::Baseline;
        if(!local){if(std::string(argv[4])=="push8")transport=Transport::ChunkPush8;else if(std::string(argv[4])!="current")fail("unknown transport");}
        const bool profile=!local&&std::string(argv[5])=="stages";
        if(!local&&!profile&&std::string(argv[5])!="clean")fail("unknown timing mode");
        if(local&&argc!=7)fail("local rank required");
        const bool split_only=!local&&argc==8;
        if(split_only&&std::string(argv[7])!="split32")fail("unknown chain arm selection");
        const bool split_mode=split_only||(local&&std::string(argv[5])=="split32");
        std::array<int,4> order{0,1,2,3};
        if(!local&&argc>=7){const auto fields=split(argv[6]);if(fields.size()!=4)fail("four launch ranks required");std::set<int> unique;
            for(int i=0;i<4;++i){order[i]=number(fields[i],0,3);unique.insert(order[i]);}if(unique.size()!=4)fail("launch permutation");}
        dispatch_contract();int devices=0;ck(cudaGetDeviceCount(&devices),"device count");if(devices<1||(!local&&devices!=4))fail("visible device count");
        const int selected=local?number(argv[6],0,devices-1):0;
        for(int r=local?selected:0;r<(local?selected+1:4);++r){cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,r),"device properties");
            if(std::string(p.gcnArchName).find("gfx906")==std::string::npos)fail("gfx906 required");
            std::printf("{\"kind\":\"device\",\"rank\":%d,\"name\":%s,\"arch\":%s,\"CU\":%d}\n",r,json_string(p.name).c_str(),json_string(p.gcnArchName).c_str(),p.multiProcessorCount);}
        Weights weights(argv[1],10);require_fixture_layout(weights);
        std::printf("{\"kind\":\"fused_configuration\",\"revision\":\"P1-fused-v2\",\"component_base\":\"786fbb94\",\"local_only\":%s,\"transport\":\"%s\",\"timing_mode\":%s,\"launch_order\":[%d,%d,%d,%d],\"weights_hash\":\"%016llx\",\"own_arithmetic\":\"%s\",\"hidden_global_materialization_in_clean\":%s,\"input_placement\":\"already replicated\",\"next_step_uses_output\":false,\"model_speed_claim\":false,\"scope_excludes\":\"upstream input replication, shared expert matmul, HC, mixer, KV/session state\",\"host_clock\":\"CLOCK_MONOTONIC with CLOCK_REALTIME anchor\",\"GPU_clock\":\"per-rank HIP events, unaligned across devices\",\"clock_lock_requested\":false}\n",
            local?"true":"false",local?"none":transport_name(transport),json_string(argv[5]).c_str(),order[0],order[1],order[2],order[3],(unsigned long long)hash_bytes(weights.blobs.data(),weights.blobs.size()),
            split_mode?"native_Q4_GU_and_Q8_1_groups32; native_Down128_then_ordered_top8_then_rank_tree":
                "native_Q4_GU_and_Q8_1_groups32; tile_Q5_F32_tree_then_ordered_top8_then_rank_tree",split_mode?"true":"false");
        int sample_id=0;
        for(const auto& path:split(argv[2])){Frame frame(path.c_str());print_fixture(path,frame);
            if(local){local_diagnostic(weights,frame,cycles,argv[5],selected);continue;}
            Arm owner(frame,0,weights,1,false),ep(frame,1,weights,2,false),neuron(frame,2,weights,1,false);
            for(Arm* a:{&owner,&ep,&neuron}){a->deterministic();a->print_routes();}
            require_exact(owner.d[0]->out,frame.output,"fused baseline owner vs capture");compare_numerical(ep.d[0]->out,frame.output,"fused baseline EP vs capture");
            verify_neuron(weights,owner,neuron);
            FusedRig first(neuron,32,split_only);std::unique_ptr<FusedRig> second;
            if(!split_only)second=std::make_unique<FusedRig>(neuron,64);
            const int arm_count=split_only?3:4;
            const std::array<const char*,4> names{ep.name,neuron.name,first.name(),second?second->name():nullptr};
            std::array<Arm*,4> arms{&ep,&neuron,&neuron,&neuron};std::array<FusedRig*,4> rig{nullptr,nullptr,&first,second.get()};
            for(auto* fused:rig)if(fused)for(int r=0;r<4;++r)verify_fused(weights,*fused->d[r],true);
            std::vector<int> cadence;for(int i=0;i<arm_count;++i)cadence.push_back(i);for(int i=arm_count-1;i>=0;--i)cadence.push_back(i);
            std::array<std::vector<uint8_t>,4> expected_a,expected_b;std::vector<float> alternate=frame.x;for(float& x:alternate)x=-.75f*x;
            for(int i=0;i<arm_count;++i){auto reference=[&](){return rig[i]?rig[i]->reference():one_step_reference(*arms[i]);};
                expected_a[i]=reference();compare_vectors(floats(expected_a[i]),frame.output,std::string(names[i])+"_vs_actual_capture");
                for(int r=0;r<4;++r)arms[i]->d[r]->input.x.put(alternate);expected_b[i]=reference();if(expected_a[i]==expected_b[i])fail("fused whole B no effect");
                for(int r=0;r<4;++r)arms[i]->d[r]->input.x.put(frame.x);if(reference()!=expected_a[i])fail("fused whole A/B/A reference");}
            if(split_only&&(expected_a[2]!=expected_a[1]||expected_b[2]!=expected_b[1]))
                fail("split32 and native neuron128 rank-tree references differ");
            // Every clean/stage graph retains every step's final result. Rig
            // operands, Arm streams and input/weight banks outlive all chains.
            std::array<std::array<std::unique_ptr<Chain>,4>,2> chains;
            for(int k=0;k<2;++k)for(int i=0;i<arm_count;++i){chains[k][i]=std::make_unique<Chain>(*arms[i],k?16:1,transport,order,profile,
                    rig[i]?FusedRig::record:nullptr,rig[i],rig[i]?rig[i]->d[0]->kernels():7,rig[i]?names[i]:nullptr);
                chains[k][i]->gates(expected_a[i],expected_b[i],alternate);}
            for(int warm=0;warm<3;++warm)for(auto& group:chains)for(auto& c:group)if(c)c->run(profile);
            std::array<std::array<std::vector<double>,4>,2> gpu,host;
            for(int cycle=0;cycle<cycles;++cycle){int position=0;for(int ix=0;ix<2;++ix){const int k=(cycle&1)?1-ix:ix;
                    for(int i:cadence){auto& c=*chains[k][i];const auto m=c.run(profile);c.print(m,sample_id++,cycle,position++,profile);
                        gpu[k][i].push_back(m.gpu_us);host[k][i].push_back(m.host_completion_us);}}}
            for(int k=0;k<2;++k)for(int i=0;i<arm_count;++i)chains[k][i]->check(expected_a[i],"fused chain post timing");
            for(int i=0;i<arm_count;++i){const double g1=median(gpu[0][i]),g16=median(gpu[1][i]),h1=median(host[0][i]),h16=median(host[1][i]);
                std::printf("{\"kind\":\"fused_chain_slope\",\"actual_tokens\":%d,\"arm\":\"%s\",\"transport\":\"%s\",\"instrumented\":%s,\"samples_per_K\":%zu,\"K1_gpu_p50_us\":%.6f,\"K16_gpu_p50_us\":%.6f,\"gpu_step_slope_us\":%.6f,\"gpu_intercept_us\":%.6f,\"K1_host_p50_us\":%.6f,\"K16_host_p50_us\":%.6f,\"host_step_slope_us\":%.6f,\"estimate\":\"two-point component slope; no 40-layer extrapolation\"}\n",
                    frame.t,names[i],transport_name(transport),profile?"true":"false",gpu[0][i].size(),g1,g16,(g16-g1)/15.,g1-(g16-g1)/15.,h1,h16,(h16-h1)/15.);}
            // Local compute is separately paired across all four ranks. It is
            // not subtracted from the interdependent exchange graph duration.
            for(int cycle=0;cycle<cycles;++cycle)for(int i:cadence){const auto m=rig[i]?rig[i]->run():arms[i]->run(false);
                std::printf("{\"kind\":\"fused_local_timing\",\"cycle\":%d,\"actual_tokens\":%d,\"arm\":\"%s\",\"host_us\":%.6f,\"max_gpu_us\":%.6f,\"rank_gpu_us\":[%.6f,%.6f,%.6f,%.6f]}\n",
                    cycle,frame.t,names[i],m.host_us,m.gpu_us,m.ranks[0],m.ranks[1],m.ranks[2],m.ranks[3]);}
            for(auto* fused:rig)if(fused)for(int r=0;r<4;++r)fused->d[r]->guards();
            for(Arm* a:{&owner,&ep,&neuron})for(int r=0;r<a->ranks;++r)a->d[r]->check_inputs();
            std::printf("{\"kind\":\"fused_fixture_pass\",\"actual_tokens\":%d,\"cycles\":%d}\n",frame.t,cycles);
        }
        std::puts("{\"kind\":\"pass\",\"scope\":\"actual-weight fused component only; no model or AgentOps qualification\"}");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"fused_neuron_probe: %s\n",e.what());return 1;}
}
