// Steady-state actual-weight component chain. This deliberately reuses the
// immutable R2 packers, native dispatch and CPU oracle without refactoring them.
// The included reference entry point is not called. No serving dispatch changes.
#define main neuron_shard_component_reference_main
#include "neuron_shard_probe.cu"
#undef main
#include <time.h>

namespace {
using Exchange = strata::core::Qwen4EP4Exchange;
using Transport = Exchange::Transport;

uint64_t clock_ns(clockid_t clock) {
    timespec t{};
    if(clock_gettime(clock,&t))fail("clock_gettime");
    return uint64_t(t.tv_sec)*1000000000ull+uint64_t(t.tv_nsec);
}
double us(uint64_t a,uint64_t b){return double(b-a)*.001;}
const char* transport_name(Transport t){return t==Transport::Baseline?"current":"push8";}

struct Definition {
    int dev;hipGraph_t graph=nullptr;
    explicit Definition(int d):dev(d){}
    ~Definition(){if(graph){On on(dev);(void)hipGraphDestroy(graph);}}
};
struct ChainEvents {
    int dev=-1;std::vector<cudaEvent_t> event;
    ~ChainEvents(){if(dev>=0){On on(dev);for(auto e:event)if(e)(void)cudaEventDestroy(e);}}
    void init(int d,size_t n){dev=d;event.resize(n);On on(d);for(auto& e:event)ck(cudaEventCreate(&e),"chain stage event");}
};
struct ChainRank {
    Buffer output;
    // Execs die before events/output, including constructor failure paths.
    ChainEvents marks;
    Graph clean,stages;
};
struct ChainMeasurement {
    uint64_t monotonic_ns=0,realtime_ns=0,epoch=0;
    double host_completion_us=0,begin_us=0,enqueue_us=0,finish_witness_us=0,query_us=0,gpu_us=0;
    std::array<double,4> rank_us{},enqueue_begin_us{},enqueue_end_us{};
};

std::vector<hipGraphNode_t> linear_kernels(hipGraph_t graph,size_t expected) {
    size_t count=0;ck(hipGraphGetNodes(graph,nullptr,&count),"chain node count");
    if(count!=expected)fail("chain kernel count differs");
    size_t roots=0;ck(hipGraphGetRootNodes(graph,nullptr,&roots),"chain root count");
    if(roots!=1)fail("chain must have one root");
    std::vector<hipGraphNode_t> nodes(expected);
    ck(hipGraphGetRootNodes(graph,nodes.data(),&roots),"chain root");
    for(size_t i=0;i<expected;++i){
        hipGraphNodeType type;ck(hipGraphNodeGetType(nodes[i],&type),"chain node type");
        if(type!=hipGraphNodeTypeKernel)fail("chain contains hidden memcpy/child/nonkernel node");
        size_t children=0;ck(hipGraphNodeGetDependentNodes(nodes[i],nullptr,&children),"chain successor count");
        if(children!=(i+1==expected?0u:1u))fail("chain is not strictly linear");
        if(children)ck(hipGraphNodeGetDependentNodes(nodes[i],&nodes[i+1],&children),"chain successor");
    }
    return nodes;
}
bool same_dim(dim3 a,dim3 b){return a.x==b.x&&a.y==b.y&&a.z==b.z;}

struct Chain {
    Arm& arm;int steps,kernels_per_step;Transport transport;std::array<int,4> order;
    // Exchange dies before these buffers, while the borrowed Arm streams remain
    // alive. cleanup() destroys dependent execs before exchange frees its arena.
    std::array<std::unique_ptr<ChainRank>,4> d;
    Exchange exchange;
    std::vector<int> boundary;
    std::vector<const char*> stage_names;
    bool profile;
    using Compute = void(*)(DeviceArm&,void*);
    Compute custom_compute=nullptr;void* compute_context=nullptr;const char* custom_variant=nullptr;
    const char* name() const {return custom_variant?custom_variant:arm.name;}
    const char* variant() const {return custom_variant?custom_variant:variant_names[arm.d[0]->variant];}

    Chain(Arm& a,int k,Transport tr,const std::array<int,4>& launch_order,bool prof,
          Compute compute=nullptr,void* context=nullptr,int compute_nodes=7,const char* label=nullptr):
        arm(a),steps(k),kernels_per_step(compute_nodes+(tr==Transport::Baseline?5:2)),transport(tr),order(launch_order),profile(prof),
        custom_compute(compute),compute_context(context),custom_variant(label) {
        if(compute_nodes<1||compute_nodes>16||bool(compute)!=bool(context)||bool(compute)!=bool(label))fail("custom compute descriptor");
        if(arm.ranks!=4||(steps!=1&&steps!=16))fail("bounded four-rank K1/K16 chain required");
        if(tr==Transport::Baseline){boundary={0,compute_nodes,compute_nodes+1,compute_nodes+2,compute_nodes+3,compute_nodes+4,compute_nodes+5};stage_names={"compute","publish","signal","acquire","reduce","shared"};}
        else{boundary={0,compute_nodes,compute_nodes+1,compute_nodes+2};stage_names={"compute","chunk_push","shared"};}
        try {
            std::array<void*,4> streams;
            for(int r=0;r<4;++r){streams[r]=arm.d[r]->input.stream;d[r]=std::make_unique<ChainRank>();
                d[r]->output.init(r,size_t(steps)*arm.frame.t*N*sizeof(float));}
            std::string error;
            if(!exchange.init(streams,arm.frame.t,steps,error,false,transport))fail("chain exchange init: "+error);
            for(int r=0;r<4;++r)capture(r);
            if(!exchange.seal(error))fail("chain exchange seal: "+error);
            std::printf("{\"kind\":\"chain_inventory\",\"actual_tokens\":%d,\"arm\":\"%s\",\"variant\":\"%s\",\"transport\":\"%s\",\"K\":%d,\"kernel_nodes_per_rank\":%d,\"stage_events_per_rank\":%zu,\"all_step_outputs_retained\":true,\"exchange_bytes_per_rank\":%zu}\n",
                arm.frame.t,name(),variant(),transport_name(transport),steps,kernels_per_step*steps,
                profile?1+size_t(steps)*stage_names.size():0,exchange.resident_bytes_per_rank());
        }catch(...){cleanup(true);throw;}
    }
    ~Chain(){cleanup(std::uncaught_exceptions()!=0);}
    void cleanup(bool cancel) noexcept {
        if(cancel)exchange.cancel();
        bool joined=true;
        for(int r=0;r<4;++r){if(cudaSetDevice(r)!=cudaSuccess)joined=false;
            else if(cudaStreamSynchronize(arm.d[r]->input.stream)!=cudaSuccess)joined=false;}
        if(!joined){exchange.cancel();for(auto& rank:d)(void)rank.release();
            std::fprintf(stderr,"neuron_shard_chain_probe: failed join; quarantined chain graphs/outputs until process teardown\n");return;}
        for(int r=0;r<4;++r)if(d[r]){(void)cudaSetDevice(r);for(Graph* g:{&d[r]->clean,&d[r]->stages})if(g->exec){
            (void)cudaGraphExecDestroy(g->exec);g->exec=nullptr;}}
    }
    void capture(int r) {
        On on(r);auto& a=*arm.d[r];auto& dest=*d[r];Definition graph(r);bool capturing=false;
        try {
            ck(cudaStreamBeginCapture(a.input.stream,cudaStreamCaptureModeThreadLocal),"chain capture begin");capturing=true;
            std::string error;
            for(int step=0;step<steps;++step){
                if(custom_compute)custom_compute(a,compute_context);else a.compute();
                if(!exchange.record(r,step,arm.frame.t,15,a.partial.as<float>(),a.sum.as<float>(),error))fail("chain record: "+error);
                add_shared<<<(arm.frame.t*N+255)/256,256,0,a.input.stream>>>(a.sum.as<float>(),a.input.sh.as<float>(),arm.frame.t*N,
                    dest.output.as<float>()+size_t(step)*arm.frame.t*N);
                ck(cudaGetLastError(),"chain shared add");
            }
            const auto result=cudaStreamEndCapture(a.input.stream,&graph.graph);capturing=false;ck(result,"chain capture end");
        }catch(...){if(capturing){hipGraph_t discarded=nullptr;(void)hipStreamEndCapture(a.input.stream,&discarded);if(discarded)(void)hipGraphDestroy(discarded);}throw;}
        const auto nodes=linear_kernels(graph.graph,size_t(steps)*kernels_per_step);
        // Every step has the same kernels/launch geometry. Operands differ only
        // in the transport phase and the retained output slice.
        for(int j=0;j<kernels_per_step;++j){hipKernelNodeParams first{};
            ck(hipGraphKernelNodeGetParams(nodes[j],&first),"chain first kernel params");
            for(int step=1;step<steps;++step){hipKernelNodeParams next{};
                ck(hipGraphKernelNodeGetParams(nodes[size_t(step)*kernels_per_step+j],&next),"chain repeated kernel params");
                if(next.func!=first.func||!same_dim(next.gridDim,first.gridDim)||!same_dim(next.blockDim,first.blockDim)||next.sharedMemBytes!=first.sharedMemBytes)
                    fail("recurring kernel/geometry differs");}
            if(steps==1){const char* kernel_name=hipKernelNameRefByPtr(first.func,a.input.stream);
                std::printf("{\"kind\":\"chain_dispatch\",\"actual_tokens\":%d,\"arm\":\"%s\",\"transport\":\"%s\",\"rank\":%d,\"index\":%d,\"kernel\":%s,\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u]}\n",
                    arm.frame.t,name(),transport_name(transport),r,j,json_string(kernel_name?kernel_name:"unavailable").c_str(),first.gridDim.x,first.gridDim.y,first.gridDim.z,
                    first.blockDim.x,first.blockDim.y,first.blockDim.z);}
        }
        dest.clean.dev=r;ck(cudaGraphInstantiate(&dest.clean.exec,graph.graph,nullptr,nullptr,0),"chain clean instantiate");
        if(!profile)return;
        Definition traced(r);ck(hipGraphClone(&traced.graph,graph.graph),"clone chain definition");
        const auto traced_nodes=linear_kernels(traced.graph,nodes.size());
        std::vector<int> positions{0};
        for(int step=0;step<steps;++step)for(size_t i=1;i<boundary.size();++i)positions.push_back(step*kernels_per_step+boundary[i]);
        dest.marks.init(r,positions.size());
        for(size_t i=0;i<positions.size();++i){const int pos=positions[i];hipGraphNode_t stamp=nullptr;
            ck(hipGraphAddEventRecordNode(&stamp,traced.graph,pos?&traced_nodes[pos-1]:nullptr,pos?1:0,dest.marks.event[i]),"chain stage node");
            if(size_t(pos)<traced_nodes.size())ck(hipGraphAddDependencies(traced.graph,&stamp,&traced_nodes[pos],1),"chain stage edge");}
        size_t traced_count=0;ck(hipGraphGetNodes(traced.graph,nullptr,&traced_count),"chain traced count");
        if(traced_count!=nodes.size()+positions.size())fail("instrumented graph inventory differs");
        dest.stages.dev=r;ck(cudaGraphInstantiate(&dest.stages.exec,traced.graph,nullptr,nullptr,0),"chain stage instantiate");
    }
    ChainMeasurement run(bool instrumented) {
        if(instrumented&&!profile)fail("stage graph unavailable");
        ChainMeasurement m;const uint64_t t0=clock_ns(CLOCK_MONOTONIC);m.monotonic_ns=t0;m.realtime_ns=clock_ns(CLOCK_REALTIME);
        const uint64_t prior=exchange.generation();std::string error;
        if(!exchange.begin(error))fail("chain begin: "+error);
        m.epoch=exchange.generation();if(m.epoch!=prior+1)fail("chain epoch did not advance exactly once");
        const uint64_t t1=clock_ns(CLOCK_MONOTONIC);
        for(int r:order){m.enqueue_begin_us[r]=us(t0,clock_ns(CLOCK_MONOTONIC));{
                On on(r);auto& input=arm.d[r]->input;
                ck(cudaEventRecord(input.begin,input.stream),"chain timer begin");
                ck(cudaGraphLaunch(instrumented?d[r]->stages.exec:d[r]->clean.exec,input.stream),"chain graph launch");
                ck(cudaEventRecord(input.end,input.stream),"chain timer end");}
            m.enqueue_end_us[r]=us(t0,clock_ns(CLOCK_MONOTONIC));}
        const uint64_t t2=clock_ns(CLOCK_MONOTONIC);
        if(!exchange.finish(error))fail("chain finish: "+error);
        const uint64_t t3=clock_ns(CLOCK_MONOTONIC);
        for(int r=0;r<4;++r){On on(r);float ms=0;ck(cudaEventElapsedTime(&ms,arm.d[r]->input.begin,arm.d[r]->input.end),"chain body elapsed");
            m.rank_us[r]=double(ms)*1000.;m.gpu_us=std::max(m.gpu_us,m.rank_us[r]);}
        const uint64_t t4=clock_ns(CLOCK_MONOTONIC);
        m.host_completion_us=us(t0,t3);m.begin_us=us(t0,t1);m.enqueue_us=us(t1,t2);m.finish_witness_us=us(t2,t3);m.query_us=us(t3,t4);
        return m;
    }
    void check(const std::vector<uint8_t>& expected,const char* label) {
        const size_t bytes=size_t(arm.frame.t)*N*sizeof(float);
        if(expected.size()!=bytes)fail("chain expected output extent");
        for(int r=0;r<4;++r){const auto all=d[r]->output.get();
            for(int step=0;step<steps;++step)if(std::memcmp(all.data()+size_t(step)*bytes,expected.data(),bytes))
                fail(std::string(label)+" output mismatch rank="+std::to_string(r)+" step="+std::to_string(step));
            d[r]->output.check();}
    }
    void gates(const std::vector<uint8_t>& expected_a,const std::vector<uint8_t>& expected_b,const std::vector<float>& alternate) {
        run(false);check(expected_a,"chain first A");run(false);check(expected_a,"chain repeated A");
        for(int r=0;r<4;++r)arm.d[r]->input.x.put(alternate);
        run(false);check(expected_b,"chain B");
        for(int r=0;r<4;++r)arm.d[r]->input.x.put(arm.frame.x);
        run(false);check(expected_a,"chain restored A");
        if(profile){run(true);check(expected_a,"clean/stage graph");}
        std::printf("{\"kind\":\"chain_gate\",\"actual_tokens\":%d,\"arm\":\"%s\",\"transport\":\"%s\",\"K\":%d,\"same_graph_ABA\":true,\"all_steps_all_ranks_exact\":true,\"reference\":\"%s\",\"B_scope\":\"diagnostic_minus_0.75_input_with_actual_route_and_shared\",\"epoch_fresh_each_replay\":true,\"output_hash_A\":\"%016llx\"}\n",
            arm.frame.t,name(),transport_name(transport),steps,custom_compute?"independent_local_graph_plus_CPU_ranktree":"independent_one_step_R2_graph_same_arithmetic",(unsigned long long)hash_bytes(expected_a.data(),expected_a.size()));
    }
    void print(const ChainMeasurement& m,int sample_id,int cycle,int sample_order,bool instrumented) {
        std::printf("{\"kind\":\"chain_timing\",\"sample_id\":%d,\"cycle\":%d,\"order\":%d,\"actual_tokens\":%d,\"arm\":\"%s\",\"variant\":\"%s\",\"transport\":\"%s\",\"K\":%d,\"instrumented\":%s,\"epoch\":%llu,\"monotonic_ns\":%llu,\"realtime_ns\":%llu,\"host_completion_us\":%.6f,\"host_begin_us\":%.6f,\"host_enqueue_us\":%.6f,\"host_finish_witness_us\":%.6f,\"host_query_us\":%.6f,\"max_rank_gpu_us\":%.6f,\"rank_gpu_us\":[%.6f,%.6f,%.6f,%.6f],\"rank_enqueue_begin_us\":[%.6f,%.6f,%.6f,%.6f],\"rank_enqueue_end_us\":[%.6f,%.6f,%.6f,%.6f]}\n",
            sample_id,cycle,sample_order,arm.frame.t,name(),variant(),transport_name(transport),steps,instrumented?"true":"false",
            (unsigned long long)m.epoch,(unsigned long long)m.monotonic_ns,(unsigned long long)m.realtime_ns,m.host_completion_us,m.begin_us,m.enqueue_us,m.finish_witness_us,m.query_us,m.gpu_us,
            m.rank_us[0],m.rank_us[1],m.rank_us[2],m.rank_us[3],m.enqueue_begin_us[0],m.enqueue_begin_us[1],m.enqueue_begin_us[2],m.enqueue_begin_us[3],
            m.enqueue_end_us[0],m.enqueue_end_us[1],m.enqueue_end_us[2],m.enqueue_end_us[3]);
        if(!instrumented)return;
        for(int r=0;r<4;++r){On on(r);const auto& event=d[r]->marks.event;
            for(int step=0;step<steps;++step){const size_t first=size_t(step)*stage_names.size();float offset=0;
                if(first)ck(cudaEventElapsedTime(&offset,event[0],event[first]),"stage offset elapsed");
                std::printf("{\"kind\":\"chain_stages\",\"sample_id\":%d,\"rank\":%d,\"step\":%d,\"rank_local_offset_us\":%.6f,\"stage_us\":{",sample_id,r,step,double(offset)*1000.);
                for(size_t i=0;i<stage_names.size();++i){float ms=0;ck(cudaEventElapsedTime(&ms,event[first+i],event[first+i+1]),"stage elapsed");
                    std::printf("%s\"%s\":%.6f",i?",":"",stage_names[i],double(ms)*1000.);}
                std::puts("}}");}
        }
    }
};

std::vector<uint8_t> one_step_reference(Arm& arm) {
    arm.run(true);auto reference=arm.d[0]->out.get();
    for(int r=1;r<4;++r)if(arm.d[r]->out.get()!=reference)fail("one-step reference rank mismatch");
    for(size_t i=0;i<reference.size();i+=4)if(!std::isfinite(load<float>(reference.data()+i)))fail("one-step reference nonfinite");
    return reference;
}
double median(std::vector<double> x) {
    if(x.empty())fail("empty timing sample");std::sort(x.begin(),x.end());
    return x.size()%2?x[x.size()/2]:.5*(x[x.size()/2-1]+x[x.size()/2]);
}
} // namespace

#ifndef STRATA_NEURON_CHAIN_NO_MAIN
int main(int argc,char** argv) {
    try {
        if(argc!=6&&argc!=7)fail("usage: neuron_shard_chain_probe GGUF_CSV ACTUAL_CAPTURE_CSV CYCLES current|push8 clean|stages [LAUNCH_ORDER=0,1,2,3]");
        const int cycles=number(argv[3],1,64);Transport transport;
        if(std::string(argv[4])=="current")transport=Transport::Baseline;
        else if(std::string(argv[4])=="push8")transport=Transport::ChunkPush8;else fail("unknown chain transport");
        const bool profile=std::string(argv[5])=="stages";if(!profile&&std::string(argv[5])!="clean")fail("unknown chain timing mode");
        std::array<int,4> order{0,1,2,3};if(argc==7){const auto fields=split(argv[6]);if(fields.size()!=4)fail("four-rank launch order required");
            std::set<int> unique;for(int i=0;i<4;++i){order[i]=number(fields[i],0,3);unique.insert(order[i]);}if(unique.size()!=4)fail("launch order must be a permutation");}
        std::printf("{\"kind\":\"chain_configuration\",\"revision\":\"P1-chain-v1\",\"component_base\":\"d7b44b14\",\"transport_base\":\"74b26a48\",\"transport\":\"%s\",\"timing_mode\":\"%s\",\"launch_order\":[%d,%d,%d,%d],\"host_clock\":\"CLOCK_MONOTONIC with CLOCK_REALTIME anchor\",\"gpu_clock\":\"per-rank HIP events; cross-device timestamps not aligned\",\"device_switch_restore_in_enqueue\":true,\"clock_lock_requested\":false,\"timed_input\":\"actual captured A at actual width; identical input/routing repeated K times\",\"retained_output_store_replaces_original_store\":true,\"next_step_uses_output\":false,\"model_speed_claim\":false,\"scope_excludes\":\"upstream input replication, shared expert matmul, HC, mixer, KV/session state\"}\n",
            transport_name(transport),argv[5],order[0],order[1],order[2],order[3]);
        for(const char* key:{"STRATA_EXPERT_V2","STRATA_EXPERT_V2K","STRATA_EXP_MODE","STRATA_GROUPED_V1","STRATA_EXPDEC","STRATA_TSUM",
                            "STRATA_HIP_SWIGLU_FUSED","STRATA_Q4_KQUANT_REUSE","STRATA_QWEN4_KQUANT_REUSE","STRATA_LEGACY_EXP"})
            if(const char* value=std::getenv(key);value&&*value)fail(std::string("unset dispatch override: ")+key);
        K::native_grouped_set_v1(false);K::native_expert_set_mode(7,0);
        int devices=0;ck(cudaGetDeviceCount(&devices),"device count");if(devices!=4)fail("exactly four visible devices required");
        for(int r=0;r<4;++r){cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,r),"device properties");
            if(std::string(p.gcnArchName).find("gfx906")==std::string::npos)fail("gfx906 required");
            std::printf("{\"kind\":\"device\",\"rank\":%d,\"name\":%s,\"arch\":%s,\"CU\":%d}\n",r,json_string(p.name).c_str(),json_string(p.gcnArchName).c_str(),p.multiProcessorCount);}
        Weights weights(argv[1],10);if(weights.layout.gu_type!=12||weights.layout.d_type!=13)fail("layer10 actual Q4_K GU / Q5_K down required");
        std::printf("{\"kind\":\"weights\",\"layer\":10,\"bytes\":%zu,\"hash\":\"%016llx\",\"gu_type\":12,\"down_type\":13}\n",weights.blobs.size(),(unsigned long long)hash_bytes(weights.blobs.data(),weights.blobs.size()));
        int sample_id=0;
        for(const auto& path:split(argv[2])){
            Frame frame(path.c_str());if(frame.layer!=10||frame.h[12]!=65536||(frame.t!=2&&frame.t!=3&&frame.t!=8))fail("actual layer10 T2/T3/T8 all-resident already-gated-shared frame required");
            std::printf("{\"kind\":\"chain_fixture\",\"path\":%s,\"actual_tokens\":%d,\"capture_capacity\":%lld,\"probe_capacity\":%d,\"x_hash\":\"%016llx\",\"route_hash\":\"%016llx\"}\n",json_string(path).c_str(),frame.t,(long long)frame.h[10],frame.t,
                (unsigned long long)hash_bytes(frame.x.data(),frame.x.size()*4),(unsigned long long)hash_bytes(frame.ids.data(),frame.ids.size()*4));
            Arm owner(frame,0,weights,1,false),ep(frame,1,weights,2,false),neuron(frame,2,weights,1,false);
            for(Arm* a:{&owner,&ep,&neuron}){a->deterministic();a->print_routes();}
            require_exact(owner.d[0]->out,frame.output,"original owner vs actual capture");
            compare_numerical(ep.d[0]->out,frame.output,"best modulo EP vs capture");verify_neuron(weights,owner,neuron);
            std::array<Arm*,2> arms{&ep,&neuron};std::array<std::vector<uint8_t>,2> expected_a,expected_b;
            std::vector<float> alternate=frame.x;for(float& v:alternate)v=-.75f*v;
            for(int a=0;a<2;++a){expected_a[a]=one_step_reference(*arms[a]);
                for(int r=0;r<4;++r)arms[a]->d[r]->input.x.put(alternate);
                expected_b[a]=one_step_reference(*arms[a]);if(expected_a[a]==expected_b[a])fail("diagnostic B did not change reference");
                for(int r=0;r<4;++r)arms[a]->d[r]->input.x.put(frame.x);
                if(one_step_reference(*arms[a])!=expected_a[a])fail("one-step reference A/B/A mismatch");}
            std::array<std::array<std::unique_ptr<Chain>,2>,2> chains;
            for(int k=0;k<2;++k)for(int a=0;a<2;++a){chains[k][a]=std::make_unique<Chain>(*arms[a],k?16:1,transport,order,profile);
                chains[k][a]->gates(expected_a[a],expected_b[a],alternate);}
            for(int warm=0;warm<3;++warm)for(auto& pair:chains)for(auto& c:pair)c->run(profile);
            std::array<std::array<std::vector<double>,2>,2> gpu,host;
            for(int cycle=0;cycle<cycles;++cycle){int position=0;
                // Alternate K order to bracket clock drift. Each width uses
                // EP/neuron/neuron/EP with no per-step host intervention.
                for(int index=0;index<2;++index){const int k=(cycle&1)?1-index:index;
                    for(int a:{0,1,1,0}){auto& c=*chains[k][a];const auto m=c.run(profile);c.print(m,sample_id++,cycle,position++,profile);
                        gpu[k][a].push_back(m.gpu_us);host[k][a].push_back(m.host_completion_us);}}
            }
            for(int k=0;k<2;++k)for(int a=0;a<2;++a)chains[k][a]->check(expected_a[a],"post-timing all step output");
            for(int a=0;a<2;++a){const double g1=median(gpu[0][a]),g16=median(gpu[1][a]),h1=median(host[0][a]),h16=median(host[1][a]);
                std::printf("{\"kind\":\"chain_slope\",\"actual_tokens\":%d,\"arm\":\"%s\",\"variant\":\"%s\",\"transport\":\"%s\",\"instrumented\":%s,\"samples_per_K\":%zu,\"K1_gpu_p50_us\":%.6f,\"K16_gpu_p50_us\":%.6f,\"gpu_step_slope_us\":%.6f,\"gpu_intercept_us\":%.6f,\"K1_host_p50_us\":%.6f,\"K16_host_p50_us\":%.6f,\"host_step_slope_us\":%.6f,\"estimate\":\"two-point component slope (K16-K1)/15; no 40-layer extrapolation\"}\n",
                    frame.t,arms[a]->name,variant_names[arms[a]->d[0]->variant],transport_name(transport),profile?"true":"false",gpu[0][a].size(),g1,g16,(g16-g1)/15.,g1-(g16-g1)/15.,h1,h16,(h16-h1)/15.);}
            owner.run(true);ep.run(true);neuron.run(true);verify_neuron(weights,owner,neuron);
            require_exact(owner.d[0]->out,frame.output,"owner post chain");
            for(Arm* a:{&owner,&ep,&neuron})for(int r=0;r<a->ranks;++r)a->d[r]->check_inputs();
            std::printf("{\"kind\":\"chain_fixture_pass\",\"actual_tokens\":%d,\"cycles\":%d}\n",frame.t,cycles);
        }
        std::puts("{\"kind\":\"pass\",\"scope\":\"actual-weight repeated component chain; no model or AgentOps qualification\"}");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"neuron_shard_chain_probe: %s\n",e.what());return 1;}
}

#endif // STRATA_NEURON_CHAIN_NO_MAIN
