// Retained numerical target, changed operand dataflow. No model dispatch.
#define HC_DOT2_SHARED_IMPLEMENTATION 1
#include "hc_dot2_probe.cpp"
#undef HC_DOT2_SHARED_IMPLEMENTATION

namespace {
void packed_image(DotChain& chain) {
    if(chain.flow!=1)return;
    for(auto& state:chain.states) {
        const auto& f=*state->frame;
        const auto bytes=state->xn.get();
        for(size_t j=0;j<size_t(chain.t)*D;++j) {
            const size_t row=j/D,i=j%D;
            const uint16_t want=hc_dot2_reference::normalized_half(
                fp32(f.values[AFTER][j]),fp32(f.values[NORM][i]),fp32(f.values[RS][row*H+i/N]));
            const uint16_t got=uint16_t(bytes[2*j])|(uint16_t(bytes[2*j+1])<<8);
            if(got!=want){char message[256];std::snprintf(message,sizeof message,
                "pack-once normalized FP16 image layer=%d half=%d window=%lld mode=%d word=%zu got=%04x expected=%04x",
                f.layer(),f.half(),(long long)f.h[10],chain.mode,j,unsigned(got),unsigned(want));fail(message);}
        }
        for(size_t j=size_t(chain.t)*D*2;j<bytes.size();++j)
            if(bytes[j]!=Poison)fail("pack-once inactive scratch changed");
        state->xn.guard();
    }
}
struct PhaseGraph {
    DotChain& chain;int phase;
    cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
    PhaseGraph(DotChain& c,int p):chain(c),phase(p) {
        ck(cudaStreamBeginCapture(c.stream,cudaStreamCaptureModeThreadLocal),"phase capture begin");
        c.launch(p);ck(cudaStreamEndCapture(c.stream,&graph),"phase capture end");
        ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"phase instantiate");
        ck(cudaGraphUpload(exec,c.stream),"phase upload");ck(cudaStreamSynchronize(c.stream),"phase graph join");
    }
    ~PhaseGraph(){if(chain.stream)(void)cudaStreamSynchronize(chain.stream);if(exec)(void)cudaGraphExecDestroy(exec);if(graph)(void)cudaGraphDestroy(graph);}
    double replay() {
        chain.reset();
        for(int p=0;p<phase;++p)chain.launch(p);
        ck(cudaEventRecord(chain.begin,chain.stream),"phase begin");
        ck(cudaGraphLaunch(exec,chain.stream),"phase launch");
        ck(cudaEventRecord(chain.end,chain.stream),"phase end");
        ck(cudaEventSynchronize(chain.end),"phase complete");float ms=0;
        ck(cudaEventElapsedTime(&ms,chain.begin,chain.end),"phase elapsed");return double(ms)*1000;
    }
    void finish(const std::vector<Snapshot>& canonical) {
        for(int p=phase+1;p<(chain.flow?3:2);++p)chain.launch(p);
        ck(cudaStreamSynchronize(chain.stream),"phase canonical finish");
        (void)chain.verify(&canonical);packed_image(chain);
    }
};
template<class Control>
void complete_pair(Control& control,DotChain& candidate,const char* name,int repeats) {
    for(int warm=0;warm<3;++warm){(void)control.replay();(void)candidate.replay();}
    std::array<std::vector<double>,2> medians;
    for(int round=0;round<4;++round){const bool candidate_first=round==1||round==2;
        for(int arm=0;arm<2;++arm){const bool is_new=(arm==0)==candidate_first;
            std::vector<double> times;for(int r=0;r<repeats;++r)times.push_back(is_new?candidate.replay():control.replay());
            medians[is_new].push_back(median(times));
            std::printf("{\"kind\":\"pack_complete_round\",\"T\":%d,\"control\":\"%s\",\"round\":%d,\"packed\":%s,\"first\":%s,\"chain_us\":%.9f,\"repeats\":%d,\"events_us\":[",candidate.t,name,round,is_new?"true":"false",arm==0?"true":"false",median(times),repeats);
            for(size_t j=0;j<times.size();++j)std::printf("%s%.9f",j?",":"",times[j]);std::puts("]}");
        }}
    const double old_us=median(medians[0]),new_us=median(medians[1]);
    std::printf("{\"kind\":\"pack_complete_summary\",\"T\":%d,\"control\":\"%s\",\"control_chain_us\":%.9f,\"packed_chain_us\":%.9f,\"saved_chain_us\":%.9f,\"speedup\":%.9f,\"actual_HC_reads\":%zu,\"reset_outside_timing\":true}\n",candidate.t,name,old_us,new_us,old_us-new_us,old_us/new_us,candidate.states.size());
}
}

int main(int argc,char** argv)try {
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc!=6&&argc!=7)fail("usage: hc_dot2_pack_probe PACK FIRST_LIST SECOND_LIST DEVICE REPEATS [WIDTHS_CSV]");
    const int device=number(argv[4],0,3),repeats=number(argv[5],1,100);
    std::vector<int> widths;std::string value;std::istringstream input(argc==7?argv[6]:"1,2,3,4,5,6,7,8");
    while(std::getline(input,value,',')){const int t=number(value.c_str(),1,8);if(std::find(widths.begin(),widths.end(),t)!=widths.end())fail("duplicate width");widths.push_back(t);}
    if(widths.empty()||(argc==7&&std::string(argv[6]).back()==','))fail("empty widths");
    for(const char* key:{"STRATA_GR_V3","STRATA_GR_SPLIT","STRATA_Q4_HC_CHUNK4","STRATA_Q4_HC_DIRECT","STRATA_HC_PERSIST","STRATA_HC_Q8","STRATA_QFUSE"}){const char* v=std::getenv(key);if(v&&std::strcmp(v,"0"))fail("unqualified HC override");}
    const auto first=load_list(argv[2]),second=load_list(argv[3]);paired_inputs(first,second);
    ck(cudaSetDevice(device),"select pack-once device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"pack-once properties");
    if(std::string(prop.gcnArchName).rfind("gfx906",0)||prop.warpSize!=64)fail("gfx906 wave64 required");
    K::fused_gr_check();K::fused_gr_set_fast(1);ck(cudaGetLastError(),"native control admission");
    Pack pack(argv[1]);std::vector<std::unique_ptr<Weights>> weights;std::vector<std::unique_ptr<HalfWeights>> half;
    for(const auto& f:first){weights.push_back(std::make_unique<Weights>(pack,*f));half.push_back(std::make_unique<HalfWeights>(*weights.back()));}
    Chain original8(TM,0,first,weights);original8.eager();(void)original8.verify();
    original8.upload(second);original8.eager();(void)original8.verify();
    DotChain canonical(TM,0,first,weights,half);canonical.eager();const auto a=canonical.verify();
    for(size_t i=0;i<first.size();++i)fp64_reference(*first[i],*half[i],a[i]);
    canonical.upload(second);canonical.eager();const auto b=canonical.verify();
    for(size_t i=0;i<second.size();++i)fp64_reference(*second[i],*half[i],b[i]);
    for(int t:widths) {
        Chain baseline(t,0,first,weights);baseline.eager();const auto old=baseline.verify();baseline.capture();
        DotChain repeated(t,0,first,weights,half,0);repeated.eager();(void)repeated.verify(&a);repeated.capture();
        for(int mode=0;mode<3;++mode) {
            DotChain candidate(t,mode,first,weights,half,1);candidate.eager();(void)candidate.verify(&a);packed_image(candidate);candidate.capture();
            (void)candidate.replay();(void)candidate.verify(&a);packed_image(candidate);
            candidate.upload(second);(void)candidate.replay();(void)candidate.verify(&b);packed_image(candidate);
            candidate.upload(first);(void)candidate.replay();(void)candidate.verify(&a);packed_image(candidate);
            std::printf("{\"kind\":\"pack_graph_A_B_A\",\"T\":%d,\"mode\":%d,\"same_allocations_and_graph\":true,\"exact_retained_dot2_target\":true,\"PASS\":true}\n",t,mode);
            if(mode)continue;
            complete_pair(baseline,candidate,"original_bf16",repeats);
            complete_pair(repeated,candidate,"repeated_fp16",repeats);
            (void)baseline.verify(&old);(void)repeated.verify(&a);(void)candidate.verify(&a);packed_image(candidate);
            for(DotChain* chain:{&repeated,&candidate})for(int phase=0;phase<(chain->flow?3:2);++phase) {
                PhaseGraph graph(*chain,phase);for(int warm=0;warm<3;++warm)(void)graph.replay();
                std::vector<double> times;for(int r=0;r<repeats;++r)times.push_back(graph.replay());graph.finish(a);
                std::printf("{\"kind\":\"pack_phase\",\"T\":%d,\"flow\":%d,\"phase\":%d,\"chain_us\":%.9f,\"per_HC_us\":%.9f,\"actual_HC_reads\":%zu,\"prepared_inputs_outside_events\":true,\"additive_model_budget_claim\":false,\"events_us\":[",t,chain->flow,phase,median(times),median(times)/first.size(),first.size());
                for(size_t j=0;j<times.size();++j)std::printf("%s%.9f",j?",":"",times[j]);std::puts("]}");
            }
        }
    }
    for(size_t i=0;i<weights.size();++i){weights[i]->check();half[i]->check();}
    std::printf("{\"status\":\"PASS_HC_PACK_ONCE_COMPONENT\",\"original_capture_exact\":true,\"retained_dot2_target_exact\":true,\"packed_image_exact\":true,\"prefix_prefill_Q8_A_B_A\":true,\"model_dispatch_changed\":false}\n");return 0;
}catch(const std::exception& e){std::fprintf(stderr,"hc_dot2_pack_probe: %s\n",e.what());return 1;}
