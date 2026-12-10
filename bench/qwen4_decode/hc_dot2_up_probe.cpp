// Complete-chain discriminator for independent eight-lane DOT2 up rows.
// Every timed Q8 arm includes its image node, reset is outside events.
#define HC_DOT2_SHARED_IMPLEMENTATION 1
#include "hc_dot2_probe.cpp"
#undef HC_DOT2_SHARED_IMPLEMENTATION

namespace {
// Buffer initialization uses the default stream; each probe consumer owns a
// nonblocking stream. Make the allocation handoff explicit, outside all events.
void allocations_ready(){ck(cudaStreamSynchronize(nullptr),"complete default-stream allocation initialization");}
void packed_image(DotChain& chain) {
    if(chain.flow<1)return;
    for(auto& state:chain.states) {
        const auto& f=*state->frame;const auto bytes=state->xn.get();
        for(size_t j=0;j<size_t(chain.t)*D;++j) {
            const size_t row=j/D,i=j%D;
            const uint16_t want=hc_dot2_reference::normalized_half(
                fp32(f.values[AFTER][j]),fp32(f.values[NORM][i]),fp32(f.values[RS][row*H+i/N]));
            const uint16_t got=uint16_t(bytes[2*j])|(uint16_t(bytes[2*j+1])<<8);
            if(got!=want)fail("up-rows corrected normalized FP16 image");
        }
        for(size_t j=size_t(chain.t)*D*2;j<bytes.size();++j)
            if(bytes[j]!=Poison)fail("up-rows inactive scratch changed");
        state->xn.guard();
    }
}
// Matched original BF16 read followed by its ordinary native image producer.
// The persistent BF16 read itself is unchanged; Q8 work is counted explicitly.
struct OriginalImage : Chain {
    std::vector<std::unique_ptr<Buffer>> q,qref;
    OriginalImage(int t,const Frames& f,std::vector<std::unique_ptr<Weights>>& w):Chain(t,0,f,w) {
        for(size_t i=0;i<f.size();++i){q.push_back(std::make_unique<Buffer>(TM*N/32*36));qref.push_back(std::make_unique<Buffer>(TM*N/32*36));}
        allocations_ready();
    }
    ~OriginalImage(){if(stream)(void)cudaStreamSynchronize(stream);}
    void reset(){Chain::reset();for(auto& x:q)ck(cudaMemsetAsync(x->data,Poison,x->bytes,stream),"poison original image");}
    void launch(){for(size_t i=0;i<states.size();++i){states[i]->launch(t,0,stream);K::quantize_q8_1_rows(states[i]->mixed.as<float>(),t,N,q[i]->data,stream);}}
    void eager(){reset();launch();ck(cudaStreamSynchronize(stream),"original image eager");}
    void capture(){ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"original image capture");launch();ck(cudaStreamEndCapture(stream,&graph),"original image capture end");ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"original image instantiate");ck(cudaGraphUpload(exec,stream),"original image upload");ck(cudaStreamSynchronize(stream),"original image join");}
    double replay(){reset();ck(cudaEventRecord(begin,stream),"original image begin");ck(cudaGraphLaunch(exec,stream),"original image launch");ck(cudaEventRecord(end,stream),"original image end");ck(cudaEventSynchronize(end),"original image done");float ms=0;ck(cudaEventElapsedTime(&ms,begin,end),"original image elapsed");return double(ms)*1000;}
    void check(){(void)Chain::verify();for(size_t i=0;i<states.size();++i){ck(cudaMemsetAsync(qref[i]->data,Poison,qref[i]->bytes,stream),"poison original image reference");K::quantize_q8_1_rows(states[i]->mixed.as<float>(),t,N,qref[i]->data,stream);ck(cudaStreamSynchronize(stream),"original image reference join");if(q[i]->get()!=qref[i]->get())fail("original Q8 image reference");q[i]->guard();qref[i]->guard();}}
};
struct PhaseGraph {
    DotChain& chain;int phase;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
    PhaseGraph(DotChain& c,int p):chain(c),phase(p){ck(cudaStreamBeginCapture(c.stream,cudaStreamCaptureModeThreadLocal),"up phase capture");c.launch(p);ck(cudaStreamEndCapture(c.stream,&graph),"up phase end");ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"up phase instantiate");ck(cudaGraphUpload(exec,c.stream),"up phase upload");ck(cudaStreamSynchronize(c.stream),"up phase join");}
    ~PhaseGraph(){if(chain.stream)(void)cudaStreamSynchronize(chain.stream);if(exec)(void)cudaGraphExecDestroy(exec);if(graph)(void)cudaGraphDestroy(graph);}
    double replay(){chain.reset();for(int p=0;p<phase;++p)chain.launch(p);ck(cudaEventRecord(chain.begin,chain.stream),"phase begin");ck(cudaGraphLaunch(exec,chain.stream),"phase launch");ck(cudaEventRecord(chain.end,chain.stream),"phase end");ck(cudaEventSynchronize(chain.end),"phase done");float ms=0;ck(cudaEventElapsedTime(&ms,chain.begin,chain.end),"phase elapsed");return double(ms)*1000;}
    void finish(const std::vector<Snapshot>& canonical){for(int p=phase+1;p<3;++p)chain.launch(p);ck(cudaStreamSynchronize(chain.stream),"phase finish");(void)chain.verify(&canonical);packed_image(chain);}
};
template<class Control>
void complete_pair(Control& control,DotChain& candidate,const char* name,int repeats) {
    for(int warm=0;warm<3;++warm){(void)control.replay();(void)candidate.replay();}
    std::array<std::vector<double>,2> medians;
    for(int round=0;round<4;++round){const bool candidate_first=round==1||round==2;
        for(int arm=0;arm<2;++arm){const bool is_new=(arm==0)==candidate_first;
            std::vector<double> times;for(int r=0;r<repeats;++r)times.push_back(is_new?candidate.replay():control.replay());
            medians[is_new].push_back(median(times));
            std::printf("{\"kind\":\"up_complete_round\",\"T\":%d,\"mode\":%d,\"control\":\"%s\",\"round\":%d,\"candidate\":%s,\"first\":%s,\"chain_us\":%.9f,\"events_us\":[",candidate.t,candidate.mode,name,round,is_new?"true":"false",arm==0?"true":"false",median(times));
            for(size_t j=0;j<times.size();++j)std::printf("%s%.9f",j?",":"",times[j]);std::puts("]}");
        }}
    const double old_us=median(medians[0]),new_us=median(medians[1]);
    std::printf("{\"kind\":\"up_complete_summary\",\"T\":%d,\"mode\":%d,\"control\":\"%s\",\"control_chain_us\":%.9f,\"candidate_chain_us\":%.9f,\"saved_chain_us\":%.9f,\"speedup\":%.9f,\"actual_HC_reads\":%zu,\"image_included\":%s,\"reset_outside_timing\":true}\n",candidate.t,candidate.mode,name,old_us,new_us,old_us-new_us,old_us/new_us,candidate.states.size(),candidate.mode==2?"true":"false");
}
}

int main(int argc,char** argv)try {
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc!=6&&argc!=7)fail("usage: hc_dot2_up_probe PACK FIRST_LIST SECOND_LIST DEVICE REPEATS [WIDTHS_CSV]");
    const int device=number(argv[4],0,3),repeats=number(argv[5],9,9);
    std::vector<int> widths;std::string value;std::istringstream input(argc==7?argv[6]:"1,2,3,4,5,6,7,8");
    while(std::getline(input,value,',')){const int t=number(value.c_str(),1,8);if(std::find(widths.begin(),widths.end(),t)!=widths.end())fail("duplicate width");widths.push_back(t);}
    if(widths.empty()||(argc==7&&std::string(argv[6]).back()==','))fail("empty widths");
    for(const char* key:{"STRATA_GR_V3","STRATA_GR_SPLIT","STRATA_Q4_HC_CHUNK4","STRATA_Q4_HC_DIRECT","STRATA_HC_PERSIST","STRATA_HC_Q8","STRATA_QFUSE"}){const char* v=std::getenv(key);if(v&&std::strcmp(v,"0"))fail("unqualified HC override");}
    const auto first=load_list(argv[2]),second=load_list(argv[3]);paired_inputs(first,second);
    ck(cudaSetDevice(device),"select up-rows device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"up-rows properties");
    if(std::string(prop.gcnArchName).rfind("gfx906",0)||prop.warpSize!=64)fail("gfx906 wave64 required");
    K::fused_gr_check();K::fused_gr_set_fast(1);ck(cudaGetLastError(),"native control admission");
    Pack pack(argv[1]);std::vector<std::unique_ptr<Weights>> weights;std::vector<std::unique_ptr<HalfWeights>> half;
    for(const auto& f:first){weights.push_back(std::make_unique<Weights>(pack,*f));half.push_back(std::make_unique<HalfWeights>(*weights.back()));}
    Chain original8(TM,0,first,weights);allocations_ready();original8.eager();(void)original8.verify();original8.upload(second);original8.eager();(void)original8.verify();
    DotChain canonical(TM,0,first,weights,half);allocations_ready();canonical.eager();const auto a=canonical.verify();
    for(size_t i=0;i<first.size();++i)fp64_reference(*first[i],*half[i],a[i]);
    canonical.upload(second);canonical.eager();const auto b=canonical.verify();
    for(size_t i=0;i<second.size();++i)fp64_reference(*second[i],*half[i],b[i]);
    for(int t:widths)for(int mode=0;mode<3;++mode) {
        DotChain candidate(t,mode,first,weights,half,2);allocations_ready();candidate.eager();(void)candidate.verify(&a);packed_image(candidate);candidate.capture();
        (void)candidate.replay();(void)candidate.verify(&a);packed_image(candidate);
        candidate.upload(second);(void)candidate.replay();(void)candidate.verify(&b);packed_image(candidate);
        candidate.upload(first);(void)candidate.replay();(void)candidate.verify(&a);packed_image(candidate);
        size_t nodes=0;ck(cudaGraphGetNodes(candidate.graph,nullptr,&nodes),"up graph nodes");
        if(nodes!=first.size()*size_t(mode==2?4:3))fail("up graph must include complete image chain");
        std::printf("{\"kind\":\"up_graph_A_B_A\",\"T\":%d,\"mode\":%d,\"nodes\":%zu,\"same_allocations_and_graph\":true,\"exact_retained_dot2_target\":true,\"PASS\":true}\n",t,mode,nodes);
        if(mode==1)continue;
        DotChain previous(t,mode,first,weights,half,1);allocations_ready();previous.eager();(void)previous.verify(&a);packed_image(previous);previous.capture();
        if(mode==0){Chain baseline(t,0,first,weights);allocations_ready();baseline.eager();const auto old=baseline.verify();baseline.capture();complete_pair(baseline,candidate,"original_bf16",repeats);(void)baseline.verify(&old);}
        else {OriginalImage baseline(t,first,weights);baseline.eager();baseline.check();baseline.capture();complete_pair(baseline,candidate,"original_bf16_native_image",repeats);baseline.check();}
        complete_pair(previous,candidate,"pack_once_old_up",repeats);
        (void)previous.verify(&a);(void)candidate.verify(&a);packed_image(candidate);
        for(DotChain* chain:{&previous,&candidate})for(int phase=0;phase<3;++phase) {
            PhaseGraph graph(*chain,phase);for(int warm=0;warm<3;++warm)(void)graph.replay();
            std::vector<double> times;for(int r=0;r<repeats;++r)times.push_back(graph.replay());graph.finish(a);
            std::printf("{\"kind\":\"up_phase\",\"T\":%d,\"mode\":%d,\"flow\":%d,\"phase\":%d,\"chain_us\":%.9f,\"per_HC_us\":%.9f,\"actual_HC_reads\":%zu,\"prepared_inputs_outside_events\":true,\"additive_model_budget_claim\":false,\"events_us\":[",t,mode,chain->flow,phase,median(times),median(times)/first.size(),first.size());
            for(size_t j=0;j<times.size();++j)std::printf("%s%.9f",j?",":"",times[j]);std::puts("]}");
        }
    }
    for(size_t i=0;i<weights.size();++i){weights[i]->check();half[i]->check();}
    std::printf("{\"status\":\"PASS_HC_UP_ROWS_COMPONENT\",\"original_capture_exact\":true,\"retained_dot2_target_exact\":true,\"packed_image_exact\":true,\"prefix_prefill_Q8_A_B_A\":true,\"Q8_node_included_in_timing\":true,\"model_dispatch_changed\":false}\n");return 0;
}catch(const std::exception& e){std::fprintf(stderr,"hc_dot2_up_probe: %s\n",e.what());return 1;}
