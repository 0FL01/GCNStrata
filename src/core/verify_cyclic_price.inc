// Destructive process-terminal benchmark. Not a serving mode. One real pending
// T8 block; freeze its owner cuts and replay the same computation at different
// virtual stage release times. No tokens, state or helper results published.
struct PriceRing {
    struct Wire {
        alignas(64) uint32_t ready;
        alignas(64) uint32_t error;
        alignas(64) float payload[8 * (2048 * 5 + 4)];
    } edges[7], frozen[3];
};
static thread_local struct PricingContext {
    PriceRing* ring;
    uint32_t* counter;
    int passes, cut;
} price22{};

[[noreturn]] void Verifier::price_cyclic(const int32_t* tokens, int64_t pos) {
    using namespace strata::kernels;
    const auto fail=[](const char* reason) {
        std::fprintf(stderr,"CYCLIC22_REJECT %s\n",reason); std::fflush(stderr); std::_Exit(83);
    };
    auto check=[&](cudaError_t e){if(e!=cudaSuccess) fail(cudaGetErrorString(e));};
    Verifier* owner[4]={};
    int n=0;
    for (auto v=this; v; v=v->next_) {
        if (n>=4 || v->device_!=n || v->lb_!=n*10 || v->le_!=n*10+10 || v->max_t_!=8 || v->released_ ||
            v->primary_commit_live_ || v->batch_rec_ || v->loop_steps_ || v->prof_on_ || v->exact_slots_.size()!=2560)
            fail("layout");
        owner[n++]=v;
    }
    if (n!=4 || !ss_->ple.ready() || !ple_stage() || qwen4_micro_pipeline_setting()!=4 || g_test_drop ||
        g_test_stall || qwen4_phase_trace_requested() || qwen4_micro_trace_requested()) fail("settings");
    PriceRing *host=nullptr,*dev[4]={};
    check(cudaHostAlloc((void**)&host,sizeof(PriceRing),cudaHostAllocMapped|cudaHostAllocPortable));
    std::memset(host,0,sizeof *host);
    const int hs=NG_HIST*NG_HC_DIM;
    const auto shape=shapes_of(*g_);
    const int ts=(shape.idx_block-1)*g_->idx_key_dim;
    uint32_t* count[4]={}; float* save[4]={};
    for(int k=0;k<4;k++) {
        const OnDevice on(k); auto v=owner[k]; v->refresh_ar();
        if (!v->ar_on() || !v->h_plan_err_ || !v->h_res_ || std::memcmp(v->h_res_+k*2560,v->exact_slots_.data(),2560*sizeof(int32_t))) fail("residency");
        check(cudaStreamSynchronize(v->cs_));
        check(cudaHostGetDevicePointer((void**)&dev[k],host,0));
        check(cudaMalloc((void**)&count[k],64)); check(cudaMemset(count[k],0,64));
        auto& ss=*v->ss_;
        check(cudaMalloc((void**)&save[k],4*(hs+ss.qsa_alloc*ts)));
        if (!k) check(cudaMemcpy(save[k],ss.ple.hist,4*hs,cudaMemcpyDeviceToDevice));
        for(int i=0;i<ss.qsa_alloc;i++) check(cudaMemcpy(save[k]+hs+i*ts,ss.qsa_states[ss.qsa_ord0+i].idx_tail,4*ts,cudaMemcpyDeviceToDevice));
    }
    uint32_t ple_rows[8*PLE_N_HEADS]; int32_t prev[2]={ss_->ple_prev[0],ss_->ple_prev[1]};
    for(int i=0;i<8;i++) { ngram_rows(tokens+i,prev,1,ss_->ple.consts,ple_rows+i*PLE_N_HEADS);prev[0]=prev[1];prev[1]=tokens[i]; }
    std::string err;
    if (!ss_->ple.table->gather_batch(ple_rows,8,h_ple_,err)) fail("PLE");
    for (int T : {2,4,6,8}) {
        cudaGraphExec_t ex[2][4]={};
        for(int k=0;k<4;k++) {
            auto v=owner[k]; const OnDevice on(k); v->stage_inputs(T,tokens,pos);
            *(volatile uint32_t*)v->h_flag_=1;
            for(int c=0;c<2;c++) {
                price22={dev[k],count[k],1+c,5};
                check(cudaStreamBeginCapture(v->cs_,cudaStreamCaptureModeThreadLocal));
                if (!v->record_window(T,v->cs_,err)) fail(err.c_str());
                cudaGraph_t graph=nullptr;check(cudaStreamEndCapture(v->cs_,&graph));price22={};
                check(cudaGraphInstantiate(&ex[c][k],graph,0));check(cudaGraphDestroy(graph));
                check(cudaGraphUpload(ex[c][k],v->cs_));check(cudaStreamSynchronize(v->cs_));
            }
            size_t free=0,all=0;check(cudaMemGetInfo(&free,&all));if(free<v->exact_reserve_)fail("post-capture reserve");
        }
        // Baseline receives live dependencies. The timing surrogate honors all
        // seven releases, reading frozen owner inputs for the three edges whose
        // numerical predecessor is now later in the schedule. The four local
        // midpoints are actually sent and reloaded through mapped memory.
        std::vector<float> gold[4];
        for(int rep=-4;rep<40;rep++) {
            const int c=((rep+4)%4==1 || (rep+4)%4==2);
            for(auto& e:host->edges) e.ready=e.error=0;
            for(int k=0;k<4;k++) {
                const OnDevice on(k);auto v=owner[k];auto& ss=*v->ss_;
                *v->h_plan_err_=0;
                if(!k)check(cudaMemcpyAsync(ss.ple.hist,save[k],4*hs,cudaMemcpyDeviceToDevice,v->cs_));
                for(int i=0;i<ss.qsa_alloc;i++) check(cudaMemcpyAsync(ss.qsa_states[ss.qsa_ord0+i].idx_tail,save[k]+hs+i*ts,4*ts,cudaMemcpyDeviceToDevice,v->cs_));
                check(cudaStreamSynchronize(v->cs_));
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);_mm_sfence();
            const auto t0=Clock::now();
            for(int k=0;k<4;k++){const OnDevice on(k);check(cudaGraphLaunch(ex[c][k],owner[k]->cs_));}
            for(int k=3;k>=0;k--){const OnDevice on(k);check(cudaStreamSynchronize(owner[k]->cs_));}
            const auto elapsed=ms_since(t0);
            for(int i=0;i<(c?7:3);i++) if(host->edges[i].error || host->edges[i].ready!=uint32_t(T/2))fail("edge");
            for(int k=0;k<4;k++) {
                const OnDevice on(k);auto v=owner[k];if(*v->h_plan_err_)fail("plan");
                std::vector<float> state(T*(5*2048+4));
                check(cudaMemcpy(state.data(),v->R_,T*8192*4,cudaMemcpyDeviceToHost));
                check(cudaMemcpy(state.data()+T*8192,v->bo_,T*2048*4,cudaMemcpyDeviceToHost));
                check(cudaMemcpy(state.data()+T*10240,v->inj2_,T*4*4,cudaMemcpyDeviceToHost));
                if(rep==-4) {
                    for(float z:state)if(!std::isfinite(z))fail("nonfinite");
                    gold[k]=state;
                    if(k<3)std::memcpy(host->frozen[k].payload,state.data(),state.size()*4);
                }
                if(std::memcmp(state.data(),gold[k].data(),state.size()*4))fail("owner output mismatch");
                if(k<3 && std::memcmp(host->edges[k+(c?4:0)].payload,state.data(),state.size()*4))fail("wire mismatch");
            }
            std::fprintf(stderr,"CYCLIC22 T=%d pass=%d rep=%d ms=%.6f exact=4\n",T,c+1,rep,elapsed);
            progress_beat();
        }
        for(int k=0;k<4;k++){const OnDevice on(k); for(auto& a:ex)check(cudaGraphExecDestroy(a[k]));}
    }
    std::fprintf(stderr,"CYCLIC22_PASS body_only_no_commit pos=%lld\n",(long long)pos);
    std::fflush(stderr); std::_Exit(0);
}
