// Rotated retained actual rows discriminate bulk weight reuse and block bases.
// Every eight-row block rotates its captured-row mapping by one. Full model
// prefill remains a separate hardware gate against selected HPA production.
#define HC_DOT2_SHARED_IMPLEMENTATION 1
#include "hc_dot2_probe.cpp"
#undef HC_DOT2_SHARED_IMPLEMENTATION

namespace {
int captured_row(int row) { return (row + row / TM) % TM; }
struct BulkState {
    int n,capacity; Weights& weight; HalfWeights& half; const Frame* frame;
    Buffer r,lo,rs,io,mixed,packed,bf,fp;
    std::vector<uint32_t> input;
    BulkState(int count,const Frame& f,Weights& w,HalfWeights& h)
        :n(count),capacity(count+3),weight(w),half(h),frame(&f),r(size_t(capacity)*D*4),
         lo(size_t(capacity)*L*4),rs(size_t(capacity)*H*4),io(size_t(capacity)*H*4),
         mixed(size_t(capacity)*N*4),packed(size_t(capacity)*D*2),
         bf(size_t(capacity)*N*2),fp(size_t(capacity)*N*2) { upload(f); }
    void upload(const Frame& f) {
        if(f.values[NORM]!=weight.hn||f.t()!=TM)fail("bulk input weights/rows differ");
        frame=&f;input.assign(size_t(capacity)*D,PoisonWord);
        for(int row=0;row<n;++row)std::copy_n(f.values[AFTER].begin()+size_t(captured_row(row))*D,D,input.begin()+size_t(row)*D);
        r.put(input.data(),r.bytes);
    }
    void reset(cudaStream_t stream) {
        for(auto* b:{&lo,&rs,&io,&mixed,&packed,&bf,&fp})ck(cudaMemsetAsync(b->data,Poison,b->bytes,stream),"bulk output reset");
    }
    void launch(int flow,cudaStream_t stream) {
        K::FusedGrArgs a{};a.R=r.as<float>();a.R_out=r.as<float>();a.apply=false;
        a.w_norm=weight.norm.as<float>();a.w_down=half.down.as<uint16_t>();
        a.w_up=half.up.as<uint16_t>();a.w_inject=half.inject.as<uint16_t>();
        a.eps=fp32(uint32_t(frame->h[16]));a.lo=lo.as<float>();a.rs=rs.as<float>();
        a.inject_out=io.as<float>();a.mixed=mixed.as<float>();
        K::qwen4_hc_dot2_probe_batch(a,n,bf.as<uint16_t>(),fp.as<uint16_t>(),packed.data,packed.bytes,flow,-1,stream);
    }
    void check(const Snapshot& expected) {
        const std::array<Buffer*,4> buffers={&lo,&rs,&io,&mixed};const int widths[4]={L,H,H,N};
        for(int part=0;part<4;++part){std::vector<uint32_t> want(size_t(capacity)*widths[part],PoisonWord);
            for(int row=0;row<n;++row)std::copy_n(expected[part].begin()+size_t(captured_row(row))*widths[part],widths[part],want.begin()+size_t(row)*widths[part]);
            compare(buffers[part]->words(),want,"bulk own-target repeated actual row");}
        r.equals(input.data(),r.bytes,"bulk immutable residual including inactive tail");
        std::vector<uint16_t> want_p(size_t(capacity)*D,0xa7a7),want_b(size_t(capacity)*N,0xa7a7),want_f=want_b;
        for(int row=0;row<n;++row){const int old=captured_row(row);
            for(int i=0;i<D;++i)want_p[size_t(row)*D+i]=hc_dot2_reference::normalized_half(
                fp32(frame->values[AFTER][size_t(old)*D+i]),fp32(frame->values[NORM][i]),fp32(expected[NEW_RS][size_t(old)*H+i/N]));
            for(int i=0;i<N;++i){const float v=fp32(expected[NEW_MIX][size_t(old)*N+i]);
                want_b[size_t(row)*N+i]=K::bf16_from_f32(v);want_f[size_t(row)*N+i]=K::f16_from_f32(v);}}
        packed.equals(want_p.data(),packed.bytes,"bulk normalized FP16 image");
        bf.equals(want_b.data(),bf.bytes,"bulk BF16 output image");fp.equals(want_f.data(),fp.bytes,"bulk FP16 output image");
        for(auto* b:{&r,&lo,&rs,&io,&mixed,&packed,&bf,&fp})b->guard();
    }
};
struct BulkChain {
    int n,flow;cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
    cudaEvent_t begin=nullptr,end=nullptr;std::vector<std::unique_ptr<BulkState>> states;
    BulkChain(int count,int variant,const Frames& frames,std::vector<std::unique_ptr<Weights>>& weights,
              std::vector<std::unique_ptr<HalfWeights>>& halves):n(count),flow(variant){
        ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"bulk stream");
        ck(cudaEventCreate(&begin),"bulk begin event");ck(cudaEventCreate(&end),"bulk end event");
        for(size_t i=0;i<frames.size();++i)states.push_back(std::make_unique<BulkState>(n,*frames[i],*weights[i],*halves[i]));
        ck(cudaStreamSynchronize(nullptr),"bulk allocation initialization handoff");
    }
    ~BulkChain(){if(stream)(void)cudaStreamSynchronize(stream);if(exec)(void)cudaGraphExecDestroy(exec);if(graph)(void)cudaGraphDestroy(graph);if(begin)(void)cudaEventDestroy(begin);if(end)(void)cudaEventDestroy(end);if(stream)(void)cudaStreamDestroy(stream);}
    void reset(){for(auto& s:states)s->reset(stream);}
    void launch(){for(auto& s:states)s->launch(flow,stream);ck(cudaGetLastError(),"bulk complete-chain launch");}
    void upload(const Frames& frames){ck(cudaStreamSynchronize(stream),"bulk upload consumer join");for(size_t i=0;i<frames.size();++i)states[i]->upload(*frames[i]);ck(cudaStreamSynchronize(nullptr),"bulk changed-payload handoff");}
    void eager(){reset();launch();ck(cudaStreamSynchronize(stream),"bulk eager completion");}
    void check(const std::vector<Snapshot>& expected){for(size_t i=0;i<states.size();++i)states[i]->check(expected[i]);}
    void capture(){ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"bulk capture begin");launch();ck(cudaStreamEndCapture(stream,&graph),"bulk capture end");
        ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"bulk graph instantiate");ck(cudaGraphUpload(exec,stream),"bulk graph upload");ck(cudaStreamSynchronize(stream),"bulk graph upload join");
        size_t nodes=0;ck(cudaGraphGetNodes(graph,nullptr,&nodes),"bulk graph node count");if(nodes!=states.size()*3)fail("bulk full graph must include pack/down/up+images");}
    double replay(){reset();ck(cudaEventRecord(begin,stream),"bulk time begin");ck(cudaGraphLaunch(exec,stream),"bulk graph replay");ck(cudaEventRecord(end,stream),"bulk time end");ck(cudaEventSynchronize(end),"bulk timing join");float ms=0;ck(cudaEventElapsedTime(&ms,begin,end),"bulk event interval");return double(ms)*1000;}
};
}
int main(int argc,char** argv)try{
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc!=7)fail("usage: hc_dot2_bulk_probe PACK FIRST_LIST SECOND_LIST DEVICE LAYER_PAIR WIDTHS_CSV");
    const int device=number(argv[4],0,3),pair=number(argv[5],0,3);
    auto first=load_list(argv[2]),second=load_list(argv[3]);paired_inputs(first,second);
    if(first.size()!=8)fail("retained four-layer fixture required");
    Frames a,b;for(int half=0;half<2;++half){a.push_back(std::move(first[pair*2+half]));b.push_back(std::move(second[pair*2+half]));}
    std::vector<int> widths;std::string value;std::istringstream input(argv[6]);
    while(std::getline(input,value,',')){int n=number(value.c_str(),1,512);if(std::find(widths.begin(),widths.end(),n)!=widths.end())fail("duplicate bulk width");widths.push_back(n);}
    if(widths.empty()||std::string(argv[6]).back()==',')fail("empty bulk width");
    ck(cudaSetDevice(device),"bulk device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"bulk properties");
    if(std::string(prop.gcnArchName).rfind("gfx906",0)||prop.warpSize!=64)fail("bulk gfx906 wave64 required");
    Pack pack(argv[1]);std::vector<std::unique_ptr<Weights>> weights;std::vector<std::unique_ptr<HalfWeights>> halves;
    for(auto& f:a){weights.push_back(std::make_unique<Weights>(pack,*f));halves.push_back(std::make_unique<HalfWeights>(*weights.back()));}
    DotChain canonical(TM,1,a,weights,halves,2);ck(cudaStreamSynchronize(nullptr),"canonical allocation handoff");canonical.eager();auto ca=canonical.verify();
    for(size_t i=0;i<a.size();++i)fp64_reference(*a[i],*halves[i],ca[i]);
    canonical.upload(b);ck(cudaStreamSynchronize(nullptr),"canonical changed input handoff");canonical.eager();auto cb=canonical.verify();
    for(size_t i=0;i<b.size();++i)fp64_reference(*b[i],*halves[i],cb[i]);
    for(int n:widths){BulkChain control(n,2,a,weights,halves),candidate(n,3,a,weights,halves);
        for(auto* chain:{&control,&candidate}){chain->eager();chain->check(ca);chain->capture();(void)chain->replay();chain->check(ca);
            chain->upload(b);(void)chain->replay();chain->check(cb);chain->upload(a);(void)chain->replay();chain->check(ca);}
        for(int warm=0;warm<3;++warm){(void)control.replay();(void)candidate.replay();}
        std::array<std::vector<double>,2> medians;
        for(int round=0;round<4;++round)for(int turn=0;turn<2;++turn){const bool is_new=(turn==0)==(round==1||round==2);auto& chain=is_new?candidate:control;
            std::vector<double> times;for(int repeat=0;repeat<9;++repeat)times.push_back(chain.replay());const double us=median(times);medians[is_new].push_back(us);
            std::printf("{\"kind\":\"hc_bulk_complete_round\",\"T\":%d,\"flow\":%d,\"round\":%d,\"first\":%s,\"chain_us\":%.9f,\"events_us\":[",n,chain.flow,round,turn==0?"true":"false",us);
            for(size_t i=0;i<times.size();++i)std::printf("%s%.9f",i?",":"",times[i]);std::puts("]}");}
        control.check(ca);candidate.check(ca);
        std::printf("{\"kind\":\"hc_bulk_summary\",\"T\":%d,\"actual_HC_reads\":%zu,\"layer\":%d,\"control_us\":%.9f,\"candidate_us\":%.9f,\"ratio\":%.9f,\"same_target_exact\":true,\"both_images_included\":true,\"repeated_actual_T8_rows\":true,\"rotating_captured_rows\":true,\"selected_HPA_comparison\":false}\n",n,a.size(),a[0]->layer(),median(medians[0]),median(medians[1]),median(medians[1])/median(medians[0]));
    }
    for(size_t i=0;i<weights.size();++i){weights[i]->check();halves[i]->check();}
    std::printf("{\"status\":\"PASS_HC_DOT2_BULK_REUSE_COMPONENT\",\"compared_words\":%zu,\"full_model_speed_claim\":false}\n",compared_words);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"hc_dot2_bulk_probe: %s\n",e.what());return 1;}
