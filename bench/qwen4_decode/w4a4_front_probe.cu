// Same ELF, original front IQ4_XS/Q5_K versus Phase front32 only. No engine hook.
#define STRATA_W4A4_G16_PROBE_NO_MAIN 1
#include "w4a4_g16_expert_probe.cu"

int main(int argc,char** argv)try{
    need(argc==6,"usage: w4a4_front_probe MODE(2|3|512) ITERS LAYER BANK CAPTURE");
    const int t=number(argv[1],2,512),iterations=number(argv[2],1,100),layer=number(argv[3],0,7);
    need(t==2||t==3||t==512,"exact admitted width");const bool bulk=t==512;
    need(std::fesetround(FE_TONEAREST)==0,"CPU nearest-even rounding");
    Weights weights(argv[4],bulk?224:24);
    const Frame frame=bulk?actual_prefill_frame(argv[5],layer):Frame(argv[5]);
    need(frame.t==t&&frame.layer==layer&&weights.layer==layer&&frame.h[12]==65536&&
         weights.layout.gu_type==23&&weights.layout.d_type==13,"original front capture identity");
    need(bulk||(frame.h[2]==0&&frame.h[3]==10),"original sequential owner-0 capture");
    need(std::set<int>(frame.ids.begin(),frame.ids.end())==std::set<int>(weights.ids.begin(),weights.ids.end()),"exact route bank coverage");
    auto layout=weights.layout;layout.down_off=K::kQwen4W4A4GuBytes;layout.bytes=K::kQwen4W4A4ExpertBytes;
    std::vector<uint8_t> packed(weights.ids.size()*layout.bytes);std::string err;
    for(size_t i=0;i<weights.ids.size();++i)
        need(K::qwen4_w4a4_pack_front32_expert(layer,weights.blobs.data()+i*weights.layout.bytes,weights.layout.bytes,
            weights.layout,packed.data()+i*layout.bytes,layout.bytes,err),err.c_str());
    ReferenceBank refs(weights,true);
    for(const char* setting:{"STRATA_MMQ_KQ","STRATA_MMQ_QWEN4_RESIDENT","STRATA_MMQ_QWEN4_BUCKET","STRATA_MMQ_QWEN4_GROUP_SORT"}){
        const char* v=std::getenv(setting);need(v&&std::string(v)=="1","exact selected original bulk policy");}
    int count=0;ck(cudaGetDeviceCount(&count),"visible devices");need(count==1,"one visible physical owner required");
    constexpr int dev=0;ck(cudaSetDevice(dev),"component device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev),"component device properties");
    need(std::string(prop.gcnArchName).find("gfx906")==0,"gfx906 only");
    Buffer old_bank,new_bank;
    // Bulk control's own sealed cache is its original bank; old_bank exists
    // only in the narrow case, and unused bulk slots are poison.
    if(!bulk){old_bank.init(dev,weights.blobs.size());old_bank.put(weights.blobs);}
    new_bank.init(dev,packed.size());new_bank.put(packed);
    Common c(frame,t,dev);Plan plan(c,weights,new_bank,layout);
    std::unique_ptr<Plan> orig;std::unique_ptr<Legacy> original;
    std::unique_ptr<ResidentFixture> resident;std::unique_ptr<BulkRoutes> routes;std::unique_ptr<BucketControl> mmq;
    if(!bulk){orig=std::make_unique<Plan>(c,weights,old_bank,weights.layout);original=std::make_unique<Legacy>(c,*orig);}
    else{resident=std::make_unique<ResidentFixture>(weights);routes=std::make_unique<BulkRoutes>(c,true);routes->arrange(plan);
        mmq=std::make_unique<BucketControl>(c,*routes,*resident);}
    W4Arm candidate(c,plan,1,0,0,routes.get());
    auto selected=[&]{if(bulk)mmq->run();else original->run(0);};
    auto& old_y=bulk?mmq->out:original->out;
    selected();candidate.run(0);ck(cudaStreamSynchronize(c.stream),"complete eager join");
    if(!bulk)exact(old_y,bytes(frame.output),"original retained selected output");
    const auto a=old_y.get(), b=candidate.out.get(), q=candidate.prepared.get(), g=candidate.gu.get(),h=candidate.h.get(),d=candidate.parts.get();
    own_reference(refs,candidate,bulk?32:16);
    const auto delta=error(b,a);need(delta.changed>0,"new arithmetic not exercised");
    Graph graphs[2];graphs[0].make(dev,c.stream,selected);graphs[1].make(dev,c.stream,[&]{candidate.run(0);});
    auto launch=[&](int i){ck(cudaGraphLaunch(graphs[i].exec,c.stream),"complete graph");};
    auto join=[&]{ck(cudaStreamSynchronize(c.stream),"graph join");};
    auto verify=[&]{exact(old_y,a,"original graph replay");exact(candidate.out,b,"Phase graph replay");
        exact(candidate.prepared,q,"input A4 graph");exact(candidate.gu,g,"GU graph");exact(candidate.h,h,"hidden A4 graph");exact(candidate.parts,d,"down graph");};
    auto poison=[&](Buffer& b,size_t bytes){ck(cudaMemsetAsync(b.data,0xcd,bytes,c.stream),"output poison");};
    for(auto* buf:{&old_y,&candidate.out,&candidate.gu,&candidate.parts})poison(*buf,buf->bytes);
    poison(candidate.prepared,size_t(t)*(bulk?1408:1792));poison(candidate.h,size_t(plan.cap)*(bulk?352:448));
    for(int i:{0,1,1,0})launch(i);join();verify();
    for(int r=0;r<3;++r){std::array<double,4> sample{};
        for(int j=0;j<4;++j)sample[j]=time_graph(graphs[(j==1||j==2)?1:0],c,iterations);
        std::printf("{\"kind\":\"timing\",\"T\":%d,\"round\":%d,\"iterations\":%d,\"ms\":[%.12g,%.12g,%.12g,%.12g]}\n",t,r,iterations,sample[0],sample[1],sample[2],sample[3]);std::fflush(stdout);}
    const auto x=c.f.x;for(float& v:c.f.x)v=mul(-0.75f,v);c.x.put(c.f.x);launch(1);launch(0);join();
    own_reference(refs,candidate,bulk?32:16);
    const auto changed=old_y.get();need(changed!=a&&candidate.out.get()!=b,"changed input consumed");
    (void)error(changed,changed);selected();join();exact(old_y,changed,"changed original eager/graph");
    const int32_t zero=0;ck(cudaMemcpyAsync(plan.p.data,&zero,4,cudaMemcpyHostToDevice,c.stream),"empty plan");
    for(auto* buf:{&candidate.gu,&candidate.h,&candidate.parts})poison(*buf,buf->bytes);
    candidate.gu_hidden();candidate.down();join();
    for(auto* buf:{&candidate.gu,&candidate.h,&candidate.parts}){
        exact(*buf,std::vector<uint8_t>(buf->bytes,0xcd),"empty plan wrote output");
        ck(cudaMemsetAsync(buf->data,0xa7,buf->bytes,c.stream),"reset padding");}
    join();plan.p.put(plan.host);c.f.x=x;c.x.put(x);launch(0);launch(1);join();verify();
    if(bulk){resident->verify(true);mmq->guards();routes->integrity();}
    else{orig->integrity();original->scratch.check();original->parts.check();old_y.check();old_bank.check();old_bank.equal(weights.blobs.data(),weights.blobs.size(),"original resident bank");}
    c.integrity();candidate.guards();plan.integrity();new_bank.check();new_bank.equal(packed.data(),packed.size(),"packed resident bank");
    std::printf("{\"status\":\"PASS_FRONT32_COMPONENT\",\"profile\":\"%s\",\"layer\":%d,\"T\":%d,\"original_gu_type\":23,\"original_down_type\":13,\"groups\":%d,\"nrmse\":%.12g,\"changed_words\":%zu,\"max_abs\":%.12g,\"GU_words\":%zu,\"down_words\":%zu,\"combine_words\":%zu,\"image_bytes\":%zu,\"original_capture_parity\":%s,\"bulk_proxy\":%s,\"quality\":false,\"runtime_changed\":false}\n",
        K::kQwen4W4A4Front32Math,layer,t,plan.groups,delta.nrmse,delta.changed,delta.max_abs,w4_gu_words,w4_down_words,w4_combine_words,w4_image_bytes,bulk?"false":"true",bulk?"true":"false");
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 2;}
