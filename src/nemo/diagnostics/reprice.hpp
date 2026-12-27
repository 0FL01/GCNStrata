#pragma once
// Inside nemo. Z id pairs: serial, fenced target stages, not Pipe3 latency.
// A stock row seeds all per-block buffers. Subsequent passes see the same
// prefix, position and input. Only the unused KV/index row at pos is rewritten;
// neither the split head nor MTP consumes or publishes anything here.
inline void reprice(Session& s,int id,int pairs) {
    using R=MoE::Replay;
    enum Scope { All, GDPOnly, DSAOnly };
    struct Arm {
        const char* name;
        R replay;
        Scope scope=All;
        std::array<double,4> us{};
    } arms[]={{"stock",R::Off},{"route",R::Route},{"router",R::Router},{"mx",R::MX},
              {"shared_up",R::SharedUp},{"route_gdp",R::Route,GDPOnly},{"route_dsa",R::Route,DSAOnly}};
    constexpr int count=sizeof(arms)/sizeof(arms[0]);
    const int pos=int(s.tokens.size());
    for (auto& stage:s.stages) {
        if (!stage->clean()) throw std::runtime_error(Stage::bad_banks);
        stage->select();
        HIP_OK(hipDeviceSynchronize());
    }
    // Keep normal in-place GDP launches. Save once and restore outside timing;
    // no checkpoint eviction, bank promotion, or change to the prefix cursor.
    Checkpoint prefix;
    prefix.state.resize(s.committed().words());
    auto copy=[&](bool save) {
        size_t k=0;
        s.history([&](Span h) {
            float* p=prefix.state.data()+k;
            if (save) HIP_OK(hipMemcpy(p,h.ptr,h.count*sizeof(float),hipMemcpyDeviceToHost));
            else HIP_OK(hipMemcpy(h.ptr,p,h.count*sizeof(float),hipMemcpyHostToDevice));
            k+=h.count;
        });
        if (!save) for (auto& stage:s.stages) {
            stage->select();
            HIP_OK(hipDeviceSynchronize());
        }
    };
    copy(true);
    const auto suffix=s.stages[0]->graft ? s.committed_suffix() : engram::Context{};
    // Unused second pinned row for S3, leaving previous and scores untouched.
    float* edge[]={s.slot_edge(0,0),s.slot_edge(1,0),s.slot_edge(2,0),s.slot_edge(0,1)};
    std::array<std::array<float,wide>,4> reference;
    auto pass=[&](int a,bool capture) {
        using Clock=std::chrono::steady_clock;
        auto path=suffix;
        for (int d=0;d<4;++d) {
            auto& stage=*s.stages[d];
            stage.select();
            for (auto& b:stage.blocks) if (b->moe) {
                const bool enabled=(arms[a].scope!=GDPOnly || b->gdp) && (arms[a].scope!=DSAOnly || b->dsa);
                b->moe->replay=enabled ? arms[a].replay : R::Off;
            }
            const auto start=Clock::now();
            stage.step(&id,pos,1,d?edge[d-1]:nullptr,edge[d],true,0,nullptr,stage.graft?&path:nullptr);
            const auto elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            const size_t bytes=(d==3?width:wide)*sizeof(float);
            if (capture) std::memcpy(reference[d].data(),edge[d],bytes);
            else {
                if (std::memcmp(reference[d].data(),edge[d],bytes))
                    throw std::runtime_error(std::string("reprice mismatch: ")+arms[a].name+" S"+std::to_string(d));
                arms[a].us[d]+=elapsed;
            }
        }
        copy(false);
    };
    pass(0,true);
    for (int i=0;i<pairs;++i) {
        for (int a=0;a<count;++a) pass(a,false);
        for (int a=count-1;a>=0;--a) pass(a,false);
    } // last pass restores stock dispatch on all blocks
    std::cout<<"Z us "<<2*pairs;
    for (const auto& arm:arms) {
        std::cout<<' '<<arm.name;
        for (double t:arm.us) std::cout<<' '<<t/(2*pairs);
    }
    std::cout<<std::endl;
}
