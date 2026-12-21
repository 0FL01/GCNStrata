#pragma once
// Private trusted lab pipe, after warmup. RAM holds only plain branches.
void enable_steering(Session& s,const RamCache& ram) {
    auto opt=std::getenv("NEMO_D12");
    if(!opt) return;
    auto ids=s.stages[0]->global.model.think;
    auto mib=std::getenv("NEMO_RAM_MIB");
    if(std::string(opt)!="1" || !mib || std::string_view(mib)!="32768" || ram.limit!=32*RamCache::GiB ||
       trace || !s.split || ids.open<0 || ids.close<0 || ids.tools<0 ||
       s.inst_end<0 || s.tool_end<0 || s.args_id<0) throw std::runtime_error("invalid D12 configuration");
    s.plan=std::make_unique<d12::Plan>();
    auto& p=*s.plan;
    p.ids={ids.open,ids.close,ids.tools}; p.inst=s.inst_end; p.results=s.tool_end; p.args=s.args_id;
    p.rows.resize(s.ctx);
    for(int d=1;d<=3;++d) {
        auto& stage=*s.stages[d];
        stage.select();
        stage.plan=&p;
        stage.observation=static_cast<float*>(stage.global.reserve(width*sizeof(float)));
    }
}
void steering_command(Session& s,CommandInput& input,const std::string& cmd,std::istringstream& in) {
    auto& p=*s.plan;
    const int n=int(s.tokens.size());
    if(cmd=="G") {
        if(!end(in) || !n || p.capture!=n-1) throw std::runtime_error("D12 capture not at tip");
        std::array<float,3*width> result;
        for(int d=1;d<=3;++d) {
            auto& stage=*s.stages[d];
            if(stage.observed_pos!=p.capture) throw std::runtime_error("missing D12 row");
            stage.select();
            HIP_OK(hipMemcpy(result.data()+(d-1)*width,stage.observation,width*4,hipMemcpyDeviceToHost));
        }
        for(float x:result) if(!std::isfinite(x)) throw std::runtime_error("nonfinite D12 capture");
        std::cout<<"VEC "<<p.capture<<'\n';
        std::cout.write(reinterpret_cast<const char*>(result.data()),sizeof(result)).flush();
        p.capture=-1;
        return;
    }
    int start;
    if(!number(in,start) || start<n || start>=s.ctx) throw std::runtime_error("invalid D12 start");
    // Even the first uncommitted position may have crossed both S1 and S2.
    s.discard();
    if(cmd=="U") {
        const auto& depth=s.stages[1]->depth;
        int span,mode;
        // D12 L admits only exact recipes. Only T2 owns both probe buffers.
        if(!depth.adaptive() || depth.visits!=2 || !number(in,span) || !number(in,mode) || !end(in))
            throw std::runtime_error("expected U start span mode with T2 loaded");
        p.select_depth(n,start,span,mode);
    } else if(cmd=="A") {
        if(!end(in)) throw std::runtime_error("invalid D12 capture");
        p.capture=start;
        for(int d=1;d<=3;++d) s.stages[d]->observed_pos=-1;
    } else {
        int span,mode,mask;
        float gain;
        if(!number(in,span) || span<0 || span>s.ctx-start || !number(in,mode) || mode<0 || mode>2 ||
           !number(in,mask) || mask<0 || mask>7 || !number(in,gain) || !std::isfinite(gain) || !end(in) ||
           (!p.windows.empty() && start<=p.windows.back().start) || p.windows.size()>=1024)
            throw std::runtime_error("invalid D12 window");
        const size_t k=p.windows.size();
        for(int d=1;d<=3;++d) if(mask & (1<<(d-1))) {
            std::array<float,width> v;
            if(!input.read(reinterpret_cast<char*>(v.data()),sizeof(v))) throw std::runtime_error("short D12 vector");
            for(float x:v) if(!std::isfinite(x) || !std::isfinite(x*gain)) throw std::runtime_error("invalid D12 vector");
            auto& stage=*s.stages[d];
            stage.select();
            auto& bank=stage.directions;
            if(bank.size()<=k) bank.resize(k+1);
            if(!bank[k]) bank[k]=stage.global.alloc(width);
            HIP_OK(hipMemcpy(bank[k],v.data(),sizeof(v),hipMemcpyHostToDevice));
        }
        p.windows.push_back({start,span?start+span:s.ctx,mode,mask,gain});
    }
    std::cout<<"OK "<<start<<std::endl;
}
