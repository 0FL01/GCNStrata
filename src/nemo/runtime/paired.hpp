#pragma once
// Inside nemo. Isolated target-only diagnostic. Two true histories under
// the same forced IDs. Share read-only weights, streams and transient work,
// never KV, GDP, final hidden or host logits. No state exported for reuse.
struct Paired {
    std::array<std::vector<std::unique_ptr<Block>>,4> alternate;
    Tokens tokens;
    std::vector<float> scores=std::vector<float>(vocab),output;
    std::array<float,width> hidden{};
    Depth depth{"12:12:1:0:0:steer:-1",8192};
    std::string name;
    bool active=false;
    static constexpr const char* strong="12:12:2:1:0.5:steer:-1";
    static constexpr const char* weak="12:12:1:0:0:steer:-1";
    void flip(Session& s) {
        if(s.device_winner>=0) s.materialize();
        for(int d=0;d<4;++d) {
            auto& stage=*s.stages[d];
            for(auto& ptr:alternate[d]) std::swap(stage.blocks[ptr->idx-cuts[d]],ptr);
        }
        std::swap(s.stages[1]->depth,depth);
        std::swap(s.recipe,name);
        std::swap(s.scores,scores);
        std::swap(s.tokens,tokens);
        std::swap_ranges(hidden.begin(),hidden.end(),s.previous);
        std::swap(s.phase_prefix,phase_prefix); std::swap(s.phase,phase);
    }
    size_t phase_prefix=0;
    int phase=0;
    void begin(Session& s) {
        if(s.draft || s.plan || !s.split || !state_test || s.ctx>65536 || !s.stages[0]->visual.rows.empty() ||
           s.recipe.find(std::string(strong)+":route-ramp1:")!=0 || s.tokens.empty())
            throw std::runtime_error("paired oracle needs target-only T2");
        if(alternate[0].empty()) for(int d=0;d<4;++d) {
            auto& stage=*s.stages[d]; stage.select();
            for(auto& b:stage.blocks) if(!b->dense)
                alternate[d].push_back(std::make_unique<Block>(*b,1));
        }
        name=std::string(weak)+s.recipe.substr(std::strlen(strong));
        tokens.clear(); phase_prefix=0; phase=0;
        flip(s);
        // T2 checkpoint deque remains untouched. Reconstruct the reference
        // from BOS; only GDP needs zeroing, KV is append-only to its cursor.
        s.history([](Span h){HIP_OK(hipMemset(h.ptr,0,h.count*sizeof(float)));});
        for(auto& stage:s.stages) { stage->select(); HIP_OK(hipDeviceSynchronize()); }
        for(int i=0;i<int(tokens.size());) {
            int n=s.prompt_chunk(i,int(tokens.size())-i).first;
            s.forward(tokens.data()+i,n);
            i+=n;
        }
        flip(s);
        if(tokens!=s.tokens) throw std::runtime_error("oracle history mismatch");
        active=true;
    }
    // Inside this framed subprotocol only OS/OF/OD/OX are legal. Never
    // expose weak rows to the ordinary prompt, restore or snapshot logic.
    void step(Session& s,const std::string& cmd,std::istringstream& in) {
        if(cmd=="OX" && end(in)) {
            active=false; std::cout<<"OK "<<s.tokens.size()<<std::endl; return;
        }
        if(cmd=="OD" && end(in)) {
            auto a=s.state_digest(); flip(s); auto b=s.state_digest(); flip(s);
            std::cout<<a<<' '<<b<<std::endl; return;
        }
        int forced=-1; uint64_t seed=0; double cap=0; std::string mode;
        if(cmd=="OF") {
            if(!number(in,forced) || forced<0 || forced>=vocab) throw std::runtime_error("invalid forced ID");
        } else if(cmd!="OS") throw std::runtime_error("expected paired sampling command");
        if(!(in>>mode) || !number(in,cap) || !number(in,seed) || !end(in) || int(s.tokens.size())>=s.ctx)
            throw std::runtime_error("invalid paired sample");
        auto g=contrast::project(s.scores,scores,cap,mode,output);
        // Preserve the original FP32 scores and scale the double temperature
        // exactly as native Y does; avoid a second rounding of every logit.
        const bool sharp=mode=="sharp";
        int best=sharp ? g.top : int(std::max_element(output.begin(),output.end())-output.begin());
        int pick=sharp ? sampling_detail::sample_full(s.scores,1./(1.+cap*(1.-g.margin)),seed)
                       : sampling_detail::sample_full(output,1.,seed);
        int id=forced>=0?forced:pick;
        s.forward(&id,1); flip(s); s.forward(&id,1); flip(s);
        std::cout.precision(16);
        std::cout<<"OT "<<id<<' '<<pick<<' '<<g.top<<' '<<best<<' '<<g.margin<<' '<<g.parallel<<' '<<g.orth_rms<<std::endl;
    }
};
