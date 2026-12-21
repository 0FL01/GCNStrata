#pragma once
// Included inside Session. Counts describe work actually executed (including
// replay), not a token cursor. Never roll them back with a checkpoint.
ForecastPolicy policy;
uint64_t queries=0, confident=0, flips=0;
void report_forecast() const {
    if(policy.visits) std::cerr<<"forecast="<<recipe<<" queries="<<queries
        <<" confident="<<confident<<" active_flips="<<flips<<'\n';
}
void configure(const std::string& name) {
    if(!tokens.empty() || !snapshots.empty()) throw std::runtime_error("forecast change requires empty session");
    ForecastPolicy next(name);
    const auto& ids=stages[1]->global.model.think;
    if(next.visits && (!pipe3 || ids.open<0 || ids.close<0))
        throw std::runtime_error("forecast requires Pipe3 MTP and THINK controls");
    report_forecast();
    policy=next;
    recipe=name;
    queries=confident=flips=0;
}
void forecast_close(int row) {
    static_assert(architecture::graph.blocks[43].mixer==architecture::Mixer::Dense);
    const int pos=int(tokens.size())-1; // pair hidden[pos] with hypothetical ID at pos+1
    if(pos+1>=ctx) return;
    const int close=stages[1]->global.model.think.close;
    const bool pass=policy.confident([&](int visit) {
        if(visit==1) return draft->forecast(previous,close,pos);
        auto& s=*stages[3];
        s.select();
        auto& b=*s.blocks.back();
        // All three residual lanes after dense 43, not the normalized
        // hidden. Dense never uses shortcut (tile_rows*width floats).
        float* next=b.shortcut;
        move_rows(next,s.r+row*wide,wide,hipMemcpyDeviceToDevice,s.stream);
        b.run(next,pos,1,s.stream,nullptr);
        wide_input(next,s.read,s.gain,b.x,s.stream,1);
        HIP_OK(hipGetLastError());
        std::array<float,width> hidden;
        HIP_OK(hipMemcpyAsync(hidden.data(),b.x,sizeof(hidden),hipMemcpyDeviceToHost,s.stream));
        HIP_OK(hipStreamSynchronize(s.stream));
        return draft->forecast(hidden.data(),close,pos);
    });
    ++queries;
    confident+=pass;
    if(pass && policy.margin) {
        const int raw=device_winner;
        device_winner=split->forecast_close(raw,close,policy.margin);
        flips+=device_winner!=raw;
    }
}
