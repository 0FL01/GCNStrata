#pragma once
// Included inside Session. The second feature is a genuine extra dense
// pass on the three residual lanes, never a new position or a second KV.
// Called after last-stage sync; only transient stage-3 scratch is changed.
struct StopProbe {
    int mode=0; // 1: original, 2: dense revisit, 3: require both
    float threshold=0, margin=0;
    std::array<float,2*(width+1)> weights{};
} probe;
int last_row=-1;
void load_probe(const std::string& name) {
    probe={};
    const auto suffix=name.find(":value");
    if(suffix==std::string::npos) return;
    auto s=name.substr(0,suffix);
    std::replace(s.begin(),s.end(),':',' ');
    std::istringstream input(s);
    int a,b;
    if(!split_head || name.substr(suffix)!=":value" || !(input>>a>>b>>probe.mode>>probe.threshold>>probe.margin)
       || !(input>>std::ws).eof() || a!=43 || b!=43 || probe.mode<1 || probe.mode>3
       || !(probe.threshold>=-1 && probe.threshold<=2) || !(probe.margin>=0 && probe.margin<=4))
        throw std::runtime_error("expected 43:43:mode(1..3):threshold:margin:value");
    const char* path=std::getenv("NEMO_VALUE");
    std::ifstream f(path?path:"",std::ios::binary);
    auto& w=probe.weights;
    if(!f.read(reinterpret_cast<char*>(w.data()),sizeof(w)) || f.peek()!=EOF ||
       !std::all_of(w.begin(),w.end(),[](float v){return std::isfinite(v);}))
        throw std::runtime_error("expected two FP32 stop probes");
}
using Feature=std::array<float,width>;
Feature feature(int visits) {
    static_assert(architecture::graph.blocks[43].mixer==architecture::Mixer::Dense);
    auto& s=*stages[3];
    s.select();
    Feature out;
    if(last_row<0 || last_row>=tile_rows) throw std::runtime_error("invalid residual cursor");
    const float* ptr=s.hidden+last_row*width;
    if(visits==2) {
        auto& b=*s.blocks.back();
        // Shortcut is unused on dense blocks, tile_rows*width floats.
        float* next=b.shortcut;
        move_rows(next,s.r+last_row*wide,wide,hipMemcpyDeviceToDevice,s.stream);
        b.run(next,0,1,s.stream,nullptr);
        wide_input(next,s.read,s.gain,b.x,s.stream,1);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(s.stream));
        ptr=b.x;
    }
    HIP_OK(hipMemcpy(out.data(),ptr,sizeof(out),hipMemcpyDeviceToHost));
    return out;
}
double readiness(int visit) {
    const auto x=feature(visit);
    const auto* w=probe.weights.data()+(visit-1)*(width+1);
    double pred=w[width];
    for(int i=0;i<width;++i) pred+=double(x[i])*w[i];
    if(!std::isfinite(pred)) throw std::runtime_error("invalid stop score");
    return pred;
}
void stop_if_ready() {
    if(!probe.mode || !think_phase() || !ready_point(age)) return;
    const float bonus=ready_bonus(probe.mode,probe.threshold,probe.margin,
                                  [this](int visit){return readiness(visit);});
    if(bonus>0)
        device_winner=split->brake_close(device_winner,stages[1]->global.model.think.close,bonus,true);
}
