// One ordered graph per GPU: owner stage and three peer stages alternate
// in the same graph. A complete four-rank barrier separates PP stages, so
// a peer finishing its last routed return cannot race the owner's residual
// and handoff store. No waiting peer graph can queue ahead of a later owner.
bool Qwen4EpWindow::bind_owner_graph(int owner,int T,void* raw,void* stream,std::string& err) {
    if(!world_graph() || !active(T)) return true;
    if(owner<0 || owner>=Ranks || !raw || !stream || p_->in_flight)
        return reject("world owner binding",err);
    auto& r=p_->rank[owner];
    if(r.owner_raw[T] || r.world_exec[T]) return reject("world owner graph cannot change after binding",err);
    if(r.owner_stream && r.owner_stream!=static_cast<cudaStream_t>(stream))
        return reject("world owner stream changed",err);
    r.owner_stream=static_cast<cudaStream_t>(stream);
    return check(hipGraphClone(&r.owner_raw[T],static_cast<cudaGraph_t>(raw)),"world owner graph clone",err);
}

bool Qwen4EpWindow::capture_world(int T,std::string& err) {
    if(!world_graph() || !active(T) || p_->in_flight) return reject("world capture state",err);
    auto& p=*p_;
    bool complete=true;
    for(const auto& r:p.rank) complete=complete && r.world_exec[T]!=nullptr;
    if(complete) return true;
    for(int d=0;d<Ranks;++d) {
        const OnDevice on(d);auto& r=p.rank[d];
        if(r.world_exec[T]) continue;
        if(!r.owner_raw[T] || !r.owner_stream) return reject("world owner graph missing",err);
        hipGraph_t combined=nullptr;
        if(!check(hipGraphCreate(&combined,0),"world graph create",err)) return false;
        hipGraphNode_t tail=nullptr;
        bool ok=true;
        for(int owner=0;owner<Ranks && ok;++owner) {
            auto child=owner==d?r.owner_raw[T]:r.peer_raw[owner][T];
            if(!child) {ok=reject("world peer graph missing",err);break;}
            hipGraphNode_t body=nullptr;
            ok=check(hipGraphAddChildGraphNode(&body,combined,tail?&tail:nullptr,tail?1:0,child),"world stage child",err);
            if(!ok) break;
            if(!check(cudaStreamBeginCapture(r.stream,cudaStreamCaptureModeThreadLocal),"world boundary capture begin",err)) {ok=false;break;}
            TpDestinations publication{},observed{};
            for(int peer=0;peer<Ranks;++peer) {
                publication.at[peer]=p.rank[peer].boundary+(owner*Ranks+d)*FlagStride;
                observed.at[peer]=r.boundary+(owner*Ranks+peer)*FlagStride;
            }
            tp_signal_all_kernel<<<1,64,0,r.stream>>>(publication,r.control);
            tp_wait_all_kernel<<<1,64,0,r.stream>>>(observed,d,r.control,
                r.control+ControlPrefix+(d*2+1)*FailureWords,owner,Layers+owner);
            cudaGraph_t barrier=nullptr;
            const auto ke=cudaGetLastError(),ce=cudaStreamEndCapture(r.stream,&barrier);
            ok=check(ke,"world boundary kernels",err) && check(ce,"world boundary capture end",err);
            if(ok) ok=check(hipGraphAddChildGraphNode(&tail,combined,&body,1,barrier),"world boundary child",err);
            if(barrier) (void)cudaGraphDestroy(barrier);
        }
        if(ok) ok=check(cudaGraphInstantiate(&r.world_exec[T],combined,nullptr,nullptr,0),"world instantiate",err);
        (void)hipGraphDestroy(combined);
        if(ok) ok=check(cudaGraphUpload(r.world_exec[T],r.stream),"world upload",err) &&
                   check(cudaStreamSynchronize(r.stream),"world upload completion",err);
        if(!ok) return false;
    }
    if(!p.reserve(err)) return false;
    static bool reported=false;
    if(!reported) {
        std::fprintf(stderr,"strata Qwen4 MoE world graph: one ordered40-layer graph per rank, four epoch stage barriers, no host PP stage joins; T1 local\n");
        reported=true;
    }
    return true;
}

bool Qwen4EpWindow::launch_world(int T,std::string& err) {
    if(!world_graph() || !active(T)) return reject("world launch mode",err);
    auto& p=*p_;
    for(const auto& r:p.rank) if(!r.world_exec[T] || !r.owner_stream || r.launched)
        return reject("world launch closure",err);
    if(!launch(T,err)) return false;
    // Finish any preceding owner-stream work before entering its captured body.
    // The owner streams then wait on the whole graph's completion, preserving
    // existing state/tap/commit stream ordering without borrowing stream lifetime.
    for(int d=0;d<Ranks;++d) {
        const OnDevice on(d);auto& r=p.rank[d];
        if(!check(cudaEventRecord(r.owner_ready,r.owner_stream),"world owner-ready record",err) ||
           !check(cudaStreamWaitEvent(r.stream,r.owner_ready,0),"world owner-ready wait",err)) {signal();return false;}
    }
    for(int d:{3,2,1,0}) {
        const OnDevice on(d);auto& r=p.rank[d];
        if(!check(cudaGraphLaunch(r.world_exec[T],r.stream),"world launch",err)) {signal();return false;}
        r.launched=true;
        if(!check(cudaEventRecord(r.finished,r.stream),"world completion record",err) ||
           !check(cudaStreamWaitEvent(r.owner_stream,r.finished,0),"world owner completion wait",err)) {signal();return false;}
    }
    return true;
}

bool Qwen4EpWindow::finish_world(std::string& err) {
    if(!world_graph() || !p_->in_flight) return reject("world finish state",err);
    auto& p=*p_;
    for(int d=0;d<Ranks;++d) {
        const OnDevice on(d);auto& r=p.rank[d];
        if(!r.launched || !check(cudaEventSynchronize(r.finished),"world completion",err)) return false;
        r.launched=false;
    }
    if(*(const volatile uint32_t*)(p.host+2)) return reject("world ended with a failed epoch",err);
    p.flight_stage=-1;p.next_stage=Ranks;
    return finish(err);
}
