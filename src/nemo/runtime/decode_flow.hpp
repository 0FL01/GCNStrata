#pragma once
// Inside nemo, after Session. Same launches and draft policy as Pipe3 in
// decode.hpp; only the order in which host threads issue them differs. All of
// stage 2 is one range here (as in a Pipe3 restart), always on GDP banks.
inline FlowOps::FlowOps(Session& session): s(session) {
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),words*sizeof(float),hipHostMallocPortable));
}
inline FlowOps::~FlowOps() { (void)hipHostFree(pinned); }

inline void FlowOps::stage(int d,int token,int pos,bool spec,uint64_t epoch) {
    auto& stage=*s.stages[d];
    if (d==2) {
        stage.range(pos,edge(1,epoch,pos),edge(2,epoch,pos),0,int(stage.blocks.size()),spec);
        return;
    }
    stage.select();
    if (spec) stage.speculate();
    else if (!stage.clean()) throw std::runtime_error("verified token over speculative banks");
    stage.step(&token,pos,1,d?edge(d-1,epoch,pos):nullptr,edge(d,epoch,pos),true);
    if (spec) stage.settle();
}
inline void FlowOps::tail(int id,int pos,uint64_t epoch) {
    auto& stage=*s.stages[3];
    stage.select();
    stage.step(&id,pos,1,edge(2,epoch,pos),hidden(pos),true);
}
inline void FlowOps::head(int id,int pos) {
    const float* row=hidden(pos);
    const int projected=s.split->project_host(row,ranked);
    std::copy_n(row,width,s.previous+width);
    s.commit(&id,1,projected);
}
inline void FlowOps::forward(int id) { s.forward(&id,1); }

inline void FlowOps::step(int hidden_pos,int id,int row) {
    s.draft->step(hidden(hidden_pos),id,row);
    HIP_OK(hipGetLastError());
}
inline void FlowOps::step_previous(int id,int row) { s.draft->step(s.previous,id,row); }
inline void FlowOps::chain(int id,int row) { s.draft->chain(id,row); }
inline int FlowOps::pick(int row,bool pair,bool restart,int window) {
    // Tokens draft one at a time. The lexical window is the one Pipe3 would
    // read: a commit on the caller's thread must not change it midway.
    auto& head=*s.draft_head;
    head.pair=pair;
    head.restart=restart;
    head.frozen=window;
    const int id=s.draft->pick(row);
    head.pair=head.restart=false;
    head.frozen=-1;
    return id;
}
inline float FlowOps::gap() const { return s.draft_head->gap; }
inline void FlowOps::fence() {
    s.draft->owner.select();
    HIP_OK(hipStreamSynchronize(s.draft->stream));
}
inline void FlowOps::append(int id,int row) { s.draft->append(s.previous,&id,row,1); }
inline int FlowOps::copy(int id,int next) { return s.ac_copy(id,next); }
inline int FlowOps::window() const { return s.draft_head->foreign; }

inline void FlowOps::commit(int d) { s.stages[d]->commit_oldest(); }
inline void FlowOps::flush(int d) { s.stages[d]->flush_spec(); }
// alt replaces the primary at pos, from the same parent. Its edge goes to the
// slot of the descendant that it displaces.
inline void FlowOps::sibling(int alt,int pos,uint64_t epoch) {
    auto& stage=*s.stages[0];
    s.backup_primary(pos,true);
    for (auto& b:stage.blocks) if (b->gdp) {
        auto& g=*b->gdp;
        if (g.spec.size()!=1) throw std::runtime_error("expected B");
        g.ring_speculate(); // reserve the remaining bank but read the parent
        g.read_history=g.history;
        g.read_matrix=g.matrix;
    }
    stage.step(&alt,pos,1,nullptr,edge(0,epoch,pos+1),true);
    stage.settle();
}
inline void FlowOps::restore(int pos) {
    s.backup_primary(pos,false);
    ++s.kept;
}
inline void FlowOps::adopt(int pos,uint64_t from,uint64_t to) {
    std::copy_n(edge(0,from,pos+1),wide,edge(0,to,pos));
    for (auto& b:s.stages[0]->blocks) if (b->gdp) b->gdp->spec.pop_front();
    s.stages[0]->commit_oldest();
    ++s.wins;
}
inline void FlowOps::checked(bool disagreed) {
    ++s.checks;
    s.dis+=disagreed;
}
inline void FlowOps::copied() { ++s.copies; }

inline void Session::decode_flow(int id,bool ranked) {
    const int pos=int(tokens.size());
    if (tentative>=0 && !std::exchange(observed,false)) draft->observe(tentative==id);
    reset_proposal();
    flow_ops->ranked=ranked ? reinterpret_cast<top_detail::Best*>(cdf_host) : nullptr;
    try { tentative=flow->decode(id,pos,ctx); }
    catch (...) {
        // Fatal for the process, as in Pipe3. Join device work before unwinding.
        flow->abandon();
        throw;
    }
}
