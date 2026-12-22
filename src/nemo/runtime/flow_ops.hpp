#pragma once
// Inside nemo, before Session: the device operations behind d13::Flow. Each
// call that runs a stage returns after its stream is idle. The MTP step and
// chain are only queued; pick() and fence() join the draft stream.
struct Session;
struct FlowOps {
    static constexpr int long_gate=SpeculativeSlots::long_gate;
    static constexpr float cutoff=SpeculativeSlots::cutoff;
    Session& s;
    top_detail::Best* ranked=nullptr; // host shortlist for the current commit
    float* pinned=nullptr;
    explicit FlowOps(Session&);
    ~FlowOps();
    FlowOps(const FlowOps&)=delete;
    FlowOps& operator=(const FlowOps&)=delete;

    // Three edges x two epochs x three positions, then three hidden rows. A
    // hidden row is read by the MTP step of the token three positions later.
    static constexpr size_t words=size_t(18)*wide+size_t(3)*width;
    float* edge(int d,uint64_t epoch,int pos) const {
        return pinned+(size_t(d)*6+size_t(epoch&1)*3+size_t(pos%3))*wide;
    }
    float* hidden(int pos) const { return pinned+size_t(18)*wide+size_t(pos%3)*width; }

    void stage(int d,int token,int pos,bool spec,uint64_t epoch);
    void tail(int id,int pos,uint64_t epoch);
    void head(int id,int pos);
    void forward(int id);

    void step(int hidden_pos,int id,int row);
    void step_previous(int id,int row);
    void chain(int id,int row);
    int pick(int row,bool pair,bool restart,int window);
    float gap() const;
    void fence();
    void append(int id,int row);
    int copy(int id,int next);
    int window() const;

    void commit(int d);
    void flush(int d);
    void sibling(int alt,int pos,uint64_t epoch);
    void restore(int pos);
    void adopt(int pos,uint64_t from,uint64_t to);
    void checked(bool disagreed);
    void copied();
};
