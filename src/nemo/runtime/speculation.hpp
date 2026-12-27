#pragma once
// Pipe3: the primary is through the prefix of stage 2, the second is
// through stage 0. A sibling replaces the second and shares the parent
// of the primary. No speculative state may advance the token cursor.
// Lab: B's runner competes with the child for S0, not with B for S1.
// A high ranked draw makes even a moderate child margin less attractive.
struct StemChoice {
    int runner=-1;
    float gap=0;
    bool fork(float child_gap,double child_u) const {
        return runner>=0 && gap<1.5f && (child_gap<1.5f || (child_u>=.8 && child_gap<3));
    }
};
struct DraftProposal {
    StemChoice second_choice;
    int stem=-1; // lone S0, no primary and no DSA backup; disposable on restore
    int tentative=-1, tentative2=-1, sibling=-1;
    bool check_next=false, observed=false;
    void reset_proposal() noexcept { *this={}; }
};

struct SpeculativeSlots : DraftProposal {
    static constexpr int pipe_tail=architecture::pipe_tail;
    static constexpr int split2() { return architecture::split2; }
    static constexpr int long_gate=80000;
    static constexpr float cutoff=1.5f;
    const bool pipe3=split_head && use_mtp;
    const bool time_chain=std::getenv("NEMO_CHAIN_TIMES")!=nullptr;
    double alt_t=0; int checks=0, dis=0, wins=0, kept=0;
    long copies=0, p3n=0; double p3[7]={}; long rsn=0; double rs[6]={};
    int batch=0;
    float* pinned=nullptr;
    float* slot_edge(int d, int position) { return pinned+size_t(d)*batch*wide+size_t(position%3)*wide; }
};
