#pragma once
// Pipe3: the primary is through the prefix of stage 2, the second is
// through stage 0. A sibling replaces the second and shares the parent
// of the primary. No speculative state may advance the token cursor.
struct DraftProposal {
    int tentative=-1, tentative2=-1, sibling=-1;
    bool check_next=false, observed=false;
    void reset_proposal() noexcept { *this={}; }
};

struct SpeculativeSlots : DraftProposal {
    // C no longer overlaps GPU2 on a lexical steady step. Price moving
    // block 27 from the verified tail to the preceding child's window.
    const int pipe_tail = [] {
        const char* v=std::getenv("NEMO_D19_CAP");
        if (!v) return architecture::pipe_tail;
        if (std::string_view(v)!="1") throw std::runtime_error("invalid cap");
        return architecture::pipe_tail-1;
    }();
    int split2() const { return architecture::cuts[3]-architecture::cuts[2]-pipe_tail; }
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
