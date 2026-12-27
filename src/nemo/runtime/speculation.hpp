#pragma once
// Pipe3: the primary is through the prefix of stage 2, the second is
// through stage 0. A sibling replaces the second and shares the parent
// of the primary. No speculative state may advance the token cursor.
struct DraftProposal {
    int tentative=-1, tentative2=-1, sibling=-1;
    bool primed=false; // B27 computed after a masked restart; never extend H itself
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
    const bool iris=iris_enabled();
    static bool iris_enabled() {
        const char* p=std::getenv("NEMO_D19_IRIS");
        return p && *p=='1' && !p[1];
    }
    int pushed=0,used=0;
    double prime_price=0, prime_a=0, prime_b=0, prime_c=0;
    double alt_t=0; int checks=0, dis=0, wins=0, kept=0;
    long copies=0, p3n=0; double p3[7]={}; long rsn=0; double rs[6]={};
    int batch=0;
    float* pinned=nullptr;
    float* slot_edge(int d, int position) { return pinned+size_t(d)*batch*wide+size_t(position%3)*wide; }
};
