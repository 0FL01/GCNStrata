#pragma once
// Pipe3: the primary is through the prefix of stage 2, the second is
// through stage 0. A sibling replaces the second and shares the parent
// of the primary. No speculative state may advance the token cursor.
struct DraftProposal {
    int tentative=-1, tentative2=-1, sibling=-1;
    bool primed=false; // B27 computed after a masked restart; never extend H itself
    // Disposable reseed after keeping a fork's primary. No primary or
    // chained child is live in this case. Dropped on discard like the ordinary pipeline.
    int reseed=-1;
    bool tracked_fork=false, tracked_seed=false; // diagnostic provenance, dropped on rewind
    Pending lead_update{}; // deferred S1 residual, only until the next decode or discard
    bool check_next=false, observed=false;
    void reset_proposal() noexcept { *this={}; }
};

struct SpeculativeSlots : DraftProposal {
    static constexpr int pipe_tail=architecture::pipe_tail;
    static constexpr int split2() { return architecture::split2; }
    static constexpr int lead1=2;
    static_assert(architecture::graph.blocks[cuts[1]].mixer==architecture::Mixer::GDP &&
                  architecture::graph.blocks[cuts[1]+1].mixer==architecture::Mixer::GDP);
    static constexpr int long_gate=80000;
    // Extend only the masked path. Keep Copy12 and the original long-context
    // disagreement and gap checks, including visible text and unit draws.
    const bool far=std::getenv("NEMO_D19_FAR")!=nullptr;
    static constexpr float cutoff=1.5f;
    static bool amber_mode() {
        const char* p=std::getenv("NEMO_D19_AMBER");
        if (!p) return false;
        if ((p[0]!='0' && p[0]!='1') || p[1]) throw std::runtime_error("invalid AMBER mode");
        return p[0]=='1';
    }
    const bool amber=amber_mode();
    const bool chime=[] {
        const char* p=std::getenv("NEMO_D19_CHIME");
        return p && *p=='1' && !p[1];
    }();
    struct ChimeStats {
        long checks=0, forks=0, recovered=0, primary=0, seeds=0, used=0;
        double check_ms=0, refill_ms=0;
    } chimes;
    long hot_primary=0, hot_recover=0, hot_miss=0, redrawn=0;
    long forks=0, fork_hits=0, fork_kept=0, leads=0, resumed=0, seeds=0, seed_hits=0;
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
