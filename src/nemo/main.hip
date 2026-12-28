// Mistral 5 Nano, gfx906. One session owns the graph and its canonical prefix.
#include "runtime/protocol.hpp"

int main(int argc,char** argv) try {
    if (argc!=3) throw std::runtime_error("usage: strata-nemo MODEL.gguf CONTEXT");
    std::string cap=argv[2];
    if (cap.find_first_not_of("0123456789")!=std::string::npos) throw std::runtime_error("expected decimal context");
    int ctx=std::stoi(cap);
    if (ctx<=0 || ctx>500000) throw std::runtime_error("context outside 1..500000");
    nemo::Model model(argv[1]);
    nemo::Session session(model,ctx);
    session.warmup();
    nemo::serve(session);
    if (session.time_chain && session.draft_head) {
        auto& d=*session.draft_head;
        std::cerr<<"forecast "<<d.switched[1]<<'/'<<d.forecasts[1]<<' '<<d.switched[0]<<'/'<<d.forecasts[0]<<'\n';
    }
    if (session.time_chain && session.semantic) std::cerr<<"semantic_copy steady="<<session.semantic->steady
                                  <<" restart="<<session.semantic->restart<<'\n';
    if (session.time_chain && session.lead_issues)
        std::cerr<<"d19 ledge="<<session.lead_issues<<" used="<<session.lead_used
                 <<" dropped="<<session.lead_drop<<'\n';
    if (session.time_chain) {
        if (const auto& memo=session.stages[0]->memo)
            std::cerr<<"GDP token hits="<<memo->hits<<" fills="<<memo->fills<<'\n';
        if (session.draft && session.draft->mtp.forked_runs)
            std::cerr<<"mi50 draft_forks="<<session.draft->mtp.forked_runs<<'\n';
        size_t local=0,early=0;
        for (auto& stage:session.stages) for (auto& b:stage->blocks) {
            if (b->gdp) local+=b->gdp->local_runs;
            early+=b->early_runs;
        }
        std::cerr<<"local step="<<local<<" front="<<early<<"\n";
        if (nemo::nova()) {
            nemo::Stage::SeamRuns n;
            for (auto& stage:session.stages) {
                n.tail+=stage->seam_runs.tail;
                n.last+=stage->seam_runs.last;
                n.engram+=stage->seam_runs.engram;
                n.edge+=stage->seam_runs.edge;
            }
            using nemo::nova_sep;
            std::cerr<<nemo::nova_label<<n.tail<<nova_sep<<n.last<<nova_sep<<n.engram<<nova_sep<<n.edge<<std::endl;
        }
    }
    // Q answered: release ~15 GiB per GPU and the model mapping through process
    // exit (KFD reclaims them) instead of seconds of explicit frees. Lab timing
    // reports print from destructors, so keep the orderly path for them.
    if (!session.time_chain) {
        // The Lookahead destructor's final counters (speculation.py checks them).
        std::cerr<<"GD checks="<<session.checks<<" dis="<<session.dis<<" wins="<<session.wins<<" kept="<<session.kept<<"\n";
        if (nemo::state_test) std::cerr<<"ac_copies="<<session.copies<<'\n';
        if (session.draft) std::cerr<<"mtp_verified="<<session.draft->attempts<<" accepted="<<session.draft->accepted<<'\n';
        if (session.cold) session.cold->report();
        std::cerr.flush();
        std::fflush(stdout);
        std::_Exit(0);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"strata-nemo: "<<e.what()<<'\n';
    return 1;
}
