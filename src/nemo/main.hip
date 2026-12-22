// Mistral 5 Nano, gfx906. One session owns the graph and its canonical prefix.
#include "runtime/protocol.hpp"

int main(int argc,char** argv) try {
    if (argc!=3) throw std::runtime_error("usage: strata-nemo MODEL.gguf CONTEXT");
    std::string cap=argv[2];
    if (cap.find_first_not_of("0123456789")!=std::string::npos) throw std::runtime_error("expected decimal context");
    int ctx=std::stoi(cap);
    if (ctx<=0 || ctx>500000) throw std::runtime_error("context outside 1..500000");
    // Reject a bad lab switch before loading; the line proves which arm ran.
    if (const unsigned mode=nemo::d13::mode()) std::cerr<<"d13 speed mode="<<mode<<'\n';
    nemo::Model model(argv[1]);
    nemo::Session session(model,ctx);
    session.warmup();
    nemo::serve(session);
    if (session.time_chain) {
        size_t local=0,early=0,route=0,mx=0,joint=0;
        auto count=[&](const nemo::MoE& m){
            route+=m.route_runs; mx+=m.mx_runs; joint+=m.joint_runs;
        };
        for (auto& stage:session.stages) for (auto& b:stage->blocks) {
            if (b->gdp) local+=b->gdp->local_runs;
            early+=b->early_runs;
            if (b->moe) count(*b->moe);
        }
        std::cerr<<"local step="<<local<<" front="<<early<<"\n";
        if (nemo::d13::mode()) {
            if (session.draft) count(session.draft->mtp.moe);
            std::cerr<<"d13 launches route="<<route<<" mx="<<mx<<" joint="<<joint<<'\n';
        }
        if (nemo::d13::mode() && session.draft) std::cerr<<"d13 mtp forks="<<session.draft->mtp.forked_runs<<'\n';
        if (const auto& memo=session.stages[0]->memo) std::cerr<<"d13 token hits="<<memo->hits<<" fills="<<memo->fills<<'\n';
    }
    // Q answered: release ~15 GiB per GPU and the model mapping through process
    // exit (KFD reclaims them) instead of seconds of explicit frees. Lab timing
    // reports print from destructors, so keep the orderly path for them.
    if (!session.time_chain) {
        // The Lookahead destructor's final counters (speculation.py checks them).
        std::cerr<<"GD checks="<<session.checks<<" dis="<<session.dis<<" wins="<<session.wins<<" kept="<<session.kept<<"\n";
        if (nemo::state_test) std::cerr<<"ac_copies="<<session.copies<<'\n';
        if (session.draft) std::cerr<<"mtp_verified="<<session.draft->attempts<<" accepted="<<session.draft->accepted<<'\n';
        std::cerr.flush();
        std::fflush(stdout);
        std::_Exit(0);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"strata-nemo: "<<e.what()<<'\n';
    return 1;
}
