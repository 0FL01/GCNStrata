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
    if (nemo::columns::mode()!=nemo::columns::Mode::Off) {
        // Lab exposure: which projections ran by column, or their live inputs.
        for (auto& stage:session.stages) {
            stage->select();
            nemo::check(hipDeviceSynchronize(),"hipDeviceSynchronize");
            for (auto& b:stage->blocks) {
                const auto name="blk."+std::to_string(b->idx);
                if (b->moe) b->moe->column.report(std::cerr,name+".shared");
                if (b->dense) b->dense->column.report(std::cerr,name+".ffn");
            }
        }
        if (session.draft) {
            session.draft->owner.select();
            session.draft->mtp.moe.column.report(std::cerr,"mtp.shared");
        }
    }
    if (session.time_chain) {
        size_t local=0,early=0;
        for (auto& stage:session.stages) for (auto& b:stage->blocks) {
            if (b->gdp) local+=b->gdp->local_runs;
            early+=b->early_runs;
        }
        std::cerr<<"local step="<<local<<" front="<<early<<"\n";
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
