// Teacher-forced text and code. Uses the same H5MX1 graph and 4-way head;
// never returns a token, logit, activation or model text to the controller.
#include "../../src/nemo/runtime/protocol.hpp"
#include <iomanip>

int main(int argc,char** argv) try {
    using namespace nemo;
    if (argc!=2 || !use_mtp || !mi50_plan() || !split_head || read_profile()!=Profile::Off)
        throw std::runtime_error("expected OFF Fix on MI50 with MTP");
    Model model(argv[1]);
    Session s(model,32768);
    std::vector<float> logits(vocab);
    for (int group=0;group<2;++group) {
        // 32 non-overlapping 256-label intervals per document. No chunk
        // resets within a document. Score t+1 from the target hidden at t.
        Tokens ids(8193);
        for (auto& i:ids) if (!(std::cin>>i) || unsigned(i)>=vocab) throw std::runtime_error("expected 8193 IDs");
        if (ids.front()!=1) throw std::runtime_error("expected BOS");
        s.rewind(0);
        for (int off=0;off<8192;off+=256) {
            s.forward(ids.data()+off,256);
            double nll=0;
            int correct=0;
            for (int i=0;i<256;++i) {
                // commit copies the final hidden to row 0; rows 1..n remain intact.
                int next=ids[off+i+1];
                int best=s.split->project_host(s.previous+(i+1)*width);
                s.split->gather(logits.data());
                if (best!=std::max_element(logits.begin(),logits.end())-logits.begin())
                    throw std::runtime_error("inconsistent top1");
                double sum=0;
                for (float v:logits) sum+=std::exp(double(v)-logits[best]);
                nll+=std::log(sum)+logits[best]-logits[next];
                correct+=best==next;
            }
            if (!(nll>=0 && std::isfinite(nll))) throw std::runtime_error("invalid NLL");
            std::cout<<group<<' '<<off<<' '<<std::setprecision(15)<<nll<<' '<<correct<<std::endl;
        }
        if (auto* l=s.stages[0]->graft.get()) {
            s.stages[0]->select();
            auto [evaluations,fired]=l->graft.stats();
            std::cerr<<"Engram eval="<<evaluations<<" fired="<<fired<<'\n';
            if (evaluations!=8192u*(group+1) || !fired) throw std::runtime_error("no Engram coverage");
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
