// H5 off/mi50, short-context only. For each proposal on the unmodified
// trajectory measure how much target probability mass *could* be recovered
// by selecting the draft runner-up in a tail of the target uniform. Neither
// sampling nor the proposed token changes. This is not a timing benchmark.
#define NEMO_FORECAST_PROBE
#include "../../src/nemo/runtime/protocol.hpp"
#include <iomanip>

namespace {
using namespace nemo;
using Pair=DraftHead::Pair;
void insist(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }

void record(Session& s,Pair p,bool fresh,int sampled,uint64_t seed) {
    insist(s.tentative==p.first && p.first!=p.second && p.gap>=0 && std::isfinite(p.gap),"wrong proposal");
    // s.sample may have materialized scores already. Don't project again.
    if (s.device_winner>=0) s.materialize();
    auto& z=s.scores;
    const double peak=*std::max_element(z.begin(),z.end());
    double sum=0;
    double low[3]{},high[3]{};
    const int ids[]={p.first,p.second,sampled};
    for (int i=0;i<vocab;++i) {
        double before=sum;
        sum+=std::exp(double(z[i])-peak);
        for (int j=0;j<3;++j) if (ids[j]==i) { low[j]=before; high[j]=sum; }
    }
    const double draw=sampling_detail::uniform(seed)*sum;
    insist(low[2]<=draw && draw<high[2],"different target interval");
    std::cout<<fresh<<' '<<(p.second<p.first)<<' '<<p.gap;
    for (int i=0;i<2;++i) std::cout<<' '<<low[i]/sum<<' '<<high[i]/sum;
    std::cout<<'\n';
}

struct Result { Tokens ids; std::string target,draft; int hits=0; };
Result run(Session& s,const Tokens& prompt,const std::vector<uint64_t>& seeds,int eos,bool collect) {
    s.rewind(0);
    s.draft->reset_policy();
    auto& h=*s.draft_head;
    h.foreign=h.window;
    h.observe_pair=collect;
    s.begin_prompt(prompt);
    while(!s.advance(prompt)) {}
    Result r;
    Pair first{},second{};
    bool fresh=false;
    for (auto seed:seeds) {
        int id=s.sample(1.,1.,0,seed,0.);
        const bool hit=s.tentative==id;
        if (collect && !r.ids.empty()) record(s,first,fresh,id,seed);
        r.hits+=hit;
        r.ids.push_back(id);
        h.forecast.clear();
        s.decode(id,false);
        if (collect) {
            // Short-context Pipe3: every restart makes a fresh proposal,
            // followed by a chained one. Hits promote the old child.
            insist(h.forecast.size()==(hit?1u:2u),"unexpected draft schedule");
            fresh=!hit;
            first=fresh ? h.forecast.front() : second;
            second=h.forecast.back();
            insist(first.first==s.tentative && second.first==s.tentative2,"misaligned drafts");
        }
        if (id==eos) break;
    }
    r.target=s.state_digest();
    r.draft=s.state_digest(true);
    return r;
}
}

int main(int argc,char** argv) try {
    insist(argc==2 && mi50_plan() && use_mtp && state_test,"usage: nemo-forecast H5.gguf");
    Model model(argv[1]);
    Session s(model,500000);
    insist(s.stages[0]->graft && s.pipe3 && s.profile==Profile::Off,"expected off and Pipe3");
    s.warmup();
    std::cout<<std::setprecision(17);
    int groups;
    insist(bool(std::cin>>groups) && groups>0 && groups<=32,"invalid groups");
    for (int g=0;g<groups;++g) {
        int n,limit,eos;
        insist(bool(std::cin>>n>>limit>>eos) && n>0 && n<65536 && limit>1 && limit<=2048 && eos>=0 && eos<vocab,"bounds");
        Tokens prompt(n);
        std::vector<uint64_t> seeds(limit);
        for (int& v:prompt) insist(bool(std::cin>>v) && v>=0 && v<vocab,"bad ID");
        for (auto& seed:seeds) insist(bool(std::cin>>seed),"bad draw");
        auto base=run(s,prompt,seeds,eos,false);
        auto measured=run(s,prompt,seeds,eos,true);
        insist(measured.ids==base.ids && measured.hits==base.hits && measured.target==base.target && measured.draft==base.draft,"instrumentation drift");
        std::cout<<"end "<<g<<' '<<base.ids.size()<<' '<<base.hits<<' '<<base.target<<' '<<base.draft<<std::endl;
    }
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
