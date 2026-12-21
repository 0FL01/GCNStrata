// Run on the T2-THINK profile. Reproduce a nucleus cutoff where a serial
// normalizer and the tiled normalizer lead to different sampled IDs.
#include "../../src/nemo/runtime/protocol.hpp"

int main(int argc,char** argv) try {
    using namespace nemo;
    if(argc!=2) throw std::runtime_error("usage: nemo-margin H5.gguf");
    Model model(argv[1]);
    Session s(model,32768);
    if(s.profile!=Profile::T2Think) throw std::runtime_error("requires t2-think");
    d12::Sharpen policy;
    policy.set(s,.5);
    constexpr double p=.78056148285435;
    std::vector<float> logits(vocab,-38.f);
    logits[0]=0; logits[1]=-1;
    if(sample_cpu(logits,1./(1.5-.5*d12::host_margin(logits)),p,2,2,0.)!=1)
        throw std::runtime_error("serial counterexample not reproduced");
    for(int test=0;test<4;++test) {
        if(test==1) logits[vocab-1]=0;
        if(test==2) logits[vocab/2]=3;
        if(test==3) logits[999]=std::numeric_limits<float>::denorm_min();
        auto& head=*s.split;
        for(int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipMemcpy(head.part[d].scores,logits.data()+d*head.rows,head.rows*sizeof(float),hipMemcpyHostToDevice));
        }
        head.margin=-1;
        s.device_winner=head.measure<topk_detail::keep>(reinterpret_cast<top_detail::Best*>(s.cdf_host));
        head.ranked=s.device_winner>=0;
        if(!head.ranked) {
            if(test!=3) throw std::runtime_error("normal tile rejected");
            s.device_winner=vocab/2; // plain top-1 before a late Y
        }
        double live=head.margin;
        int expected=policy.sample(s,1.,p,2,2,0.);
        if(!test && expected!=0) throw std::runtime_error("tiled counterexample not reproduced");
        s.scores=logits;
        s.device_winner=-1;
        head.margin=.8;
        for(int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipMemset(head.part[d].scores,0,head.rows*sizeof(float)));
        }
        if(policy.sample(s,1.,p,2,2,0.)!=expected || head.margin!=live)
            throw std::runtime_error("checkpoint margin drift");
    }
    std::puts("margin: 4 matched draws and normalizers");
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
