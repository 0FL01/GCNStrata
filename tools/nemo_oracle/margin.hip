// Run on the T2-THINK profile. Reproduce a nucleus cutoff where a serial
// normalizer and the tiled normalizer lead to different sampled IDs.
#include "../../src/nemo/runtime/protocol.hpp"

// Use the actual split buffers and DMA path before testing Y. The CPU test
// models the wave sums but cannot catch a broken lane or shard index.
static void check_unit(nemo::SplitHead& head) {
    using namespace nemo;
    namespace u=unit_draw;
    std::vector<float> logits(vocab);
    std::vector<double> cdf(vocab);
    auto project=[&] {
        head.current=false;
        for(int d=0;d<4;++d) {
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipMemcpy(head.part[d].scores,logits.data()+d*head.rows,head.rows*sizeof(float),hipMemcpyHostToDevice));
        }
        return head.unit_projection();
    };
    int direct=0, deferred=0;
    for(int test=0;test<4;++test) {
        std::fill(logits.begin(),logits.end(),test ? -256.f : 0.f);
        if(test) {
            const int edge=test==1 ? u::size : (test-1)*head.rows;
            for(int i:{edge-1,edge,edge+63,edge+64,edge+255,vocab-1}) logits[i]=256.f;
        }
        const int expected=int(std::max_element(logits.begin(),logits.end())-logits.begin());
        if(project()!=expected || !head.current) throw std::runtime_error("wrong split maximum");
        double total=0;
        for(int i=0;i<vocab;++i) {
            total+=std::exp(double(logits[i])-logits[expected]);
            cdf[i]=total;
        }
        for(int i=0;i<4096;++i) {
            double p=sampling_detail::uniform(5000+i);
            int id=u::pick(head.unit,p);
            if(id<0) { ++deferred; continue; }
            ++direct;
            if(id!=std::upper_bound(cdf.begin(),cdf.end(),p*total)-cdf.begin())
                throw std::runtime_error("wrong certified draw");
        }
        if(u::pick(head.unit,0)>=0 || u::pick(head.unit,1.-0x1p-53)>=0)
            throw std::runtime_error("unguarded CDF boundary");
    }
    // A non-negligible CDF on both sides of a single interior maximum.
    // Ties or -256/+256 contrasts alone miss a broken prefix accumulator.
    for(int d=0;d<4;++d) {
        std::fill(logits.begin(),logits.end(),-256.f);
        const int start=(d+1)*head.rows-u::size;
        for(int i:{0,63,255}) logits[start+i]=0.f;
        logits[start+64]=1.f;
        if(project()!=start+64 || !head.current || head.unit[start/u::size].before!=2. ||
           u::pick(head.unit,.25)>=0 || u::pick(head.unit,.5)!=start+64 || u::pick(head.unit,.95)>=0)
            throw std::runtime_error("incorrect interior unit interval");
    }
    if(direct<1000 || deferred<1000) throw std::runtime_error("missing draw coverage");
    for(float special:{std::numeric_limits<float>::denorm_min(),257.f,-257.f,
                       std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        logits[vocab-2]=special;
        if(project()!=-1 || head.current) throw std::runtime_error("special tile certified");
    }
    std::printf("unit: %d certified, %d deferred, 5 special tiles rejected\n",direct,deferred);
}

int main(int argc,char** argv) try {
    using namespace nemo;
    if(argc!=2) throw std::runtime_error("usage: nemo-margin H5.gguf");
    Model model(argv[1]);
    Session s(model,32768);
    if(s.profile!=Profile::T2Think) throw std::runtime_error("requires t2-think");
    if(mi50_plan()) check_unit(*s.split);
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
