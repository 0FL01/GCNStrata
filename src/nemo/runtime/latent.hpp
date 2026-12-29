#pragma once
// Diagnostic only. One output channel per thread: fixed accumulation order,
// contiguous FP32 matrix rows. Never project an unconfirmed draft.
__global__ void realign(const float* h,const float* a,float* x) {
    int j=blockIdx.x*256+threadIdx.x;
    float z=0;
    for(int i=0;i<width;i++) z=fmaf(h[i],a[i*width+j],z);
    x[j]=z;
}
struct LatentExperiment {
    using Row=std::array<float,width>;
    float norm=0,*matrix=nullptr,*hidden=nullptr,*projected=nullptr;
    Row pause{};
    // Frozen position-wise pauses, fitted on disjoint successful TRAIN
    // traces. No hidden control IDs, learned stopping rule or sampler edits.
    std::vector<Row> phases;
    void load_phases() {
        if(!phases.empty()) return;
        auto path=std::getenv("NEMO_D22_PHASES");
        std::ifstream f(path?path:"",std::ios::binary);
        std::vector<Row> data(32);
        for(auto& row:data) {
            if(!f.read((char*)row.data(),width*4)) throw std::runtime_error("short D22 phases");
            double sq=0;
            for(float v:row) sq+=double(v)*v;
            if(!(std::abs(std::sqrt(sq)/norm-1.)<1e-5)) throw std::runtime_error("invalid D22 phase norm");
        }
        if(f.peek()!=EOF || f.bad()) throw std::runtime_error("long D22 phases");
        phases=std::move(data);
    }
    bool transient=false;
    int clean=0;
    void load(Session& s) {
        if(matrix) return;
        auto path=std::getenv("NEMO_D22_MAP");
        std::ifstream f(path?path:"",std::ios::binary);
        std::vector<float> a(width*width);
        if(!f.read((char*)&norm,4) || !f.read((char*)pause.data(),width*4) ||
           !f.read((char*)a.data(),a.size()*4) || f.peek()!=EOF || !(norm>0 && std::isfinite(norm)))
            throw std::runtime_error("invalid D22 map");
        auto& last=*s.stages[3]; last.select();
        matrix=last.global.alloc(a.size()); hidden=last.global.alloc(width); projected=last.global.alloc(width);
        HIP_OK(hipMemcpy(matrix,a.data(),a.size()*4,hipMemcpyHostToDevice));
    }
    // Lab-only alternative to the linear transport. Read the actual committed
    // vocabulary, never the MTP sketch / provisional shortlist. No RNG draw.
    struct Probe {
        double entropy=0, peak=0, controls=0, norm_ratio=0;
        int last=-1, repeats=0, singleton=0;
        void measure(Session& s,Row* mixture) {
            if(s.device_winner>=0) s.materialize();
            const auto& scores=s.scores;
            const int id=int(std::max_element(scores.begin(),scores.end())-scores.begin());
            repeats+=id==last; last=id;
            const double floor=std::log(.005), best=scores[id];
            double sum=0, logmass=0, special=0;
            std::array<double,width> acc{};
            int kept=0;
            for(int i=0;i<vocab;i++) {
                const double logp=double(scores[i])-best;
                if(logp<floor) continue;
                const double p=std::exp(logp);
                sum+=p; logmass+=p*logp; ++kept;
                if(i<1000) special+=p;
                if(!mixture) continue;
                auto row=s.stages[0]->table+size_t(i)*Stage::row_blocks;
                for(int j=0;j<Stage::row_blocks;j++) {
                    const double scale=p*__half2float(row[j].d);
                    for(int t=0;t<32;t++) acc[j*32+t]+=scale*row[j].q[t];
                }
            }
            singleton+=kept==1;
            entropy+=std::log(sum)-logmass/sum;
            peak+=1/sum; controls+=special/sum;
            if(mixture) for(int j=0;j<width;j++) (*mixture)[j]=float(acc[j]/sum);
        }
    };
    void apply(Session& s,int mode) {
        auto& first=*s.stages[0];auto t=first.global.model.think;
        // 1/2 retain the original exit experiment. 3/4 yield back to S
        // immediately after K; no control token, RNG advance or forced tool.
        const bool soft=mode==5, probe=soft || mode==6;
        const bool clean_checkpoint=mode==9;
        if(clean_checkpoint) mode=8;
        const bool phased=mode==7 || mode==8;
        const int offset=mode==8 ? 16 : 0;
        const bool resume=mode==3 || mode==4 || probe || phased;
        if(resume) mode=phased ? 1 : probe ? 2 : mode-2;
        Probe stats;
        int payload=0;bool open=false;
        for(int id:s.tokens) {
            if(id==t.open) { open=true;payload=0; }
            else if(!t.active(open,id)) open=false;
            else if(id>=1000) ++payload;
        }
        if(!state_test || s.redirect || !first.graft || !open || payload<256 || transient ||
           !s.committed_suffix().masked || s.tokens.size()+16+!resume>=size_t(s.ctx) ||
           !first.visual.rows.empty() || mode<1 || mode>2) throw std::runtime_error("bad D22 fork");
        load(s);
        if(phased) load_phases();
        clean=int(s.tokens.size());
        s.discard(); // Helix drained, release any tentative Pipe3 descendants
        // Auxiliary cost experiment only: save the *text* tip before any
        // private input. This is an ordinary bounded active checkpoint:
        // P still validates LCP and drops it on a shorter prefix. A shifted
        // MTP append will overwrite row clean-1 on the canonical replay.
        if(clean_checkpoint) s.save();
        transient=true;
        Row x{},prev{}; double cosmin=1,cosmax=-1,sum=0;
        // 1000 only occupies a private position in the masked suffix. No
        // embedding lookup or block-zero memo. Never reused by P/K.
        const int occupied=1000;
        for(int k=0;k<16;k++) {
            if(probe) stats.measure(s,soft?&x:nullptr);
            if(mode==1) x=phased ? phases[offset+k] : pause;
            else if(!soft) {
                s.stages[3]->select();
                HIP_OK(hipMemcpy(hidden,s.previous,width*4,hipMemcpyHostToDevice));
                realign<<<width/256,256>>>(hidden,matrix,projected);
                HIP_OK(hipGetLastError());
                HIP_OK(hipMemcpy(x.data(),projected,width*4,hipMemcpyDeviceToHost));
            }
            double sq=0;
            for(float v:x) sq+=double(v)*v;
            if(!(sq>1e-12 && std::isfinite(sq))) throw std::runtime_error("degenerate latent");
            if(probe) stats.norm_ratio+=std::sqrt(sq)/norm;
            if(!soft && mode==2) for(float& v:x) v*=float(norm/std::sqrt(sq));
            if(k) {
                double dot=0;
                for(int i=0;i<width;i++) dot+=double(x[i])*prev[i];
                double sim=dot/(double(norm)*norm);
                if(soft) {
                    double previous_sq=0;
                    for(float v:prev) previous_sq+=double(v)*v;
                    sim=dot/std::sqrt(sq*previous_sq);
                }
                sum+=sim; cosmin=std::min(cosmin,sim);cosmax=std::max(cosmax,sim);
            }
            prev=x;
            first.latent=x.data(); s.forward(&occupied,1); first.latent=nullptr;
        }
        if(!resume) s.forward(&t.close,1);
        std::cout<<"LATENT 16 "<<s.tokens.size()<<' '<<payload<<' '<<cosmin<<' '<<sum/15<<' '<<cosmax;
        if(probe) std::cout<<' '<<stats.entropy/16<<' '<<stats.peak/16<<' '<<stats.controls/16
                           <<' '<<stats.singleton<<' '<<stats.repeats<<' '<<stats.norm_ratio/16;
        std::cout<<std::endl;
    }
};
