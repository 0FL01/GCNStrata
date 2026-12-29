#pragma once
// Diagnostic only. One output channel per thread: fixed accumulation order,
// contiguous FP32 matrix rows. Never project an unconfirmed draft.
__global__ void realign(const float* h,const float* a,float* x) {
    int j=blockIdx.x*256+threadIdx.x;
    float z=0;
    for(int i=0;i<width;i++) z=fmaf(h[i],a[i*width+j],z);
    x[j]=z;
}
// Disjoint stripes, *not* an overlapping hipMemcpy. Each lane moves
// its own column in ascending order, preserving every FP32/packed bit.
__global__ void retract_phase(unsigned* base, size_t gap, size_t words) {
    size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<gap) for(;i<words;i+=gap) base[i]=base[i+gap];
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
    std::vector<Row> delta;
    void load_delta() {
        if(!delta.empty()) return;
        auto path=std::getenv("NEMO_D22_DELTA");
        std::ifstream f(path?path:"",std::ios::binary);
        std::vector<Row> data(16);
        for(auto& row:data) {
            if(!f.read((char*)row.data(),width*4)) throw std::runtime_error("short D22 delta");
            double sq=0;
            for(float v:row) sq+=double(v)*v;
            if(!(sq>0 && sq<double(norm)*norm)) throw std::runtime_error("bad D22 delta");
        }
        if(f.peek()!=EOF || f.bad()) throw std::runtime_error("long D22 delta");
        delta=std::move(data);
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
    // A mixed history is an active-only C1 namespace. No RAM donor or
    // textual checksum is allowed to stand for a sequence with private rows.
    std::vector<int> marks;
    bool mixed=false;
    // K as a recurrent micro-step: keep the post-K GDP state and decision,
    // but no externally addressable K keys in subsequent causal attention.
    // Like soft transport this is fixed over the isolated state-test process.
    const bool fold=state_test && std::getenv("NEMO_D22_FOLD") &&
                    std::string(std::getenv("NEMO_D22_FOLD"))=="1";
    const bool seal=state_test && std::getenv("NEMO_D22_FOLD") &&
                    std::string(std::getenv("NEMO_D22_FOLD"))=="2";
    // After an earlier sealed decision, never replay the formatting pair
    // from the training answers into the new one. Close the bridge with
    // two *conditional* means instead, not sampled or prescribed tokens.
    const bool hinge=state_test && std::getenv("NEMO_D22_HINGE") &&
                     std::string(std::getenv("NEMO_D22_HINGE"))=="1";
    // A second intervention WITHIN a decision replaces, never stacks
    // onto, its predecessor. Typed event boundaries are part of the key.
    const bool relay=state_test && std::getenv("NEMO_D22_RELAY") &&
                     std::string(std::getenv("NEMO_D22_RELAY"))=="1";
    bool window=false; // a live E span with 16 extra physical positions
    int cursor(const Session& s) const {return int(s.tokens.size())-(window?16:0);}
    // Natural control or explicit phase replacement. No earlier checkpoint can refer
    // to the private interval. Retain all ordinary rows, not their addresses.
    void close_window(Session& s,bool replacing=false) {
        if(!window || cursor(s)<=clean || s.lead ||
           (replacing ? (!relay || !seal || cursor(s)-clean<256 || s.tokens.back()<1000) : s.tokens.back()>=1000) ||
           (!s.snapshots.empty() && s.snapshots.back().pos>clean))
            throw std::runtime_error("invalid D22 phase retirement");
        s.discard(); // land the target and the shifted draft; forget the mirror
        int n=cursor(s);
        for(int d=0;d<4;++d) {
            s.stages[d]->select();
            s.committed().rows(d,[&](auto r){
                size_t gap=r.bytes(clean,clean+16)/4, count=r.bytes(clean,n)/4;
                retract_phase<<<(gap+255)/256,256>>>(reinterpret_cast<unsigned*>(r.at(clean)),gap,count);
                HIP_OK(hipGetLastError());
            });
            HIP_OK(hipDeviceSynchronize());
        }
        s.tokens.erase(s.tokens.begin()+clean,s.tokens.begin()+clean+16);
        s.committed().lexical_window();
        s.committed().reset_copy_index();
        s.stages[0]->clear_tokens();
        window=false;
    }
    // Fixed over this state-test process. Text and legacy transient E
    // never receive a delta. Z22 replays the same feedback on cold fill.
    const bool transport=state_test && std::getenv("NEMO_D22_DELTA");
    void reset(Session& s) {
        marks.clear(); mixed=false; window=false; s.rewind(0);
        if(s.draft_head) s.committed().lexical_window();
        s.stages[0]->clear_tokens();
    }
    void begin(Session& s, RamCache& ram, std::istringstream& in, Tokens& ids) {
        if(window) reset(s);
        if(!s.stages[0]->visual.rows.empty() || !s.draft || !s.stages[0]->graft)
            throw std::runtime_error("invalid mixed scope");
        std::vector<int> next;
        int id;
        while(!end(in)) {
            if(!number(in,id) || id< -1 || id>=vocab || ids.size()+(id==-1?16:1)>size_t(s.ctx))
                throw std::runtime_error("invalid Z22");
            if(id==-1) {
                if((fold || seal) && (transport || ids.empty() || (!next.empty() && next.back()==int(ids.size()))))
                    throw std::runtime_error("invalid recurrent marker");
                next.push_back(int(ids.size()));
                if(!fold && !seal) ids.insert(ids.end(),16,1000);
            } else ids.push_back(id);
        }
        if(ids.empty() || ((fold || seal) && !next.empty() && next.back()==int(ids.size())))
            throw std::runtime_error("empty or dangling Z22");
        if(seal) for(size_t j=0;j<next.size();++j) {
            int limit=j+1<next.size()?next[j+1]:int(ids.size());
            auto end=std::find_if(ids.begin()+next[j],ids.begin()+limit,[](int t){return t<1000;});
            if(end==ids.begin()+limit && relay && j+1<next.size() && limit-next[j]>=256)continue;
            if(end==ids.begin()+limit || end-ids.begin()+1+16>s.ctx)
                throw std::runtime_error("missing or overflowing D22 closure");
        }
        // Never reuse a post-impulse tip as an unmodified prefix. Snapshots
        // at the exact marker are always the pre-impulse state. A live pulse
        // which did not receive any subsequent S must be abandoned first.
        if(fold && !marks.empty() && marks.back()==int(s.tokens.size())) reset(s);
        // A genuine text 1000 and a private row are different even when
        // their numeric carrier happens to match. Never split a K block.
        int common=int(std::mismatch(s.tokens.begin(),s.tokens.end(),ids.begin(),ids.end()).first-s.tokens.begin());
        auto diff=std::mismatch(marks.begin(),marks.end(),next.begin(),next.end());
        if(diff.first!=marks.end()) common=std::min(common,*diff.first);
        if(diff.second!=next.end()) common=std::min(common,*diff.second);
        s.rewind(common);
        s.committed().lexical_window();
        ram.lcp=common; ram.source=s.tokens.empty()?0:1;
        ram.save_ms=ram.restore_ms=0; ram.completed=0;
        marks=std::move(next); mixed=true; s.anchors.clear();
    }
    bool advance_window(Session& s,const Tokens& ids) {
        const int pos=cursor(s);
        auto next=std::upper_bound(marks.begin(),marks.end(),pos);
        const int limit=next==marks.end()?int(ids.size()):*next;
        const int count=s.quota(int(s.tokens.size()),limit-pos);
        int n=0;
        while(n<count && ids[pos+n++]>=1000) {}
        s.forward(ids.data()+pos,n);
        if(s.tokens.back()<1000) close_window(s);
        else if(pos+n==limit) close_window(s,true);
        return !window && s.tokens.size()==ids.size() && s.advance(ids);
    }
    bool advance(Session& s,const Tokens& ids) {
        if(window) return advance_window(s,ids);
        const int pos=int(s.tokens.size());
        auto it=std::lower_bound(marks.begin(),marks.end(),pos);
        if(it==marks.end()) return s.advance(ids);
        if(*it==pos) {
            apply(s,10,true);
            if(window) return advance_window(s,ids);
            if(!fold) return s.tokens.size()==ids.size() && s.advance(ids);
            // A zero-width transition always consumes at least one following
            // ordinary row before returning MORE. Bound lead at the next mark.
            if(++it==marks.end()) return s.advance(ids);
        }
        {
            // No PP lead across a phase boundary. All other tiles use
            // D21's cancellation quota, including the 16K frontier.
            int n=s.quota(pos,*it-pos);
            int after=*it-pos-n;
            s.forward(ids.data()+pos,n,after?s.quota(pos+n,after):0);
            if(s.tokens.size()%16384==0) s.save();
        }
        return s.tokens.size()==ids.size() && s.advance(ids);
    }
    void apply(Session& s,int mode,bool replay=false) {
        // A TRAIN-only pre-draw diagnostic for delayed interventions. Do not
        // filter an ID or advance RNG. Compare the full-vocabulary transition
        // at the original text frontier and at the two endpoint rows. Return
        // the transient state untouched so it can also be replayed as mode 8.
        const bool audit=mode==15;
        if(audit) {
            if(replay || mixed || !s.draft || seal || fold || relay || transport || hinge)
                throw std::runtime_error("unexpected endpoint probe");
            mode=8;
        }
        // Second-chance test on a protected turn. No target seed or draw
        // is available to this decision. Reject the entire phase if even
        // one control is in its full-vocabulary ranked .005 support.
        if(mode==14) {
            if(replay || !mixed || hinge)throw std::runtime_error("unexpected relay");
            close_window(s,true);
            mode=10;
        }
        const bool review=mode==13;
        if(review) {
            if(!seal || replay) throw std::runtime_error("review requires live seal");
            mode=10;
        }
        const bool durable=mode==10;
        if(durable) mode=8;
        if(window || mixed!=durable) throw std::runtime_error("incompatible D22 history");
        auto& first=*s.stages[0];auto t=first.global.model.think;
        // 1/2 retain the original exit experiment. 3/4 yield back to S
        // immediately after K; no control token, RNG advance or forced tool.
        const bool shift=durable && transport;
        const bool soft=mode==5 || shift, probe=soft || mode==6;
        const bool clean_checkpoint=mode==9;
        if(clean_checkpoint) mode=8;
        const bool phased=!shift && (mode==7 || mode==8);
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
           !s.committed_suffix().masked || s.tokens.size()+16+!resume+!replay>size_t(s.ctx) ||
           !first.visual.rows.empty() || mode<1 || mode>2) throw std::runtime_error("bad D22 fork");
        load(s);
        if(phased) load_phases();
        if(shift) load_delta();
        clean=int(s.tokens.size());
        s.discard(); // Helix drained, release any tentative Pipe3 descendants
        // Auxiliary cost experiment only: save the *text* tip before any
        // private input. This is an ordinary bounded active checkpoint:
        // P still validates LCP and drops it on a shorter prefix. A shifted
        // MTP append will overwrite row clean-1 on the canonical replay.
        std::array<double,4> mass{},margin{};
        auto boundary=[&](int i) {
            Probe p;
            p.measure(s,nullptr);
            auto begin=s.scores.begin();
            mass[i]=p.controls;
            margin[i]=double(*std::max_element(begin,begin+1000))-
                      *std::max_element(begin+1000,s.scores.end());
        };
        if(audit) boundary(0);
        if(clean_checkpoint) s.save();
        const size_t snapshots=s.snapshots.size();
        if(review) s.save(true); // reversible, may not evict an active checkpoint
        transient=!durable;
        if(durable && !replay) {
            if((fold || seal) && (transport || (!marks.empty() && marks.back()>=clean)))
                throw std::runtime_error("duplicate recurrent pulse");
            marks.push_back(clean);
        }
        if(hinge && (!seal || !durable || review || transport || marks.empty()))
            throw std::runtime_error("hinge requires sealed spans");
        // In replay marks includes future events. Only a strictly earlier
        // retained marker may change the policy at this position.
        const bool conditional=hinge && marks.front()<clean;
        Row x{},prev{}; double cosmin=1,cosmax=-1,sum=0;
        // 1000 only occupies a private position in the masked suffix. No
        // embedding lookup or block-zero memo. Never reused by P/K.
        const int occupied=1000;
        for(int k=0;k<16;k++) {
            if(probe) stats.measure(s,soft?&x:nullptr);
            // Preserve the model's own conditional mean input. Translate
            // by the paired TRAIN end-minus-midpoint mean, not a unit
            // direction or a prescribed confidence. No token is selected.
            if(shift) for(int j=0;j<width;++j) x[j]+=delta[k][j];
            const bool bridge=conditional && k>=14;
            if(bridge) stats.measure(s,&x);
            else if(mode==1) x=phased ? phases[offset+k] : pause;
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
                if(soft || bridge) {
                    double previous_sq=0;
                    for(float v:prev) previous_sq+=double(v)*v;
                    sim=dot/std::sqrt(sq*previous_sq);
                }
                sum+=sim; cosmin=std::min(cosmin,sim);cosmax=std::max(cosmax,sim);
            }
            prev=x;
            first.latent=x.data(); s.forward(&occupied,1); first.latent=nullptr;
            if(audit && k>=13) boundary(k-12);
        }
        bool accepted=true;
        if(review) {
            if(s.device_winner>=0) s.materialize();
            auto a=s.scores.begin();
            const double controls=*std::max_element(a,a+1000);
            const double peak=*std::max_element(a,s.scores.end());
            accepted=controls-peak<std::log(.005);
            if(!accepted) {
                s.rewind(clean);
                if(int(s.tokens.size())!=clean || marks.empty() || marks.back()!=clean)
                    throw std::runtime_error("lost pre-review checkpoint");
                marks.pop_back();
                s.committed().lexical_window();
                first.clear_tokens();
            }
            if(s.snapshots.size()>snapshots) s.snapshots.pop_back();
        }
        if(durable && seal) window=accepted;
        if(durable && fold) {
            // No rewind: it would overwrite the new recurrent matrices. K
            // used temporary target rows [clean,clean+16), shifted draft rows
            // [clean-1,clean+15). The next real ID overwrites each first row;
            // neither cache is read beyond its new frontier. `previous` is
            // intentionally the final pulse hidden consumed by that draft.
            s.discard();
            s.tokens.resize(clean);
            s.committed().lexical_window();
            first.clear_tokens();
        }
        if(!resume) s.forward(&t.close,1);
        if(replay) return;
        std::cout<<"LATENT 16 "<<s.tokens.size()<<' '<<payload<<' '<<cosmin<<' '<<sum/15<<' '<<cosmax;
        if(hinge) std::cout<<' '<<int(conditional)<<' '<<stats.controls;
        if(audit) for(int i=0;i<4;i++) std::cout<<' '<<mass[i]<<' '<<margin[i];
        if(review) std::cout<<' '<<int(accepted);
        if(probe) std::cout<<' '<<stats.entropy/16<<' '<<stats.peak/16<<' '<<stats.controls/16
                           <<' '<<stats.singleton<<' '<<stats.repeats<<' '<<stats.norm_ratio/16;
        std::cout<<std::endl;
    }
};
