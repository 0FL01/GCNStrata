#pragma once
// Included inside nemo after RamCache. NEMO_LOOP=ready and ready-shadow
// (proposal.hpp). Like Sharpen this lives only in the command loop: the target,
// its state and every checkpoint are those of shipped t2.
struct Ready {
    const bool enabled, act;
    proposal::Audit audit;
    explicit Ready(loop::Mode mode): enabled(loop::proposes(mode)), act(mode==loop::Mode::Ready) {}

    static proposal::Controls controls(const Session& s) {
        const auto& ids=s.stages[1]->global.model.think;
        return {ids.open,ids.close,ids.tools,s.args_id};
    }
    int sample(Session& s,double temp,double p,int k,uint64_t seed,double min_p) {
        const auto c=controls(s);
        // The first draw consumes the ranked shortlist but leaves it intact.
        const bool ranked=s.split->ranked;
        const int id=s.sample(temp,p,k,seed,min_p);
        return proposal::decide(id,s.think_phase()>0,act,c,audit,
            [&] {
                if(s.device_winner>=0) s.split->ranked=ranked;
                return s.sample(temp,p,k,proposal::reseed(seed,1),min_p);
            },
            [&] { return branch(s,c,temp,p,k,seed,min_p); });
    }

    // Decode the rehearsal on the live state, then return to the tip exactly as
    // parking and rewinding do. In-flight drafts are dropped, so the ID drawn here
    // restarts the pipeline. KV, index and MTP rows written past the tip are
    // overwritten like those of a rejected draft.
    proposal::Opening branch(Session& s,const proposal::Controls& c,double temp,double p,int k,uint64_t seed,double min_p) {
        const auto start=std::chrono::steady_clock::now();
        const int pos=int(s.tokens.size());
        if(pos+proposal::window+2>=s.ctx) return {};
        s.discard();
        const size_t count=s.snapshots.size();
        s.save(true);
        if(s.snapshots.empty() || s.snapshots.back().pos!=pos) throw std::runtime_error("missing rehearsal checkpoint");
        const auto out=proposal::rehearse(c,seed,[&](int id,uint64_t draw) {
            s.forward(&id,1);
            const int first=s.device_winner;
            if(first<0) throw std::runtime_error("rehearsal requires the split head");
            return proposal::Choice{first,s.sample(temp,p,k,draw,min_p)};
        });
        s.rewind(pos);
        if(int(s.tokens.size())!=pos) throw std::runtime_error("rehearsal did not return to its tip");
        if(s.snapshots.size()>count) s.snapshots.pop_back();
        if(s.draft_head) s.committed().lexical_window();
        audit.us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        return out;
    }
};
