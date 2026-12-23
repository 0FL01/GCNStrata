#pragma once
// Included inside nemo. NEMO_LOOP=firm (../firm.hpp). Like Ready and Sharpen this lives
// only in the command loop: the target, its state and every checkpoint are shipped t2's.
struct Firm {
    const bool enabled;
    firm::Audit audit;
    explicit Firm(loop::Mode mode): enabled(mode==loop::Mode::Firm) {}

    static firm::Controls controls(const Session& s) {
        const auto& ids=s.stages[1]->global.model.think;
        return {ids.open,ids.close,ids.tools,s.args_id};
    }
    static float score(const Session& s,int id) {
        if(s.device_winner<0) return s.scores[id]; // restored, or fetched by a draw
        constexpr int rows=SplitHead::rows;
        float value;
        HIP_OK(hipSetDevice(id/rows));
        HIP_OK(hipMemcpy(&value,s.split->part[id/rows].scores+id%rows,sizeof(value),hipMemcpyDeviceToHost));
        if(!std::isfinite(value)) throw std::runtime_error("nonfinite action score");
        return value;
    }
    int sample(Session& s,double temp,double p,int k,uint64_t seed,double min_p) {
        const int winner=s.device_winner;
        // The first draw consumes the ranked shortlist but leaves it intact.
        const bool ranked=s.split->ranked;
        const int id=s.sample(temp,p,k,seed,min_p);
        return firm::decide(id,s.think_phase()>0,winner,controls(s),audit,
            [&] {
                const auto start=std::chrono::steady_clock::now();
                if(s.device_winner>=0) s.split->ranked=ranked;
                const int other=s.sample(temp,p,k,proposal::reseed(seed,1),min_p);
                audit.us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                return other;
            },
            [&](int x) { return score(s,x); });
    }
};
