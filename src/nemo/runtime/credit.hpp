#pragma once
// Included inside nemo. Lab replay for t2-credit: the log-probability, under
// the installed gate, of IDs that an ordinary T=1 request already sampled.
// It appends them exactly as prefill does and never draws a token.
struct CreditReplay {
    long rows=0;
    double logp=0;
    Stage::CreditTrace gate;

    static double score(Session& s,const float* hidden,int id) {
        auto& head=*s.split;
        head.project_host(hidden);
        if(head.current) {
            float x;
            const int d=id/head.rows;
            HIP_OK(hipSetDevice(d));
            HIP_OK(hipMemcpy(&x,head.part[d].scores+id%head.rows,sizeof(x),hipMemcpyDeviceToHost));
            double mass=0;
            for(int i=0;i<unit_draw::count;++i) mass+=head.unit[i].mass;
            return x-std::log(mass);
        }
        // Special tiles have no certified mass; use the full scores.
        static std::vector<float> all(vocab);
        head.gather(all.data());
        const double top=*std::max_element(all.begin(),all.end());
        double mass=0;
        for(double x:all) mass+=std::exp(x-top);
        return all[id]-top-std::log(mass);
    }

    // args_saved as in serve: live decode checkpoints after the first [ARGS],
    // where the client's next prompt usually diverges from the sampled IDs.
    static CreditReplay run(Session& s,const Tokens& ids,bool scored,bool& args_saved) {
        CreditReplay out;
        auto& stage=*s.stages[1];
        auto& head=*s.split;
        std::vector<float> first(width);
        s.discard();
        stage.credit_trace={};
        for(size_t at=0;at<ids.size();) {
            const auto begin=ids.begin()+at;
            int n=int(std::min(ids.size()-at,size_t(s.chunk)));
            if(!args_saved) {
                auto hit=std::find(begin,begin+n,s.args_id);
                if(hit!=begin+n) n=int(hit-begin)+1;
            }
            // previous[j] predicts begin[j]. commit() replaces row 0 with the
            // new tip and also projects through head.pinned: keep a copy.
            if(scored) std::copy_n(s.previous,width,first.begin());
            s.forward(&*begin,n);
            if(scored) {
                std::copy(first.begin(),first.end(),head.pinned);
                head.anticipate=true;
                for(int j=0;j<n;++j) out.logp+=score(s,j ? s.previous+size_t(j)*width : head.pinned,begin[j]);
                head.anticipate=false;
                // The split buffers must describe the committed tip again.
                s.device_winner=head.project_host(s.previous);
            }
            if(!args_saved && begin[n-1]==s.args_id) { args_saved=true; s.save(); }
            out.rows+=n;
            at+=n;
        }
        out.gate=stage.credit_trace;
        if(!std::isfinite(out.logp) || !std::isfinite(out.gate.sum) || !std::isfinite(out.gate.square))
            throw std::runtime_error("nonfinite credit score");
        return out;
    }
};
