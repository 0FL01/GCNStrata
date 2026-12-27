#pragma once
// Resolve the in-flight GDP banks and stage-0 DSA row before launching
// anything new. On miss, restart at stage 1 only if the sibling won.
inline void Session::resolve(int pos, bool hit, bool recover) {
    if (sibling>=0 && hit) {backup_primary(pos,false);++kept;}
    if (recover) {
        ++wins;
        std::copy_n(slot_edge(0,pos+1),wide,slot_edge(0,pos));
        for(auto& b:stages[0]->blocks) if(b->gdp)b->gdp->spec.pop_front();
        stages[0]->commit_oldest();
    }
    for (int d=0;d<3;++d) {
        if (hit) stages[d]->commit_oldest();
        else stages[d]->flush_spec();
    }
    reset_proposal();
}

inline void Session::decode(int id,bool ranked,double hint_b,double hint_c) {
    if (!pipe3) return forward(&id,1); // target oracle or unsplit tracer
    const int pos=int(tokens.size());
    // Only the verified ID and its direct child can enter stage 1 here.
    // Even on a sibling win the rejected primary is not the child's parent.
    const int parent=think_phase();
    const int child=profile!=Profile::Off ? stages[1]->global.model.think.age(parent,id) : 0;
    const bool hit=tentative>=0 && tentative==id;
    if (tentative>=0 && !std::exchange(observed,false)) draft->observe(hit);
    const int next=tentative2; // in flight at pos+1 (stage 0 done) when hit
    const bool recover=sibling>=0 && sibling==id && pos+2<ctx;
    const bool peek=policy>=5 && policy<=7 && !draft_head->foreign;
    const bool adaptive=policy==2 || policy==4 || peek;
    const bool check_fresh=check_next && (adaptive || pos>=long_gate) && policy!=3;
    const bool need_gap=adaptive || (pos+1>=long_gate && policy!=3);
    const auto start18=std::chrono::steady_clock::now();
    auto us=[&]{return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start18).count();};
    Price& x=last18; x.at=pos;x.target=id;x.full=draft_head->foreign>0;
    x.kind=hit?(next>=0?'H':'P'):(recover?'V':tentative<0?'I':'R');
    auto finish18=[&]{x.total=us(); if(log18)trace18.push_back(x);};
    auto estimate=[&](int t) {return Estimate{t,draft_head->pair?draft_head->runner:-1,draft_head->pair?draft_head->gap:-1.f};};
    resolve(pos,hit,recover);
    auto* host=ranked ? reinterpret_cast<top_detail::Best*>(cdf_host) : nullptr;
    int projected=-1;
    auto* graft=stages[0]->graft.get();
    const auto prefix=graft?committed_suffix():engram::Context{};
    x.mask=graft && prefix.masked;
    auto run=[&](int d, int token, int position, bool spec, int second=-1, const unsigned char* staged=nullptr) {
        stages[d]->select();
        if (spec) stages[d]->speculate();
        else if (!stages[d]->clean()) throw std::runtime_error("verified token over speculative banks");
        engram::Context path;
        if (!d && graft && !staged) {
            path=prefix;
            if (position>pos) graft->push(path,id);
            if (position>pos+1) graft->push(path,second);
        }
        stages[d]->step(&token,position,1,d?slot_edge(d-1,position):nullptr,
                        d==3?previous+width:slot_edge(d,position),true,position==pos?parent:child,
                        staged,!d && graft && !staged ? &path : nullptr);
        if (spec) stages[d]->settle();
    };
    const bool speculate=pos+2<ctx;
    bool do_check=false;
    // The same stream pair is occupied by A during an unmasked Engram restart.
    draft->exclusive=!hit && graft && prefix.masked;
    if (hit && speculate && next>=0) {
        std::array<float,wide> mid;
        if(lens) {
            auto& m=*stages[2]; m.select();
            HIP_OK(hipMemcpy(mid.data(),m.slots+size_t(pos%3)*wide,wide*4,hipMemcpyDeviceToHost));
        }
        // Steady: A = id finishes; B = next crosses stages 1..2; C is drafted
        // from hidden[pos-1], id and B, and enters stage 0.
        using Clock=std::chrono::steady_clock;
        const auto t0=Clock::now();
        auto since=[&]{ return std::chrono::duration<double,std::milli>(Clock::now()-t0).count(); };
        double tb1=0,tb2=0,tc1=0,tc2=0,ta1=0,ta2=0;
        auto b_task=std::async(std::launch::async,[&] {
            run(1,next,pos+1,true); tb1=since();x.b1=us();
            stages[2]->range(pos+1,slot_edge(1,pos+1),nullptr,0,split2(),true);
            tb2=since();x.b2=us();
        });
        auto c_task=std::async(std::launch::async,[&] {
            // Only the real pair at row pos-1 survives. The next cycle
            // writes row pos with the verified pair on either hit or miss.
            int g=ac_copy(id,next);if(g>=0)x.copy=1;
            if (g<0 && semantic && !check_fresh) {
                g=semantic->offer(tokens,id,next);
                if (g>=0) {++semantic->steady;x.copy=2;}
            }
            if (g<0) {
                draft->step(previous,id,pos-1);
                if(check_fresh || policy==1){
                    ++checks;
                    draft_head->pair=policy==1;
                    auto sample0=us();
                    const int alt=!peek ? draft->pick(pos-1) : policy==6 ?
                        draft_head->peek<32768>(draft->mtp.x,draft->lead()) :
                        draft_head->peek<16384>(draft->mtp.x,draft->lead());
                    x.proj=us()-sample0; x.b=estimate(alt);
                    draft_head->pair=false;
                    x.check=alt==next?1:2;
                    if(alt!=next && check_fresh && policy!=4 && policy!=7){
                        x.branch=1;
                        ++dis;
                        backup_primary(pos+1,true);
                        for(auto& b:stages[0]->blocks) if(b->gdp){
                            auto& u=*b->gdp;
                            if(u.spec.size()!=1)throw std::runtime_error("expected B");
                            u.ring_speculate(); // reserve remaining bank but read parent
                            u.read_history=u.history;u.read_matrix=u.matrix;
                        }
                        tc1=since();x.cd=us();
                        auto path=prefix;
                        if (graft) graft->push(path,id); // sibling, not child of next
                        stages[0]->step(&alt,pos+1,1,nullptr,slot_edge(0,pos+2),true,0,nullptr,graft?&path:nullptr);
                        stages[0]->settle(); tc2=since();x.c0=us();sibling=alt;
                        return -1;
                    }
                }
                draft_head->pair=need_gap || hint_c>=0 || policy==1;
                draft->chain(next,pos);
                x.c=estimate(draft->pick(pos));g=draft_head->forecast(x.c.first,hint_c,false);
                draft_head->pair=false;
                do_check=need_gap && draft_head->gap<cutoff;
            } else {
                ++copies;
                draft->append(previous,&id,pos-1,1); // also fences the stream
            }
            tc1=since();x.cd=us();
            run(0,g,pos+2,true,next); tc2=since();x.c0=us();
            return g;
        });
        std::exception_ptr failure;
        try {
            stages[2]->range(pos,nullptr,slot_edge(2,pos),split2(),int(stages[2]->blocks.size()),false);
            run(3,id,pos,false); ta1=since(); x.a3=us();
            projected=split->project_host(previous+width,host); ta2=since(); x.head=us();
        } catch (...) { failure=std::current_exception(); }
        try { b_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
        int g=-1;
        try { g=c_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
        if (failure) { discard(); std::rethrow_exception(failure); }
        if(lens && x.check && x.c.first>=0) {
            // Offline counterfactuals on the same natural tape. Only row pos
            // (pair predicted hidden[pos], embed[next]) is uncommitted. The
            // next live step always overwrites it before reading any child.
            std::array<float,width> former,early;
            auto& last=*stages[3];
            draft->owner.select();
            HIP_OK(hipMemcpy(former.data(),draft->h,width*4,hipMemcpyDeviceToHost));
            for(int i=0;i<3;i++) {
                last.select();
                auto* tap=last.r+wide;
                if(i==2) tap=last.raw38;
                else HIP_OK(hipMemcpy(tap,i==0?mid.data():slot_edge(2,pos),wide*4,hipMemcpyHostToDevice));
                auto* z=last.hidden+width;
                wide_input(tap,last.read,last.gain,z,last.stream,1);
                x.direct[i]=draft_head->project(z,last.stream);
                std::copy_n(draft_head->pinned,width,early.data());
                x.pure[i]=draft->predict(early.data(),next,pos);
                for(int j=0;j<width;j++)early[j]=0.5f*(early[j]+former[j]);
                x.mix[i]=draft->predict(early.data(),next,pos);
            }
            x.ref=draft->predict(previous+width,next,pos);
            if(draft->predict(former.data(),next,pos)!=x.c.first)throw std::runtime_error("lens control mismatch");
        }
        tentative=next; tentative2=g;check_next=do_check;
        commit(&id,1,projected);
        finish18();
        if (time_chain) { ++p3n; p3[0]+=ta1; p3[1]+=ta2; p3[2]+=tb1; p3[3]+=tb2; p3[4]+=tc1; p3[5]+=tc2; p3[6]+=since(); }
        return;
    }
    if (hit) {
        // Drafting paused: finish id (stages 0..2 done) and drop the one behind.
        // MTP row pos-1 still holds the chained estimate: write the real pair.
        stages[0]->flush_spec();
        draft->append(previous,&id,pos-1,1);
        stages[2]->range(pos,nullptr,slot_edge(2,pos),split2(),int(stages[2]->blocks.size()),false);
        run(3,id,pos,false);
        commit(&id,1);finish18();
        return;
    }
    if (!speculate) return forward(&id,1);
    // Restart: id crosses every stage; B (fresh draft) follows it through
    // stages 0..2; C (chained) follows B into stage 0.
    // With no disk lookups in a masked segment, use the normal restart
    // schedule. Each path still derives its own validity, even across a close.
    const bool overlap_reads=graft && !prefix.masked;
    std::mutex lock;
    std::condition_variable changed;
    int done=int(recover), b_done=0;
    bool drafted=false, failed=false;
    int b_guess=-1;
    // Only the two host row slots are shared between the three lookups.
    // A and C reuse slot 0, separated by the stage 0 fence (done>0).
    bool a_read=recover, b_read=false;
    auto fetch=[&](int position,int token) {
        auto path=prefix;
        if (position>pos) graft->push(path,id);
        if (position>pos+1) graft->push(path,b_guess);
        return graft->gather(path,&token,1,(position-pos)%2);
    };
    auto wait=[&](auto pred) {
        std::unique_lock<std::mutex> g(lock);
        changed.wait(g,[&]{return failed || pred();});
        return !failed;
    };
    auto mark=[&](auto fn) {
        { std::lock_guard<std::mutex> g(lock); fn(); }
        changed.notify_all();
    };
    auto b_task=std::async(std::launch::async,[&] {
        try {
            // With Engram, overlap the restart projection with A's disk read.
            // Single-token MTP has private buffers; no batch workspace is used.
            if (!overlap_reads && !wait([&]{return done>0;})) return;
            // Restart picks run on GPUs 0 and 3, off the target token's path.
            draft_head->restart=true;
            draft_head->pair=hint_b>=0 || policy==1;
            x.b=estimate(draft->predict(previous,id,pos-1));
            const int g=draft_head->forecast(x.b.first,hint_b,true); x.bd=us();
            draft_head->pair=false;
            mark([&]{ b_guess=g; drafted=true; });
            const unsigned char* rows=nullptr;
            if (overlap_reads) {
                if (!wait([&]{return a_read;})) return;
                rows=fetch(pos+1,g);
                mark([&]{b_read=true;});
            }
            for (int d=0;d<3;++d) {
                if (!wait([&]{return done>d;})) return;
                if (d==2) stages[2]->range(pos+1,slot_edge(1,pos+1),nullptr,0,split2(),true);
                else run(d,g,pos+1,true,-1,d?nullptr:rows);
                (d==0?x.b0:d==1?x.b1:x.b2)=us();
                mark([&]{ b_done=d+1; });
            }
        } catch (...) { mark([&]{ failed=true; }); throw; }
    });
    auto chain=[&] {
        try {
            // Keep the chain off A's critical path. For Engram, overlap it
            // with B's private single-row pass, then fetch C during B.
            if (!wait([&]{return drafted && (overlap_reads ? done>0 : b_done>0);})) return -1;
            // Fresh B already wrote the committed MTP row. Only the
            // speculative C projection can be elided on restart.
            int g=semantic ? semantic->offer(tokens,id,b_guess) : -1;
            if (g>=0) {++semantic->restart;x.copy=2;}
            else {
                draft->chain(b_guess,pos);
                draft_head->pair=need_gap || hint_c>=0 || policy==1;
                x.c=estimate(draft->pick(pos));g=draft_head->forecast(x.c.first,hint_c,false);
                draft_head->pair=false;
                do_check=need_gap && draft_head->gap<cutoff;
            }
            const unsigned char* rows=nullptr;
            if (overlap_reads) {
                if (!wait([&]{return b_read;})) return -1;
                rows=fetch(pos+2,g);
                if (!wait([&]{return b_done>0;})) return -1;
            }
            x.cd=us();run(0,g,pos+2,true,b_guess,rows); x.c0=us();
            return g;
        } catch (...) { mark([&]{ failed=true; }); throw; }
    };
    // B waits for the caller to publish done. If spawning C fails, wake B
    // before b_task's destructor joins it, even on a sibling restart.
    std::future<int> c_task;
    try { c_task=std::async(std::launch::async,chain); }
    catch (...) { mark([&]{ failed=true; }); throw; }
    std::exception_ptr failure;
    const auto r0=std::chrono::steady_clock::now();
    auto rms=[&]{ return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-r0).count(); };
    double rt[6]={};
    try {
        for (int d=int(recover);d<4;++d) {
            if (d==2) stages[2]->range(pos,slot_edge(1,pos),slot_edge(2,pos),0,int(stages[2]->blocks.size()),false);
            else if (!d && overlap_reads) {
                const auto* rows=fetch(pos,id);
                mark([&]{a_read=true;});
                run(0,id,pos,false,-1,rows);
            } else run(d,id,pos,false);
            rt[d]=rms(); (d==0?x.a0:d==1?x.a1:d==2?x.a2:x.a3)=us();
            mark([&]{ done=d+1; });
        }
        projected=split->project_host(previous+width,host);
        rt[4]=rms();x.head=us();
    } catch (...) { failure=std::current_exception(); mark([&]{ failed=true; }); }
    try { b_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
    int g=-1;
    try { g=c_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
    draft_head->restart=false;
    if (failure || failed) { discard(); if (failure) std::rethrow_exception(failure); throw std::runtime_error("pipelined draft failed"); }
    if(recover)alt_t+=rms();
    tentative=b_guess; tentative2=g;check_next=do_check;
    commit(&id,1,projected);
    finish18();
    if (time_chain) { rt[5]=rms(); ++rsn; for (int i=0;i<6;++i) rs[i]+=rt[i]; }
}
