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
    const bool check=check_next && pos>=long_gate;
    const bool need_gap=pos+1>=long_gate;
    resolve(pos,hit,recover);
    auto* host=ranked ? reinterpret_cast<top_detail::Best*>(cdf_host) : nullptr;
    int projected=-1;
    auto* graft=stages[0]->graft.get();
    const auto prefix=graft?committed_suffix():engram::Context{};
    using Schedule=engram::Lookup::Schedule;
    const bool live=graft && !prefix.masked;
    const bool ahead=live && graft->lane;
    using Ticket=engram::Lane::Ticket;
    auto run=[&](int d, int token, int position, bool spec, int second=-1,
                 const unsigned char* staged=nullptr,Ticket* ticket=nullptr) {
        Ticket local;
        engram::Context path;
        if (!d && graft && !staged && !ticket) {
            path=prefix;
            if (position>pos) graft->push(path,id);
            if (position>pos+1) graft->push(path,second);
            if (ahead) {
                // The exact ID is known. Start tokenizer + I/O before even
                // selecting GPU0, and join only at the block-2 graft.
                ticket=&local;
                graft->lane->issue(local,[graft,path,token,hit]() mutable {
                    return graft->one(path,token,0,hit);
                });
            }
        }
        stages[d]->select();
        if (spec) stages[d]->speculate();
        else if (!stages[d]->clean()) throw std::runtime_error("verified token over speculative banks");
        stages[d]->step(&token,position,1,d?slot_edge(d-1,position):nullptr,
                        d==3?previous+width:slot_edge(d,position),true,position==pos?parent:child,
                        staged,!d && graft && !staged ? &path : nullptr,ticket);
        if (spec) stages[d]->settle();
    };
    const bool speculate=pos+2<ctx;
    bool do_check=false;
    // Steady C owns GPU0 until its pick drains the stream. Masked
    // steady stays private exactly as in D16.
    draft->exclusive=hit && ahead && graft->paired_steady;
    if (hit && speculate && next>=0) {
        // Steady: A = id finishes; B = next crosses stages 1..2; C is drafted
        // from hidden[pos-1], id and B, and enters stage 0.
        using Clock=std::chrono::steady_clock;
        const auto t0=Clock::now();
        auto since=[&]{ return std::chrono::duration<double,std::milli>(Clock::now()-t0).count(); };
        double tb1=0,tb2=0,tc1=0,tc2=0,ta1=0,ta2=0;
        auto b_task=std::async(std::launch::async,[&] {
            run(1,next,pos+1,true); tb1=since();
            stages[2]->range(pos+1,slot_edge(1,pos+1),nullptr,0,split2(),true);
            tb2=since();
        });
        auto c_task=std::async(std::launch::async,[&] {
            // Only the real pair at row pos-1 survives. The next cycle
            // writes row pos with the verified pair on either hit or miss.
            int g=ac_copy(id,next);
            if (g<0 && semantic && !check) {
                g=semantic->offer(tokens,id,next);
                if (g>=0) ++semantic->steady;
            }
            if (g<0) {
                draft->step(previous,id,pos-1);
                if(check){
                    ++checks;
                    const int alt=draft->pick(pos-1);
                    if(alt!=next){
                        ++dis;
                        backup_primary(pos+1,true);
                        for(auto& b:stages[0]->blocks) if(b->gdp){
                            auto& u=*b->gdp;
                            if(u.spec.size()!=1)throw std::runtime_error("expected B");
                            u.ring_speculate(); // reserve remaining bank but read parent
                            u.read_history=u.history;u.read_matrix=u.matrix;
                        }
                        tc1=since();
                        auto path=prefix;
                        if (graft) graft->push(path,id); // sibling, not child of next
                        stages[0]->step(&alt,pos+1,1,nullptr,slot_edge(0,pos+2),true,0,nullptr,graft?&path:nullptr);
                        stages[0]->settle(); tc2=since();sibling=alt;
                        return -1;
                    }
                }
                draft_head->pair=need_gap || hint_c>=0;
                draft->chain(next,pos);
                g=draft_head->forecast(draft->pick(pos),hint_c,false);
                draft_head->pair=false;
                do_check=need_gap && draft_head->gap<cutoff;
            } else {
                ++copies;
                draft->append(previous,&id,pos-1,1); // also fences the stream
            }
            tc1=since();
            run(0,g,pos+2,true,next); tc2=since();
            return g;
        });
        std::exception_ptr failure;
        try {
            stages[2]->range(pos,nullptr,slot_edge(2,pos),split2(),int(stages[2]->blocks.size()),false);
            run(3,id,pos,false); ta1=since();
            projected=split->project_host(previous+width,host); ta2=since();
        } catch (...) { failure=std::current_exception(); }
        try { b_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
        int g=-1;
        try { g=c_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
        if (failure) { discard(); std::rethrow_exception(failure); }
        tentative=next; tentative2=g;check_next=do_check;
        commit(&id,1,projected);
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
        commit(&id,1);
        return;
    }
    if (!speculate) return forward(&id,1);
    // Restart: id crosses every stage; B (fresh draft) follows it through
    // stages 0..2; C (chained) follows B into stage 0.
    // With no disk lookups in a masked segment, use the normal restart
    // schedule. Each path still derives its own validity, even across a close.
    // Auto starts serialized. Only an actual A table miss releases B
    // early, before pread. A cache hit leaves the target uncontended.
    const bool adaptive=ahead && graft->schedule==Schedule::Auto && !recover;
    bool overlap_reads=live && (!ahead || graft->schedule==Schedule::Overlap ||
                                (recover && graft->schedule==Schedule::Auto));
    std::mutex lock;
    std::condition_variable changed;
    int done=int(recover), b_done=0;
    bool drafted=false, failed=false;
    int b_guess=-1;
    // Only the two host row slots are shared between the three lookups.
    // A and C reuse slot 0, separated by the stage 0 fence (done>0).
    bool a_read=recover, b_read=false;
    auto wait=[&](auto pred) {
        std::unique_lock<std::mutex> g(lock);
        changed.wait(g,[&]{return failed || pred();});
        return !failed;
    };
    auto mark=[&](auto fn) {
        { std::lock_guard<std::mutex> g(lock); fn(); }
        changed.notify_all();
    };
    auto fetch=[&](Ticket& ticket,int position,int token) -> const unsigned char* {
        auto path=prefix;
        if (position>pos) graft->push(path,id);
        if (position>pos+1) graft->push(path,b_guess);
        const int slot=(position-pos)%2;
        auto read=[&,path,slot,token,position]() mutable {
            const auto* rows=graft->one(path,token,slot,false,[&] {
                if (position==pos && adaptive) mark([&]{overlap_reads=true;});
            });
            if (position==pos) mark([&]{a_read=true;});
            if (position==pos+1) mark([&]{b_read=true;});
            return rows;
        };
        if (!ahead) return read();
        graft->lane->issue(ticket,std::move(read));
        return nullptr;
    };
    // A separate pre-spawn origin keeps early picks and the host launch
    // cost visible; retain the historical post-spawn pipe3 timers below.
    const bool profile_live=time_chain && live && !recover;
    using Clock=std::chrono::steady_clock;
    const auto start=profile_live ? Clock::now() : Clock::time_point{};
    auto ms=[&]{return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
    LiveRestart sample;
    // Submit before creating B and C. Ticket destruction precedes the
    // restart lock and predicates on every exit, even a failed spawn.
    Ticket a_ticket;
    if (ahead && !recover) fetch(a_ticket,pos,id);
    auto b_task=std::async(std::launch::async,[&] {
        try {
            // With Engram, overlap the restart projection with A's disk read.
            // Single-token MTP has private buffers; no batch workspace is used.
            if (!wait([&]{return overlap_reads || done>0;})) return;
            // Fixed from this point until both picks drain. The chained
            // worker observes this write through publication of drafted.
            draft->exclusive=graft && !overlap_reads;
            // Restart picks run on GPUs 0 and 3, off the target token's path.
            draft_head->restart=true;
            draft_head->pair=hint_b>=0;
            const int g=draft_head->forecast(draft->predict(previous,id,pos-1),hint_b,true);
            draft_head->pair=false;
            if (profile_live) sample.pick_b=ms();
            mark([&]{ b_guess=g; drafted=true; });
            Ticket ticket;
            const unsigned char* rows=nullptr;
            if (overlap_reads) {
                if (!wait([&]{return a_read;})) return;
                rows=fetch(ticket,pos+1,g);
            }
            for (int d=0;d<3;++d) {
                if (!wait([&]{return done>d;})) return;
                if (d==2) stages[2]->range(pos+1,slot_edge(1,pos+1),nullptr,0,split2(),true);
                else run(d,g,pos+1,true,-1,d?nullptr:rows,!d && ticket.result.valid()?&ticket:nullptr);
                if (profile_live && d==0) sample.b0=ms();
                if (profile_live && d==2) sample.b2=ms();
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
            if (g>=0) ++semantic->restart;
            else {
                draft->chain(b_guess,pos);
                draft_head->pair=need_gap || hint_c>=0;
                g=draft_head->forecast(draft->pick(pos),hint_c,false);
                draft_head->pair=false;
                do_check=need_gap && draft_head->gap<cutoff;
            }
            if (profile_live) sample.pick_c=ms();
            Ticket ticket;
            const unsigned char* rows=nullptr;
            if (overlap_reads) {
                if (!wait([&]{return b_read;})) return -1;
                rows=fetch(ticket,pos+2,g);
                if (!wait([&]{return b_done>0;})) return -1;
            }
            run(0,g,pos+2,true,b_guess,rows,ticket.result.valid()?&ticket:nullptr);
            if (profile_live) sample.c0=ms();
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
            else if (!d && ahead) run(0,id,pos,false,-1,nullptr,&a_ticket);
            else if (!d && overlap_reads) {
                const auto* rows=fetch(a_ticket,pos,id);
                run(0,id,pos,false,-1,rows);
            } else run(d,id,pos,false);
            rt[d]=rms();
            if (profile_live && !d) sample.a0=ms();
            mark([&]{ done=d+1; });
        }
        projected=split->project_host(previous+width,host);
        rt[4]=rms();
        if (profile_live) sample.head=ms();
    } catch (...) { failure=std::current_exception(); mark([&]{ failed=true; }); }
    try { b_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
    int g=-1;
    try { g=c_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
    draft_head->restart=false;
    if (failure || failed) { discard(); if (failure) std::rethrow_exception(failure); throw std::runtime_error("pipelined draft failed"); }
    if(recover)alt_t+=rms();
    tentative=b_guess; tentative2=g;check_next=do_check;
    commit(&id,1,projected);
    if (profile_live) {
        auto& p=overlap_reads ? overlap_live : serial_live;
        ++p.n; p.a0+=sample.a0; p.head+=sample.head; p.total+=ms();
        p.pick_b+=sample.pick_b; p.b0+=sample.b0; p.b2+=sample.b2;
        p.pick_c+=sample.pick_c; p.c0+=sample.c0;
    }
    if (time_chain) { rt[5]=rms(); ++rsn; for (int i=0;i<6;++i) rs[i]+=rt[i]; }
}
