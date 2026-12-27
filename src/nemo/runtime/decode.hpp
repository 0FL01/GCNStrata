#pragma once
#include "chain.hpp"
// Resolve the in-flight GDP banks and stage-0 DSA row before launching
// anything new. On miss, restart at stage 1 only if the sibling won.
inline void Session::resolve(int pos, bool hit, bool recover) {
    if (sibling>=0 && hit) {backup_primary(pos,false);++kept;}
    if (recover && stem>=0) {
        // S0 was the only speculative pass. Its edge is already at pos.
        ++stem_hits;
        stages[0]->commit_oldest();
    } else if (recover) {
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

inline void Session::decode(int id,bool ranked,double hint_b,double hint_c,double ranked_c) {
    if (!pipe3) return forward(&id,1); // target oracle or unsplit tracer
    const int pos=int(tokens.size());
    // Only the verified ID and its direct child can enter stage 1 here.
    // Even on a sibling win the rejected primary is not the child's parent.
    const int parent=think_phase();
    const int child=profile!=Profile::Off ? stages[1]->global.model.think.age(parent,id) : 0;
    const bool hit=tentative>=0 && tentative==id;
    if (tentative>=0 && !std::exchange(observed,false)) draft->observe(hit);
    const int next=tentative2; // in flight at pos+1 (stage 0 done) when hit
    const bool lone=stem>=0 && stem==id;
    const bool recover=((sibling>=0 && sibling==id) || lone) && pos+2<ctx;
    const auto prior=second_choice;
    const bool check=check_next && pos>=long_gate;
    const bool need_gap=pos+1>=long_gate;
    resolve(pos,hit,recover);
    auto* host=ranked ? reinterpret_cast<top_detail::Best*>(cdf_host) : nullptr;
    int projected=-1;
    auto* graft=stages[0]->graft.get();
    const auto prefix=graft?committed_suffix():engram::Context{};
    // -2 disables the lab policy outside .005, -1 selects margin only.
    const bool branch=stem_mode && graft && prefix.masked && !need_gap && ranked_c>=-1;
    const bool carry=branch && stem_mode>=2;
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
    // Queue one stage of the verified token behind its predecessor's event.
    // Only a winning sibling's S0 output arrives through the ordinary edge.
    auto pass=[&](int d,const unsigned char* staged=nullptr) {
        auto& stage=*stages[d];
        const bool sibling_edge=d==1 && recover;
        float* input=!d ? nullptr : sibling_edge ? slot_edge(0,pos) : baton.edge(d-1);
        engram::Context path=prefix;
        if (!stage.clean()) throw std::runtime_error("verified token over speculative banks");
        stage.select();
        if (d && !sibling_edge) baton.follow(d-1,stage.stream);
        if (d==2) stage.range(pos,input,baton.edge(2),0,int(stage.blocks.size()),false,baton.landed[2]);
        else stage.step(&id,pos,1,input,baton.edge(d),true,parent,staged,
                        !d && graft && !staged ? &path : nullptr,baton.landed[d]);
        if (time_chain && d && !sibling_edge && baton.gate[d]) { ++baton.early; baton.late+=baton.reached(d-1); }
    };
    // The head's last receipt implies that S3 landed. Only then publish its
    // hidden row for commit and the next draft.
    auto finish=[&](auto drafted) {
        baton.quiet(drafted);
        if (time_chain) { ++baton.heads; baton.head_late+=baton.reached(3); }
        const int winner=split->project_host(baton.edge(3),host,&baton);
        baton.settle(3);
        std::copy_n(baton.edge(3),width,previous+width);
        return winner;
    };
    const bool speculate=pos+2<ctx;
    bool do_check=false;
    // The same stream pair is occupied by A during an unmasked Engram restart.
    draft->exclusive=!hit && graft && prefix.masked;
    // Caller has fenced primary S0. Reserve the third GDP bank for an
    // alternative at the SAME position, and preserve B's overwritten rows.
    auto fork_b=[&](int alt) {
        backup_primary(pos+1,true);
        for(auto& b:stages[0]->blocks) if(b->gdp){
            auto& u=*b->gdp;
            if(u.spec.size()!=1)throw std::runtime_error("expected B");
            u.ring_speculate(); // reserve remaining bank but read parent
            u.read_history=u.history;u.read_matrix=u.matrix;
        }
        auto path=prefix;
        if (graft) graft->push(path,id); // sibling, not child of next
        stages[0]->step(&alt,pos+1,1,nullptr,slot_edge(0,pos+2),true,0,nullptr,graft?&path:nullptr);
        stages[0]->settle(); sibling=alt;
    };
    const bool refill=branch && next<0;
    if (hit && speculate && (next>=0 || refill)) {
        // Steady: A = id finishes; B = next crosses stages 1..2; C is drafted
        // from hidden[pos-1], id and B, and enters stage 0.
        using Clock=std::chrono::steady_clock;
        const auto t0=Clock::now();
        auto since=[&]{ return std::chrono::duration<double,std::milli>(Clock::now()-t0).count(); };
        double tb1=0,tb2=0,tc1=0,tc2=0,ta1=0,ta2=0;
        std::atomic<bool> picked{false}; // C is off the head shards, also when it fails
        auto b_task=std::async(std::launch::async,[&] {
            if (refill) return;
            run(1,next,pos+1,true); tb1=since();
            stages[2]->range(pos+1,slot_edge(1,pos+1),nullptr,0,split2(),true);
            tb2=since();
        });
        auto c_task=std::async(std::launch::async,[&] {
            struct Guard { std::atomic<bool>& flag; ~Guard() { flag=true; } } guard{picked};
            // Only the real pair at row pos-1 survives. The next cycle
            // writes row pos with the verified pair on either hit or miss.
            if (refill) {
                // B won a fork. Its tail still has to run; use that time to
                // restore one fresh child through S0 instead of idling GPU0.
                // resolve committed B but its losing sibling is still the
                // newest GDP bank. Never use that sibling as C's parent.
                stages[0]->flush_spec();
                const int alt=draft->predict(previous,id,pos-1);
                tc1=since(); picked=true;
                run(0,alt,pos+1,true); tc2=since();
                stem=alt; ++stem_trials;
                return -1;
            }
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
                        tc1=since(); picked=true;
                        fork_b(alt); tc2=since();
                        return -1;
                    }
                }
                draft_head->pair=need_gap || hint_c>=0 || carry;
                draft->chain(next,pos);
                g=draft_head->forecast(draft->pick(pos),hint_c,false);
                draft_head->pair=false;
                do_check=need_gap && draft_head->gap<cutoff;
                if (carry) second_choice={draft_head->runner,draft_head->gap};
            } else {
                ++copies;
                draft->append(previous,&id,pos-1,1); // also fences the stream
            }
            tc1=since();
            picked=true;
            if (carry && second_choice.runner>=0 && prior.fork(second_choice.gap,ranked_c)) {
                ++stem_forks[1];
                fork_b(prior.runner); tc2=since();
                second_choice={};
                return -1;
            }
            run(0,g,pos+2,true,next); tc2=since();
            return g;
        });
        std::exception_ptr failure;
        try {
            if (baton.on) {
                stages[2]->range(pos,nullptr,baton.edge(2),split2(),int(stages[2]->blocks.size()),false,baton.landed[2]);
                if (!baton.gate[3]) baton.settle(2);
                pass(3); ta1=since(); // completely queued, not finished
                projected=finish([&]{return picked.load();}); ta2=since();
            } else {
                stages[2]->range(pos,nullptr,slot_edge(2,pos),split2(),int(stages[2]->blocks.size()),false);
                run(3,id,pos,false); ta1=since();
                projected=split->project_host(previous+width,host); ta2=since();
            }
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
    const bool overlap_reads=graft && !prefix.masked;
    const auto r0=std::chrono::steady_clock::now();
    auto rms=[&]{ return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-r0).count(); };
    // Both drafts need S0 first unless they overlap A's disk read or follow a
    // sibling. Queue it before paying for their threads.
    const bool ahead=baton.on && !recover && !overlap_reads;
    if (ahead) {
        try { pass(0); } catch (...) { discard(); throw; }
    }
    bool picked=false;
    // A paired draft borrows stage 0's stream: once A is queued there, the
    // stream itself orders the draft behind it.
    const bool behind=ahead && draft->paired();
    std::mutex lock;
    std::condition_variable changed;
    int done=int(recover), b_done=0;
    bool drafted=false, failed=false;
    int b_guess=-1;
    StemChoice fresh;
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
            if (!overlap_reads && !behind && !wait([&]{return done>0;})) return;
            // Restart picks run on GPUs 0 and 3, off the target token's path.
            draft_head->restart=true;
            draft_head->pair=hint_b>=0 || branch;
            const int g=draft_head->forecast(draft->predict(previous,id,pos-1),hint_b,true);
            draft_head->pair=false;
            if (branch) fresh={draft_head->runner,draft_head->gap};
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
            const bool copied=g>=0;
            if (copied) ++semantic->restart;
            else {
                draft->chain(b_guess,pos);
                draft_head->pair=need_gap || hint_c>=0 || branch;
                g=draft_head->forecast(draft->pick(pos),hint_c,false);
                draft_head->pair=false;
                do_check=need_gap && draft_head->gap<cutoff;
                if (carry) second_choice={draft_head->runner,draft_head->gap};
            }
            mark([&]{ picked=true; });
            // Masked restart only: b_done>0 above also fences B's S0 rows.
            if (branch && !copied && fresh.fork(draft_head->gap,ranked_c)) {
                ++stem_forks[0];
                fork_b(fresh.runner);
                second_choice={};
                return -1;
            }
            const unsigned char* rows=nullptr;
            if (overlap_reads) {
                if (!wait([&]{return b_read;})) return -1;
                rows=fetch(pos+2,g);
                if (!wait([&]{return b_done>0;})) return -1;
            }
            run(0,g,pos+2,true,b_guess,rows);
            return g;
        } catch (...) { mark([&]{ failed=true; }); throw; }
    };
    // B waits for the caller to publish done. If spawning C fails, wake B
    // before b_task's destructor joins it, even on a sibling restart.
    std::future<int> c_task;
    try { c_task=std::async(std::launch::async,chain); }
    catch (...) { mark([&]{ failed=true; }); throw; }
    std::exception_ptr failure;
    double rt[6]={};
    try {
        if (baton.on) {
            const int first=int(recover);
            if (!ahead) {
                const unsigned char* rows=nullptr;
                if (!first) {
                    rows=fetch(pos,id);
                    mark([&]{a_read=true;});
                }
                pass(first,rows);
            }
            // Followers still see a stage only after its GPU finished it.
            relay_stages(first,4,[&](int d){return baton.gate[d];},[&](int d){pass(d);},[&](int d) {
                baton.settle(d);
                rt[d]=rms();
                mark([&]{ done=d+1; });
            });
            projected=finish([&]{ std::lock_guard<std::mutex> g(lock); return failed || picked; });
            rt[3]=rt[4]=rms(); // no separate host fence between S3 and the head
        } else {
            for (int d=int(recover);d<4;++d) {
                if (d==2) stages[2]->range(pos,slot_edge(1,pos),slot_edge(2,pos),0,int(stages[2]->blocks.size()),false);
                else if (!d && overlap_reads) {
                    const auto* rows=fetch(pos,id);
                    mark([&]{a_read=true;});
                    run(0,id,pos,false,-1,rows);
                } else run(d,id,pos,false);
                rt[d]=rms();
                mark([&]{ done=d+1; });
            }
            projected=split->project_host(previous+width,host);
            rt[4]=rms();
        }
    } catch (...) { failure=std::current_exception(); mark([&]{ failed=true; }); }
    try { b_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
    int g=-1;
    try { g=c_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
    draft_head->restart=false;
    if (failure || failed) { discard(); if (failure) std::rethrow_exception(failure); throw std::runtime_error("pipelined draft failed"); }
    if(recover && !lone)alt_t+=rms();
    tentative=b_guess; tentative2=g;check_next=do_check;
    commit(&id,1,projected);
    if (time_chain) { rt[5]=rms(); ++rsn; for (int i=0;i<6;++i) rs[i]+=rt[i]; }
}
