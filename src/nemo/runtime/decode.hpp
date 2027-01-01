#pragma once
#include "chain.hpp"
// Resolve the in-flight GDP banks and stage-0 DSA row before launching
// anything new. On miss, restart at stage 1 only if the sibling won.
// hold keeps the replaced banks until a provisional hit is certified.
inline void Session::resolve(int pos, bool hit, bool recover, bool hold) {
    if (sibling>=0 && hit) {backup_primary(pos,false);++kept;}
    if (recover && reseed>=0) {
        // Unlike a fork, the reseed ran alone, at the real position.
        stages[0]->commit_oldest(hold);
        stages[1]->commit_oldest(hold);
        ++seed_hits;
    } else if (recover) {
        ++wins;
        if (lead_update) {
            ++resumed;
            for (int i=0;i<lead1;++i) {
                auto& b=*stages[1]->blocks[i];
                b.gdp->spec.pop_front();
                b.gdp->ring_commit(hold);
                Stage::publish(b);
            }
        }
        std::copy_n(slot_edge(0,pos+1),wide,slot_edge(0,pos));
        for(auto& b:stages[0]->blocks) if(b->gdp)b->gdp->spec.pop_front();
        stages[0]->commit_oldest(hold);
    }
    for (int d=0;d<3;++d) {
        if (hit) stages[d]->commit_oldest(hold);
        // The rejected branch is disposable, but ring_flush would also
        // release the parent bank needed to undo a provisional choice.
        if (hold && (recover || (hit && sibling>=0))) {
            for (auto& b:stages[d]->blocks) if (b->gdp) b->gdp->spec.clear();
        } else if (!hit || (sibling>=0 && d<2)) stages[d]->flush_spec();
    }
    reset_proposal();
}

// With confirm, id comes from the hot half of the target head and may still
// change. Start only work that can be undone, ask, and go on. When it says no,
// return false with the previous prefix intact. A rejected fork loses both
// proposals (see decode_open). Never publish before the verdict.
inline bool Session::decode(int id,bool ranked,double hint_b,double hint_c,const std::function<bool()>* confirm) {
    helix_land(); // no-op unless Helix owns the stages
    const auto& depth=repeat::plan();
    if (!pipe3 || (depth.serial() && !depth.pipe)) { forward(&id,1); return true; } // target oracle or unsplit tracer
    const int pos=int(tokens.size());
    // Only the verified ID and its direct child can enter stage 1 here.
    // Even on a sibling win the rejected primary is not the child's parent.
    const int parent=think_phase();
    const int child=(profile!=Profile::Off || bread::enabled()) ? bread::next(stages[1]->global.model.think,parent,id) : 0;
    // Also cover partial Stage::range calls, which bypass Stage::step.
    int phase_before=parent;
    const auto& control=stages[0]->global.model.think;
    // Only A and its direct child B may reach the correcting stage. Derive
    // both from the incoming committed cursor, never from rejected work.
    // The irreversible Bread latch is NOT the resettable THINK age.
    const int child_age=depth.pipe ? control.age(think_age,id) : 0;
    auto linked=[&](int d,int position,int token) {
        if(!depth.pipe || d!=1) return false;
        if(position==pos) return child==bread::latched && child_age>1+depth.after;
        if(position!=pos+1) throw std::logic_error("D26 speculation length");
        return bread::next(control,child,token)==bread::latched && control.age(child_age,token)>1+depth.after;
    };
    bread::SpanMask current_draw(phase_before,control,&id,1);
    const bool hit=tentative>=0 && tentative==id;
    if (tentative>=0 && !confirm && !std::exchange(observed,false)) draft->observe(hit);
    const int resume=split2()+int(primed);
    const int next=tentative2; // in flight at pos+1 (stage 0 done) when hit
    const bool seeded=reseed>=0 && reseed==id && pos+2<ctx;
    const bool recover=seeded || (sibling>=0 && sibling==id && pos+2<ctx);
    const auto resume1=lead_update;
    if(depth.pipe && (defer || confirm || resume1 || seeded))
        throw std::logic_error("D26 requires full stage 1");
    const bool kept_branch=hit && sibling>=0;
    auto* graft=stages[0]->graft.get();
    const auto prefix=graft?committed_suffix():engram::Context{};
    const bool branch=profile==Profile::Off && defer && baton.on && graft && prefix.masked && !draft_head->foreign &&
                      draft_head->inlex[id] && id>=1000 && pos+3<ctx && pos+1<long_gate;
    const bool recheck=check_next && (pos>=long_gate || branch);
    const bool need_gap=pos+1>=long_gate || branch;
    const float threshold=branch ? 1.f : cutoff;
    // Only a miss on both arms needs a new S0 trial.
    const bool fresh=confirm && !hit && !recover;
    if (!fresh) resolve(pos,hit,recover,confirm!=nullptr);
    auto* host=ranked ? reinterpret_cast<top_detail::Best*>(cdf_host) : nullptr;
    int projected=-1;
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
                        d==3?previous+width:slot_edge(d,position),true,position==pos?parent:
                        position==pos+1?child:bread::next(stages[0]->global.model.think,child,second),
                        staged,!d && graft && !staged ? &path : nullptr,nullptr,nullptr,0,linked(d,position,token));
        if (spec) stages[d]->settle();
    };
    // Queue one stage of the verified token behind its predecessor's event.
    // Only a winning sibling's S0 output arrives through the ordinary edge.
    auto pass=[&](int d,const unsigned char* staged=nullptr) {
        int age=parent;
        bread::SpanMask verified(age,control,&id,1);
        auto& stage=*stages[d];
        const bool sibling_edge=d==1 && recover;
        float* input=!d ? nullptr : sibling_edge ? slot_edge(0,pos) : baton.edge(d-1);
        engram::Context path=prefix;
        const bool attempt=fresh && !d;
        if (!attempt && !stage.clean()) throw std::runtime_error(Stage::bad_banks);
        stage.select();
        if (attempt) stage.attempt();
        if (d && !sibling_edge) baton.follow(d-1,stage.stream);
        if (sibling_edge && (resume1 || confirm)) {
            stage.pending=resume1;
            stage.range(pos,input,baton.edge(1),resume1 ? lead1 : 0,int(stage.blocks.size()),false,
                        baton.landed[1],confirm!=nullptr);
        } else if (d==2) stage.range(pos,input,baton.edge(2),0,int(stage.blocks.size()),false,baton.landed[2]);
        else stage.step(&id,pos,1,input,baton.edge(d),true,parent,staged,
                        !d && graft && !staged ? &path : nullptr,baton.landed[d],nullptr,0,linked(d,pos,id));
        if (attempt) stage.settle();
        if (time_chain && d && !sibling_edge && baton.gate[d]) { ++baton.early; baton.late+=baton.reached(d-1); }
    };
    const bool refill=branch && kept_branch;
    int alternate=-1; // published to the restart chain with b_guess
    // Both branches read A, never the other proposal. S0 saves B's DSA
    // row. S1 stops before the first DSA, so needs only spare GDP banks.
    auto fork_bank=[](GDP& u) {
        if (u.spec.size()!=1) throw std::runtime_error("expected fork primary");
        const int bank=u.ring_free();
        u.ring_open(u.committed,bank);
        u.spec.push_back(bank);
    };
    auto fork_zero=[&](int other) {
        backup_primary(pos+1,true);
        auto& stage=*stages[0];
        for (auto& b:stage.blocks) if (b->gdp) fork_bank(*b->gdp);
        auto path=prefix;
        if (graft) graft->push(path,id);
        stage.step(&other,pos+1,1,nullptr,slot_edge(0,pos+2),true,child,nullptr,graft?&path:nullptr);
        stage.settle();
    };
    auto lead_one=[&](bool fork,int candidate) {
        int age=child;
        bread::SpanMask lead(age,control,&candidate,1);
        auto& mid=*stages[1];
        mid.select();
        auto* rb=mid.slots+size_t((pos+1)%3)*wide;
        move_rows(rb,slot_edge(0,pos+1+int(fork)),wide,hipMemcpyHostToDevice,mid.stream);
        for (int i=0;i<lead1;++i) {
            auto& b=*mid.blocks[i];
            if (fork) fork_bank(*b.gdp);
            else b.gdp->ring_speculate();
            b.run(rb,pos+1,1,mid.stream,mid.fork.get(),mid.fused());
            b.gdp->speculative=false;
        }
        // Preserve the usual fused update into block 14. S1 runs no other
        // blocks before resolution; head shards have private buffers. A
        // discard drops these pointers; no scratch becomes session state.
        lead_update=std::exchange(mid.pending,Pending{});
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(mid.stream));
        if (!lead_update) throw std::logic_error("missing S1 residual");
        if (fork) ++leads;
    };
    // The head's last receipt implies that S3 landed. Only then publish its
    // hidden row for commit and the next draft.
    auto finish=[&](auto drafted) {
        baton.quiet(drafted);
        if (time_chain) { ++baton.heads; baton.head_late+=baton.reached(3); }
        // A visible Engram miss has no reversible read. Below long_gate
        // either side of the fork can now run under a cold verdict.
        // Check the *new* prefix (a close tag can end a masked region).
        bool split_time=cold && defer && host && !draft_head->foreign && draft_head->inlex[id]
                        && pos+3<ctx && !(hit && recheck && !branch);
        if (split_time && graft) {
            auto path=prefix;
            if (id<1000) graft->push(path,id);
            split_time=path.masked;
        }
        const int winner=split_time ? cold->project(baton.edge(3),host,baton)
                                    : split->project_host(baton.edge(3),host,&baton);
        baton.settle(3);
        std::copy_n(baton.edge(3),width,previous+width);
        return winner;
    };
    const bool speculate=pos+2<ctx;
    bool do_check=false;
    // The same stream pair is occupied by A during an unmasked Engram restart.
    // AMBER normally sends the fresh check (and any following C) to all
    // four cards during B's S1/S2. Keep the whole check on MINI's 0+3
    // pair, including the fresh refill if the primary wins. Do not narrow
    // the initial restart duel or manufacture a disagreement by omission.
    const bool compact_check=branch && hit && recheck && next>=0 && lexical::competes(draft_head->mini_ids,next);
    const bool mini=hit && defer && prefix.masked && (!recheck || compact_check) && pos+1<long_gate && hint_c<0 &&
                    !draft_head->foreign && !draft_head->mini_ids.empty();
    draft->exclusive=hit && !refill ? mini : graft && prefix.masked;
    if (refill) {
        // The primary won but its sibling ran in the child's slot. During A's tail,
        // rebuild a fresh single proposal instead of forcing the next draw
        // to cross all four stages. No speculative state enters S2.
        std::atomic<bool> cancelled{false};
        std::atomic<bool> picked{false};
        auto task=std::async(std::launch::async,[&] {
            struct Guard { std::atomic<bool>& flag; ~Guard() { flag=true; } } guard{picked};
            const int g=draft->predict(previous,id,pos-1,lexical::Pick::compact);
            picked=true;
            if (cancelled) return -1;
            run(0,g,pos+1,true);
            if (!cancelled) lead_one(false,g);
            return g;
        });
        try {
            stages[2]->range(pos,nullptr,baton.edge(2),resume,int(stages[2]->blocks.size()),false,
                             baton.landed[2],confirm!=nullptr);
            if (confirm) {
                if (!(*confirm)()) {
                    cancelled=true;
                    baton.settle(2);
                    task.get();
                    for (int d=0;d<3;++d) stages[d]->revert();
                    reset_proposal();
                    return false;
                }
                stages[2]->adopt();
            }
            if (!baton.gate[3]) baton.settle(2);
            pass(3);
            projected=finish([&]{return picked.load();});
            reseed=task.get();
            if (confirm) for (int d=0;d<3;++d) stages[d]->release();
            ++seeds;
        } catch (...) {
            if (task.valid()) task.wait();
            discard();
            throw;
        }
        commit(&id,1,projected);
        return true;
    }
    if (hit && speculate && next>=0) {
        // Steady: A = id finishes; B = next crosses stages 1..2; C is drafted
        // from hidden[pos-1], id and B, and enters stage 0.
        using Clock=std::chrono::steady_clock;
        const auto t0=Clock::now();
        auto since=[&]{ return std::chrono::duration<double,std::milli>(Clock::now()-t0).count(); };
        double tb1=0,tb2=0,tc1=0,tc2=0,ta1=0,ta2=0;
        std::atomic<bool> picked{false}; // C is off the head shards, also when it fails
        // B may cross stage 1 and C may be drafted on a provisional id: both
        // touch only free banks and rows the next cycle rewrites. Everything
        // after that waits for the verdict, which normally precedes them.
        std::promise<bool> verdict;
        const std::shared_future<bool> allowed=verdict.get_future().share();
        bool told=false, accepted=true;
        auto tell=[&](bool ok) {
            if (!std::exchange(told,true)) verdict.set_value(ok);
        };
        if (!confirm) tell(true);
        std::atomic<bool> vacant{false};
        auto b_task=std::async(std::launch::async,[&,allowed] {
            run(1,next,pos+1,true); tb1=since();
            if (!allowed.get()) return;
            if (branch && recheck) {
                // The exact receipt released A's rollback bank. Publish
                // this lane to C only after B's S1 fence and the verdict.
                if (confirm) stages[1]->release();
                vacant=true;
            }
            int age=child;
            bread::SpanMask ahead(age,control,&next,1);
            stages[2]->range(pos+1,slot_edge(1,pos+1),nullptr,0,split2(),true);
            tb2=since();
        });
        // If C cannot be spawned, release B before its future joins it.
        std::future<int> c_task;
        bool copied=false, normalized=false, checked=false, disagreed=false;
        auto draft_c=[&,allowed] {
            struct Guard { std::atomic<bool>& flag; ~Guard() { flag=true; } } guard{picked};
            // Only the real pair at row pos-1 survives. The next cycle
            // writes row pos with the verified pair on either hit or miss.
            int g=ac_copy(id,next);
            if (g<0 && semantic && !recheck) {
                g=semantic->offer(tokens,id,next);
                normalized=g>=0;
            }
            if (g<0) {
                draft->step(previous,id,pos-1);
                if(recheck){
                    checked=true;
                    const int alt=draft->pick(pos-1,compact_check ? lexical::Pick::compact : lexical::Pick::steady);
                    if(alt!=next){
                        disagreed=true;
                        if (!allowed.get()) return -1;
                        tc1=since();
                        picked=true;
                        fork_zero(alt);
                        if (branch && vacant.load()) lead_one(true,alt);
                        tc2=since();sibling=alt;
                        return -1;
                    }
                }
                draft_head->pair=need_gap || hint_c>=0;
                draft->chain(next,pos);
                g=draft_head->forecast(draft->pick(pos,mini ? lexical::Pick::compact : lexical::Pick::steady),hint_c,false);
                draft_head->pair=false;
                do_check=need_gap && draft_head->gap<threshold;
            } else {
                copied=true;
                draft->append(previous,&id,pos-1,1); // also fences the stream
            }
            tc1=since();
            picked=true;
            if (!allowed.get()) return -1;
            run(0,g,pos+2,true,next); tc2=since();
            return g;
        };
        try { c_task=std::async(std::launch::async,draft_c); }
        catch (...) { tell(false); throw; }
        std::exception_ptr failure;
        try {
            if (baton.on) {
                stages[2]->range(pos,nullptr,baton.edge(2),resume,int(stages[2]->blocks.size()),false,baton.landed[2],
                                 confirm!=nullptr);
                if (confirm) {
                    // Stage 3 updates its state in place: ask before queuing it.
                    accepted=(*confirm)();
                    if (accepted) stages[2]->adopt();
                    tell(accepted);
                }
                if (accepted) {
                    if (!baton.gate[3]) baton.settle(2);
                    pass(3); ta1=since(); // completely queued, not finished
                    projected=finish([&]{return picked.load();}); ta2=since();
                } else baton.settle(2);
            } else {
                stages[2]->range(pos,nullptr,slot_edge(2,pos),resume,int(stages[2]->blocks.size()),false);
                run(3,id,pos,false); ta1=since();
                projected=split->project_host(previous+width,host); ta2=since();
            }
        } catch (...) { failure=std::current_exception(); }
        tell(false); // no effect unless the launch or the certificate threw
        try { b_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
        int g=-1;
        try { g=c_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
        if (failure) { discard(); std::rethrow_exception(failure); }
        if (!accepted) {
            for (int d=0;d<3;++d) stages[d]->revert();
            tentative=id; // the primary itself was the wrong guess
            return false;
        }
        if (confirm) for (int d=0;d<3;++d) stages[d]->release();
        if (normalized) ++semantic->steady;
        if (branch && disagreed) ++forks;
        checks+=checked; dis+=disagreed; copies+=copied;
        tentative=next; tentative2=g;check_next=do_check;
        commit(&id,1,projected);
        if (time_chain) { ++p3n; p3[0]+=ta1; p3[1]+=ta2; p3[2]+=tb1; p3[3]+=tb2; p3[4]+=tc1; p3[5]+=tc2; p3[6]+=since(); }
        return true;
    }
    if (hit) {
        // Drafting paused: finish id (stages 0..2 done) and drop the one behind.
        // MTP row pos-1 still holds the chained estimate: write the real pair.
        stages[0]->flush_spec();
        draft->append(previous,&id,pos-1,1);
        stages[2]->range(pos,nullptr,slot_edge(2,pos),resume,int(stages[2]->blocks.size()),false);
        run(3,id,pos,false);
        commit(&id,1);
        return true;
    }
    if (!speculate) { forward(&id,1); return true; }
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
    if (fresh) {
        // Stage 0 takes about 2 ms, its certificate a third of that. Its GDP
        // writes went to spare banks; stages 1..3 and all drafts come later.
        bool accepted=false;
        try {
            if (!ahead) throw std::logic_error(Stage::bad_banks);
            accepted=(*confirm)();
            if (!accepted) baton.settle(0);
        } catch (...) { discard(); throw; }
        if (!accepted) {
            stages[0]->abandon();
            return false;
        }
        stages[0]->adopt();
        resolve(pos,false,false);
    }
    // Only the certified path matters, including on sibling recovery. Pass
    // the mode by value; no provisional or steady pick inherits a restart.
    auto restart_pick=[&](int b=-1) {
        return lexical::restart(defer,prefix.masked,draft_head->foreign,draft_head->inlex,
                                graft ? &graft->controls : nullptr,id,b);
    };
    bool picked=false;
    // A paired draft borrows stage 0's stream: once A is queued there, the
    // stream itself orders the draft behind it.
    const bool behind=ahead && draft->paired();
    std::mutex lock;
    std::condition_variable changed;
    // A provisional recovery can run the exact remaining S1 immediately.
    // Overlap its certificate with the shifted MTP step, but keep B out of
    // S0 until the verdict releases the old prefix. No disk reads here.
    const bool trial_one=confirm && recover;
    int done=int(recover && !trial_one), b_done=0;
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
    // Spend restart headroom on one real GDP+MoE just once. On a hit,
    // S2 begins at the short tail, B uses its ordinary prefix again.
    // DSA/KV is untouched by block 27. The GDP bank remains private
    // and is published or rolled back with other proposals in resolve().
    static_assert(architecture::cuts[2]+split2()==27 &&
                  architecture::graph.blocks[27].mixer==architecture::Mixer::GDP);
    const bool push=profile==Profile::Off && defer && ahead && pos+1<long_gate && !draft_head->foreign && draft_head->inlex[id];
    auto b_task=std::async(std::launch::async,[&] {
        try {
            // With Engram, overlap the restart projection with A's disk read.
            // Single-token MTP has private buffers; no batch workspace is used.
            if (!trial_one && !overlap_reads && !behind && !wait([&]{return done>0;})) return;
            // Restart picks run on GPUs 0 and 3, off the target token's path.
            const bool duel=branch && restart_pick()==lexical::Pick::masked;
            draft_head->pair=hint_b>=0 || duel;
            const int g=draft_head->forecast(draft->predict(previous,id,pos-1,restart_pick()),hint_b,true);
            draft_head->pair=false;
            // The very first draft on a restart is fresh. On close calls
            // cover both leaders instead of extending the uncertain one.
            if (duel && draft_head->gap<.65f) alternate=draft_head->runner;
            mark([&]{ b_guess=g; drafted=true; });
            const unsigned char* rows=nullptr;
            if (overlap_reads) {
                if (!wait([&]{return a_read;})) return;
                rows=fetch(pos+1,g);
                mark([&]{b_read=true;});
            }
            for (int d=0;d<3;++d) {
                if (!wait([&]{return done>d;})) return;
                int age=child;
                bread::SpanMask ahead(age,control,&g,1);
                if (d==2) stages[2]->range(pos+1,slot_edge(1,pos+1),nullptr,0,split2()+int(push),true);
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
            const int other=alternate;
            if (other>=0) {
                mark([&]{ picked=true; });
                fork_zero(other);
                if (!wait([&]{return b_done>=2;})) return -1;
                lead_one(true,other);
                return -1;
            }
            // Fresh B already wrote the committed MTP row. Only the
            // speculative C projection can be elided on restart.
            int g=semantic ? semantic->offer(tokens,id,b_guess) : -1;
            if (g>=0) ++semantic->restart;
            else {
                draft->chain(b_guess,pos);
                draft_head->pair=need_gap || hint_c>=0;
                g=draft_head->forecast(draft->pick(pos,restart_pick(b_guess)),hint_c,false);
                draft_head->pair=false;
                do_check=need_gap && draft_head->gap<threshold;
            }
            mark([&]{ picked=true; });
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
    bool rejected=false;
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
            if (trial_one) {
                if ((*confirm)()) {
                    stages[1]->adopt();
                    for (int d=0;d<3;++d) stages[d]->release();
                    mark([&]{done=1;});
                } else {
                    baton.settle(1);
                    rejected=true;
                    mark([&]{failed=true;});
                }
            }
            // Followers still see a stage only after its GPU finished it.
            if (!rejected) relay_stages(first,4,[&](int d){return baton.gate[d];},[&](int d){pass(d);},[&](int d) {
                baton.settle(d);
                rt[d]=rms();
                mark([&]{ done=d+1; });
            });
            if (!rejected) projected=finish([&]{ std::lock_guard<std::mutex> g(lock); return failed || picked; });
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
    if (rejected) {
        for (int d=0;d<3;++d) stages[d]->revert();
        if (!failure) return false;
    }
    if (failure || failed) { discard(); if (failure) std::rethrow_exception(failure); throw std::runtime_error("pipelined draft failed"); }
    primed=push;
    if(recover && !seeded)alt_t+=rms();
    if (alternate>=0) { sibling=alternate; ++forks; }
    tentative=b_guess; tentative2=g;check_next=do_check;
    commit(&id,1,projected);
    if (time_chain) { rt[5]=rms(); ++rsn; for (int i=0;i<6;++i) rs[i]+=rt[i]; }
    return true;
}
#include "open_draw.hpp"
