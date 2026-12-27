#pragma once
#include "chain.hpp"
// Resolve the in-flight GDP banks and stage-0 DSA row before launching
// anything new. On miss, restart at stage 1 only if the sibling won.
// hold keeps the replaced banks until a provisional hit is certified.
// first skips stage 0 when lane C resolves it behind a trailing pass.
inline void Session::resolve(int pos, bool hit, bool recover, bool hold, int first) {
    if (sibling>=0 && hit) {backup_primary(pos,false);++kept;}
    if (recover) {
        ++wins;
        std::copy_n(slot_edge(0,pos+1),wide,slot_edge(0,pos));
        for(auto& b:stages[0]->blocks) if(b->gdp)b->gdp->spec.pop_front();
        stages[0]->commit_oldest();
    }
    for (int d=first;d<3;++d) {
        if (hit) stages[d]->commit_oldest(hold);
        else stages[d]->flush_spec();
    }
    reset_proposal();
}

// Lane C after its cycle: only members and arguments, on a thread the next
// decode (or quiesce) joins before touching stage 0. The lane reserved the
// banks while its cycle was still open.
inline void Session::trail_pass(int id,int position,engram::Context path) {
    (void)::prctl(PR_SET_TIMERSLACK,1000,0,0,0); // 50 us by default, a third of a block
    auto& stage=*stages[0];
    stage.select();
    int block=0;
    const std::function<bool(int)> pace=[&](int k) {
        block=k;
        return trail::pace(k,[&]{ return late.order.load(); },
            [&](int j){ HIP_OK(hipEventRecord(late.mark[j%trail::lead],stage.stream)); },
            [&](int j){ return Late::reached(late.mark[j%trail::lead]); },
            []{ std::this_thread::sleep_for(std::chrono::microseconds(10)); });
    };
    const int done=stage.step(&id,position,1,nullptr,slot_edge(0,position),true,0,nullptr,&path,
                              late.landed[position%2],&pace);
    stage.settle();
    if (done<0) {
        late.cut=true;
        ++late.cuts;
        late.blocks+=int(stage.blocks.size())-block;
    }
}

// With confirm, id comes from the hot half of the target head and may still
// change. Start only work that can be undone, ask, and go on. When it says no,
// return false with the previous prefix and proposals in place (stage 0's KV
// row of the primary excepted, see decode_open). Never publish before it.
inline bool Session::decode(int id,bool ranked,double hint_b,double hint_c,const std::function<bool()>* confirm) {
    if (!pipe3) { forward(&id,1); return true; } // target oracle or unsplit tracer
    const int pos=int(tokens.size());
    // Only the verified ID and its direct child can enter stage 1 here.
    // Even on a sibling win the rejected primary is not the child's parent.
    const int parent=think_phase();
    const int child=profile!=Profile::Off ? stages[1]->global.model.think.age(parent,id) : 0;
    const bool hit=tentative>=0 && tentative==id;
    if (tentative>=0 && !confirm && !std::exchange(observed,false)) draft->observe(hit);
    const int next=tentative2; // in flight at pos+1 (stage 0 done) when hit
    const bool recover=sibling>=0 && sibling==id && pos+2<ctx;
    const bool check_sibling=check_next && pos>=long_gate;
    const bool need_gap=pos+1>=long_gate;
    // A provisional miss keeps every proposal until its certificate.
    const bool fresh=confirm && !hit;
    // C of the last cycle may still be on GPU 0. A steady cycle adopts it, and
    // lane C resolves stage 0 once that pass is queued: the verified token is
    // past stage 0 and need not wait. A miss calls off what is not queued yet.
    std::shared_future<int> prior;
    if (!late.active) late.cut=false; // only the current cancelled C may need repair
    if (late.active) {
        if (time_chain) late.exposed[hit]+=late.task.wait_for(std::chrono::seconds(0))!=std::future_status::ready ||
                                           !Late::reached(late.landed[(pos+1)%2]);
        if (hit && next>=0 && pos+2<ctx) {
            late.order=trail::Hurry;
            late.active=false;
            prior=std::move(late.task);
            late.task=std::shared_future<int>();
        } else if (hit) land();
        else late.join(trail::Drop);
    }
    const bool trailing=prior.valid();
    if (!fresh) resolve(pos,hit,recover,confirm!=nullptr,int(trailing));
    auto* host=ranked ? reinterpret_cast<top_detail::Best*>(cdf_host) : nullptr;
    int projected=-1;
    auto* graft=stages[0]->graft.get();
    const auto prefix=graft?committed_suffix():engram::Context{};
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
        const bool attempt=fresh && !d;
        if (!attempt && !stage.clean()) throw std::runtime_error(Stage::bad_banks);
        stage.select();
        if (attempt) stage.attempt();
        if (d && !sibling_edge) baton.follow(d-1,stage.stream);
        if (d==2) stage.range(pos,input,baton.edge(2),0,int(stage.blocks.size()),false,baton.landed[2]);
        else stage.step(&id,pos,1,input,baton.edge(d),true,parent,staged,
                        !d && graft && !staged ? &path : nullptr,baton.landed[d]);
        if (attempt) stage.settle();
        if (time_chain && d && !sibling_edge && baton.gate[d]) { ++baton.early; baton.late+=baton.reached(d-1); }
    };
    // The head's last receipt implies that S3 landed. Only then publish its
    // hidden row for commit and the next draft.
    auto finish=[&](auto drafted) {
        baton.quiet(drafted);
        if (time_chain) { ++baton.heads; baton.head_late+=baton.reached(3); }
        // A visible Engram miss has no reversible read; an alternate S0
        // occupies both speculative rows. Neither can hide a cold verdict.
        // Check the *new* prefix (a close tag can end a masked region).
        bool split_time=cold && defer && host && !draft_head->foreign && draft_head->inlex[id]
                        && pos+3<ctx && !(hit && check_sibling);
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
    // Reserve the banks of C and leave its stage 0 to the trailing thread,
    // unless that pass reads Engram rows (two host slots, their own order).
    const auto follow=late.on ? std::make_shared<Follower>() : std::shared_ptr<Follower>();
    auto arm=[&](int token,int second) {
        if (!follow) return false;
        auto path=prefix;
        graft->push(path,id);
        graft->push(path,second);
        if (!path.masked && token>=1000) return false;
        stages[0]->select();
        stages[0]->speculate();
        late.cut=false;
        follow->id=token; follow->pos=pos+2; follow->path=path;
        follow->armed=true;
        return true;
    };
    // Lane C as a whole. Once ready is set decode() may return: from there on
    // only this and the reference to follow held by the closure are alive.
    auto spawn=[&](auto& lane) -> std::future<int> {
        if (!follow) return std::async(std::launch::async,std::ref(lane));
        return std::async(std::launch::async,[this,follow,&lane] {
            int g=-1;
            try { g=lane(); }
            catch (...) { follow->armed=false; follow->ready.set_value(); throw; }
            follow->ready.set_value();
            if (follow->armed) trail_pass(follow->id,follow->pos,follow->path);
            return g;
        });
    };
    auto collect=[&](std::future<int>& task,bool ok) {
        if (follow) {
            follow->ready.get_future().wait();
            if (follow->armed && ok) {
                late.task=task.share();
                late.active=true;
                ++late.runs;
                return follow->id;
            }
            if (follow->armed) {
                late.order=trail::Drop;
                task.wait();
                late.order=trail::Run;
            }
        }
        return task.get();
    };
    const bool speculate=pos+2<ctx;
    bool do_check=false;
    // The same stream pair is occupied by A during an unmasked Engram restart.
    draft->exclusive=!hit && graft && prefix.masked;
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
        // Without the joins the verified lane is the cycle: put it on GPU 2
        // before paying for the threads of the other two.
        bool queued=false;
        auto finish_stage2=[&] {
            if (std::exchange(queued,true)) return;
            stages[2]->range(pos,nullptr,baton.edge(2),split2(),int(stages[2]->blocks.size()),false,baton.landed[2],
                             confirm!=nullptr);
        };
        if (late.on) {
            try { finish_stage2(); }
            catch (...) { if (trailing) prior.wait(); discard(); throw; }
        }
        auto b_task=std::async(std::launch::async,[&,allowed] {
            if (trailing) {
                const double from=since();
                (void)prior.get();
                HIP_OK(hipEventSynchronize(late.landed[(pos+1)%2]));
                late.wait_ms+=since()-from;
            }
            run(1,next,pos+1,true); tb1=since();
            if (!allowed.get()) return;
            // Its only reader is the other half, later on the same stream.
            stages[2]->range(pos+1,slot_edge(1,pos+1),nullptr,0,split2(),true,late.parked);
            tb2=since();
        });
        // If C cannot be spawned, release B before its future joins it.
        std::future<int> c_task;
        bool copied=false, normalized=false, checked=false, disagreed=false;
        auto draft_c=[&,allowed] {
            struct Guard { std::atomic<bool>& flag; ~Guard() { flag=true; } } guard{picked};
            if (trailing) {
                (void)prior.get();
                late.order=trail::Run;
                stages[0]->commit_oldest(confirm!=nullptr);
            }
            // Only the real pair at row pos-1 survives. The next cycle
            // writes row pos with the verified pair on either hit or miss.
            int g=ac_copy(id,next);
            if (g<0 && semantic && !check_sibling) {
                g=semantic->offer(tokens,id,next);
                normalized=g>=0;
            }
            if (g<0) {
                draft->step(previous,id,pos-1);
                if(check_sibling){
                    checked=true;
                    const int alt=draft->pick(pos-1);
                    if(alt!=next){
                        disagreed=true;
                        if (!allowed.get()) return -1;
                        backup_primary(pos+1,true);
                        for(auto& b:stages[0]->blocks) if(b->gdp){
                            auto& u=*b->gdp;
                            if(u.spec.size()!=1)throw std::runtime_error("expected B");
                            u.ring_speculate(); // reserve remaining bank but read parent
                            u.read_history=u.history;u.read_matrix=u.matrix;
                        }
                        tc1=since();
                        picked=true;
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
                copied=true;
                draft->append(previous,&id,pos-1,1); // also fences the stream
            }
            tc1=since();
            picked=true;
            if (!allowed.get()) return -1;
            if (arm(g,next)) { tc2=since(); return g; }
            run(0,g,pos+2,true,next); tc2=since();
            return g;
        };
        try { c_task=spawn(draft_c); }
        catch (...) { tell(false); throw; }
        std::exception_ptr failure;
        try {
            if (baton.on) {
                finish_stage2();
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
                stages[2]->range(pos,nullptr,slot_edge(2,pos),split2(),int(stages[2]->blocks.size()),false);
                run(3,id,pos,false); ta1=since();
                projected=split->project_host(previous+width,host); ta2=since();
            }
        } catch (...) { failure=std::current_exception(); }
        tell(false); // no effect unless the launch or the certificate threw
        try { b_task.get(); } catch (...) { if (!failure) failure=std::current_exception(); }
        int g=-1;
        try { g=collect(c_task,!failure); } catch (...) { if (!failure) failure=std::current_exception(); }
        if (failure) { discard(); std::rethrow_exception(failure); }
        if (!accepted) {
            for (int d=0;d<3;++d) stages[d]->revert();
            tentative=id; // the primary itself was the wrong guess
            return false;
        }
        if (confirm) for (int d=0;d<3;++d) stages[d]->release();
        if (normalized) ++semantic->steady;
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
        stages[2]->range(pos,nullptr,slot_edge(2,pos),split2(),int(stages[2]->blocks.size()),false);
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
    bool picked=false;
    // A paired draft borrows stage 0's stream: once A is queued there, the
    // stream itself orders the draft behind it.
    const bool behind=ahead && draft->paired();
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
            if (!overlap_reads && !behind && !wait([&]{return done>0;})) return;
            // Restart picks run on GPUs 0 and 3, off the target token's path.
            draft_head->restart=true;
            draft_head->pair=hint_b>=0;
            const int g=draft_head->forecast(draft->predict(previous,id,pos-1),hint_b,true);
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
                if (d==2) stages[2]->range(pos+1,slot_edge(1,pos+1),nullptr,0,split2(),true,late.parked);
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
            if (g>=0) ++semantic->restart;
            else {
                draft->chain(b_guess,pos);
                draft_head->pair=need_gap || hint_c>=0;
                g=draft_head->forecast(draft->pick(pos),hint_c,false);
                draft_head->pair=false;
                do_check=need_gap && draft_head->gap<cutoff;
            }
            mark([&]{ picked=true; });
            const unsigned char* rows=nullptr;
            if (overlap_reads) {
                if (!wait([&]{return b_read;})) return -1;
                rows=fetch(pos+2,g);
                if (!wait([&]{return b_done>0;})) return -1;
            }
            if (!rows && arm(g,b_guess)) return g;
            run(0,g,pos+2,true,b_guess,rows);
            return g;
        } catch (...) { mark([&]{ failed=true; }); throw; }
    };
    // B waits for the caller to publish done. If spawning C fails, wake B
    // before b_task's destructor joins it, even on a sibling restart.
    std::future<int> c_task;
    try { c_task=spawn(chain); }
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
    try { g=collect(c_task,!failure && !failed); } catch (...) { if (!failure) failure=std::current_exception(); }
    draft_head->restart=false;
    if (failure || failed) { discard(); if (failure) std::rethrow_exception(failure); throw std::runtime_error("pipelined draft failed"); }
    if(recover)alt_t+=rms();
    tentative=b_guess; tentative2=g;check_next=do_check;
    commit(&id,1,projected);
    if (time_chain) { rt[5]=rms(); ++rsn; for (int i=0;i<6;++i) rs[i]+=rt[i]; }
    return true;
}
#include "open_draw.hpp"
