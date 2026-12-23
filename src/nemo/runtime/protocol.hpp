#pragma once
#include "session.hpp"
#include "../proposal.hpp"
#include "../firm.hpp"
namespace nemo {
// zlib-compatible checksums of the engine's kept token prefix (int32 LE bytes),
// matching zlib.crc32/zlib.adler32 in the adapter's K command.
static_assert(sizeof(int)==4, "K checksums hash int32 token IDs");
uint32_t crc32_bytes(const unsigned char* p, size_t n) {
    static const auto table=[] {
        std::array<uint32_t,256> t{};
        for (uint32_t i=0;i<256;++i) {
            uint32_t c=i;
            for (int k=0;k<8;++k) c=c&1 ? 0xEDB88320u^(c>>1) : c>>1;
            t[i]=c;
        }
        return t;
    }();
    uint32_t c=0xFFFFFFFFu;
    for (size_t i=0;i<n;++i) c=table[(c^p[i])&255]^(c>>8);
    return c^0xFFFFFFFFu;
}
uint32_t adler32_bytes(const unsigned char* p, size_t n) {
    uint32_t a=1,b=0;
    while (n) {
        size_t m=std::min<size_t>(n,5552);
        n-=m;
        while (m--) { a+=*p++; b+=a; }
        a%=65521; b%=65521;
    }
    return (b<<16)|a;
}
bool end(std::istringstream& in) { return in.eof() || (in>>std::ws).eof(); }
// Formatted extraction alone accepts adjacent fields (1+2, 42.5 as
// seed 42 and min_p .5) and wraps negative unsigned integers.
template<typename T>
bool number(std::istringstream& in, T& value) {
    if (end(in)) return false;
    if (std::is_unsigned<T>::value && in.peek()=='-') return false;
    return (in>>value) && (in.eof() || std::isspace(char(in.peek()),in.getloc()));
}
#include "../diagnostics/snapshot.hpp"
#include "../ram_cache.hpp"
#include "../command_input.hpp"
#include "sharpen.hpp"
#include "ready.hpp"
#include "hazard.hpp"
#include "firm.hpp"
#include "score.hpp"
#include "thought_mean.hpp"
void serve(Session& session) {
    RamCache ram(session);
    d12::Sharpen sharp;
    Ready ready(session.loop_mode);
    Hazard hazard(session,Ready::controls(session));
    Firm twice(session.loop_mode);
    Score score(session);
    ThoughtMean mean(session);
    // A D10 binary ignores unknown environment options. Require the exact
    // profile handshake so a mismatched release cannot silently serve stock.
    if(mi50_plan() && (!session.split || !session.split->unit))
        throw std::runtime_error("mi50 plan requires the split head");
    if (mi50_plan()) {
        // Attest the loaded banks, not just the requested decode plan.
        int pairs=0;
        for (const auto& stage:session.stages) for (const auto& b:stage->blocks)
            if (b->moe && b->moe->up.raw && b->moe->down.raw) ++pairs;
        if (!session.stages[0]->tile || pairs!=28 || (session.draft &&
            (!session.draft->mtp.moe.up.raw || !session.draft->mtp.moe.down.raw)))
            throw std::runtime_error("incomplete H5MX1 layout");
    }
    std::cout<<"READY";
    if(session.profile!=Profile::Off) std::cout<<' '<<std::getenv("NEMO_PROFILE");
    if(mi50_plan()) std::cout<<" mi50 h5mx1";
    if(session.loop_mode!=loop::Mode::Off) std::cout<<" loop-"<<loop::label(session.loop_mode);
    if(session.loop_mode==loop::Mode::Exit) std::cout<<'='<<std::getenv("NEMO_LOOP_EXIT");
    std::cout<<std::endl;
    std::string line;
    Tokens pending;
    bool prompt_ready=false;
    bool args_saved=false; // one argument checkpoint per reply
    int reused=0;
    double replay_ms=0;
    uint64_t attempts=0, accepted=0;
    const bool report=session.draft && std::getenv("NEMO_DRAFT_STATS");
    // Lab command G. A RAM branch is found by namespace and IDs, and an arm computes other rows
    // for the same IDs. So an arm looks in a namespace where nothing is, and parks nothing: it
    // can neither borrow a branch of stock nor evict one. Call this only when every live row
    // is one that next computes too.
    std::string home=ram.space;
    auto bind=[&](const loop::Arm& next) {
        session.stages[1]->arm=next;
        ram.space=next.space(home);
        ram.transient=next.from>0;
    };
    CommandInput input(STDIN_FILENO);
    while (input.line(line,[&]{ram.maintain();})) {
        std::istringstream in(line); std::string cmd; in>>cmd;
        if (cmd=="Q" && end(in)) break;
        if (session.split && (cmd=="P" || cmd=="K" || cmd=="X" || cmd=="N" || cmd=="R" || cmd=="SL"))
            session.split->anticipate=false;
        if(session.profile==Profile::T2Think) {
            if(cmd=="P" || cmd=="K" || cmd=="X" || cmd=="R" || cmd=="N" || cmd=="V")
                sharp.set(session,-1);
            if(cmd=="Y" && prompt_ready && pending.empty()) {
                std::string omega;
                if((in>>omega) && end(in) && (omega=="0.5" || omega=="-1")) {
                    sharp.set(session,omega=="0.5" ? 0.5 : -1);
                    std::cout<<"OK "<<session.tokens.size()<<std::endl;
                    continue;
                }
            }
        }
        // V count LF, then count little-endian (int32 position, float32[3072]) records.
        // Only the trusted adapter writes this pipe. Fail closed on framing errors.
        if (cmd=="M" && end(in) && prompt_ready && ram.limit) {
            std::cout<<"RAM "<<ram.source<<' '<<ram.lcp<<' '<<reused<<' '<<session.tokens.size()-reused
                     <<' '<<long(ram.save_ms*1000)<<' '<<long(ram.restore_ms*1000)<<' '<<long(replay_ms*1000)
                     <<' '<<ram.used<<' '<<ram.evicted<<' '<<ram.expired<<' '<<ram.pressure<<' '<<ram.alloc_failures<<std::endl;
            continue;
        }
        if (cmd=="L" && end(in) && ready.enabled && prompt_ready && pending.empty()) {
            const auto& x=ready.audit;
            std::cout<<"LOOP "<<loop::label(session.loop_mode)<<' '<<x.draws<<' '<<x.proposals<<' '<<x.supported
                     <<' '<<x.accepted<<' '<<x.after<<' '<<x.compared<<' '<<x.same_tool<<' '<<x.same_action
                     <<' '<<x.rows<<' '<<long(x.us)<<std::endl;
            continue;
        }
        if (cmd=="L" && end(in) && twice.enabled && prompt_ready && pending.empty()) {
            const auto& x=twice.audit;
            std::cout<<"LOOP "<<loop::label(session.loop_mode)<<' '<<x.draws<<' '<<x.second<<' '<<x.changed
                     <<' '<<x.selected<<' '<<long(x.us)<<std::endl;
            continue;
        }
        // Second visits of the committed rows computed since the last P/K.
        // Every sampled token was decoded before this command is read.
        if (cmd=="L" && end(in) && session.loop_mode!=loop::Mode::Off && prompt_ready && pending.empty()) {
            auto& stage=*session.stages[1];
            const auto visits=stage.visited(reused,int(session.tokens.size())-reused);
            const auto& ids=stage.global.model.think;
            auto x=session.loop_mode==loop::Mode::Reread
                ? loop::summarize_reread(ids,session.tokens,visits,reused,ram.completed)
                : session.loop_mode==loop::Mode::Ground || session.loop_mode==loop::Mode::Renew
                ? loop::summarize_ground(ids,session.tokens,visits,reused,ram.completed,session.loop_mode==loop::Mode::Renew)
                : loop::opens(session.loop_mode)
                ? loop::summarize_outset(ids,session.tokens,visits,reused,ram.completed)
                : session.loop_mode==loop::Mode::Retrace
                ? loop::summarize_retrace(ids,session.tokens,visits,reused,ram.completed)
                : session.loop_mode==loop::Mode::Broad
                ? loop::summarize_broad(ids,session.tokens,visits,reused,ram.completed)
                : session.loop_mode==loop::Mode::Asked
                ? loop::summarize_asked(ids,session.tokens,visits,reused,ram.completed)
                : loop::summarize(ids,session.tokens,visits,reused,ram.completed,
                                  session.loop_mode==loop::Mode::Circuit ? 0 : loop::hold);
            if(session.loop_mode==loop::Mode::Deep) x.mismatched+=loop::misplaced(visits);
            if(session.loop_mode==loop::Mode::Finish) x.mismatched+=loop::misattributed(ids,session.tokens,visits,reused);
            std::cout<<"LOOP "<<loop::label(session.loop_mode)<<' '<<x.rows<<' '<<x.output<<' '<<x.open<<' '<<x.capped
                     <<' '<<x.switched<<' '<<x.mismatched<<' '<<x.rel_p50<<' '<<x.rel_p90<<' '<<x.dose
                     <<' '<<x.switch_energy;
            if(session.loop_mode==loop::Mode::Exit) {
                const auto signals=stage.signaled(reused,int(visits.size()));
                const auto e=loop::summarize_exit(visits,signals,reused,ram.completed);
                std::cout<<' '<<e.familiar_p10<<' '<<e.familiar_p50<<' '<<e.familiar_p90<<' '<<e.familiar_head
                         <<' '<<e.familiar_tail<<' '<<e.decisive_p10<<' '<<e.decisive_p50<<' '<<e.held<<' '<<e.route
                         <<' '<<e.activation_rms<<' '<<e.routing_rms<<' '<<e.total_rms;
            }
            std::cout<<std::endl;
            continue;
        }
        // A: where adrift or retrace enlarged the shift, for each thought computed since the last P/K.
        const bool retraces=session.loop_mode==loop::Mode::Retrace;
        if (state_test && cmd=="A" && end(in) && (retraces || session.loop_mode==loop::Mode::Adrift) &&
            prompt_ready && pending.empty()) {
            auto& stage=*session.stages[1];
            const auto all=loop::courses(stage.global.model.think,session.tokens,
                                         stage.visited(reused,int(session.tokens.size())-reused),reused);
            std::cout<<(retraces ? "RETRACE " : "ADRIFT ")<<all.size();
            for (const auto& x:all) std::cout<<" | "<<x.from<<' '<<x.rows<<' '<<x.opens<<' '<<x.half<<' '<<x.changed
                                             <<' '<<long(x.peak*1e6+.5);
            std::cout<<std::endl;
            continue;
        }
        // A under asked: each turn of the model's computed whole since the last P/K.
        if (state_test && cmd=="A" && end(in) && session.loop_mode==loop::Mode::Asked && prompt_ready && pending.empty()) {
            auto& stage=*session.stages[1];
            const auto& ids=stage.global.model.think;
            const auto all=loop::replies(ids,session.tokens,
                                         stage.visited(reused,int(session.tokens.size())-reused),reused,ids.tools);
            auto ppm=[](double sum,long n) { return n ? long(1e6*sum/n+.5) : 0L; };
            std::cout<<"ASKED "<<all.size();
            for (const auto& x:all) std::cout<<" | "<<x.from<<' '<<x.thought<<' '<<x.action<<' '<<x.calls<<' '<<x.ended
                                             <<' '<<x.asked<<' '<<x.read<<' '<<ppm(x.left,x.read)<<' '<<ppm(x.share,x.read)
                                             <<' '<<ppm(x.dose,x.read)<<' '<<ppm(x.peak,1);
            std::cout<<std::endl;
            continue;
        }
        if (cmd=="N") {
            std::string space;
            if (!(in>>space) || !snapshot::digest(space) || !end(in))
                throw std::runtime_error("invalid namespace");
            pending.clear(); prompt_ready=args_saved=false;
            ram.transition();
            session.stages[0]->visual.rows.clear();
            if(session.draft) session.draft->reset_policy();
            if(session.draft_head) session.draft_head->foreign=DraftHead::window;
            home=space;
            bind({}); // after transition, which parks outgoing rows only if they are stock's
            std::cout<<"OK 0"<<std::endl;
            continue;
        }
        if (cmd=="V") {
            int count;
            if (!number(in,count) || !end(in) || count<0 || count>16384 || count>=session.ctx)
                throw std::runtime_error("invalid visual count");
            VisualRows next;
            for (int i=0;i<count;++i) {
                int pos;
                if (!input.read(reinterpret_cast<char*>(&pos),4) || pos<1 || pos>=session.ctx ||
                    !next.rows.emplace(pos,std::array<float,width>{}).second ||
                    !input.read(reinterpret_cast<char*>(next.rows.at(pos).data()),width*4))
                    throw std::runtime_error("invalid visual row");
            }
            pending.clear();
            prompt_ready=args_saved=false;
            ram.transition();
            bind({});
            session.stages[0]->visual=std::move(next);
            if(session.draft_head) session.draft_head->foreign=DraftHead::window;
            std::cout<<"OK "<<count<<std::endl;
            continue;
        }
        if (state_test && session.profile==Profile::Off && (cmd=="SW" || cmd=="SL") && pending.empty()) {
            std::string key, ids;
            const bool load=cmd=="SL";
            bool ok=(in>>key>>ids) && end(in) && (load || prompt_ready) &&
                snapshot::transfer(session,load,key,ids,args_saved);
            if (ok && load) {
                ram.completed=0; // lab snapshots do not encode the P boundary
                prompt_ready=true;
                attempts=session.draft->attempts;
                accepted=session.draft->accepted;
            }
            std::cout<<(ok?"OK ":"MISS ")<<session.tokens.size()<<std::endl;
            continue;
        }
        if (cmd=="R" && end(in)) {
            ram.clear(); ram.completed=0;
            pending.clear();
            prompt_ready=false;
            args_saved=false;
            session.rewind(0);
            bind({});
            if (session.draft) session.draft->reset_policy();
            std::cout<<"OK"<<std::endl;
            continue;
        }
        if (cmd=="X" && end(in)) {
            session.discard();
            prompt_ready=args_saved=false;
            pending.clear();
            std::cout<<"OK 0"<<std::endl;
            continue;
        }
        if (state_test && cmd=="D" && end(in) && pending.empty() && !session.tokens.empty()) {
            std::cout<<session.state_digest()<<std::endl;
            continue;
        }
        // Numerical comparison across recipes only. Never a cache key or a replacement for D.
        if (state_test && cmd=="D0" && end(in) && pending.empty() && !session.tokens.empty() &&
            (session.profile==Profile::T1 || session.loop_mode==loop::Mode::Deep ||
             (session.profile==Profile::T2 && session.loop_mode==loop::Mode::Off))) {
            std::cout<<session.state_digest(false,false)<<std::endl;
            continue;
        }
        if (state_test && cmd=="J" && session.draft && end(in) && pending.empty() && !session.tokens.empty()) {
            std::cout<<session.state_digest(true)<<std::endl;
            continue;
        }
        // G from passes: late THINK rows from there on as T2 (2), without its second pass (1) or
        // unsteered (0), apart from RAM. G 0 2 is t2 again, and so are N, V and R. The live rows
        // before from stay; those that the other arm computed are dropped. A checkpoint at from
        // is kept however many prompts follow, for the next arm. The next P is required.
        if (state_test && cmd=="G" && pending.empty() && ram.limit && session.profile==Profile::T2 &&
            session.loop_mode==loop::Mode::Off) {
            loop::Arm next;
            if (number(in,next.from) && number(in,next.passes) && end(in) && next.from<session.ctx &&
                loop::Arm::valid(next.from,next.passes)) {
                const auto& arm=session.stages[1]->arm;
                session.rewind(arm.common(next,int(session.tokens.size()))); // also drops drafts in flight
                if(arm.from || next.from) session.early_anchor=next.from;
                bind(next);
                ram.completed=0;
                prompt_ready=args_saved=false;
                std::cout<<"OK "<<session.tokens.size()<<std::endl;
                continue;
            }
        }
        // H least: closing chances over the last prompt, and measure from the next on.
        if (state_test && cmd=="H" && pending.empty() && hazard.available() &&
            (ready.enabled || session.loop_mode==loop::Mode::Off)) {
            int least;
            if (number(in,least) && end(in) && least>=-1) {
                hazard.print(std::cout,std::max(0,least));
                hazard.armed=least>=0;
                continue;
            }
        }
        // W from: scores of the last prompt, and score the next ones from that row; 0 stops.
        if (state_test && cmd=="W" && pending.empty() && score.available()) {
            int from;
            if (number(in,from) && end(in) && from>=0 && from<session.ctx) {
                score.print(std::cout);
                score.from=from;
                continue;
            }
        }
        // U lo hi: mean block-12 input of the last prompt, and read rows [lo,hi) of the next; U 0 0 stops.
        if (state_test && cmd=="U" && pending.empty() && session.profile==Profile::Off) {
            int lo,hi;
            if (number(in,lo) && number(in,hi) && end(in) && lo>=0 && hi<session.ctx && (lo<hi || (!lo && !hi))) {
                mean.print(std::cout);
                mean.lo=lo; mean.hi=hi;
                continue;
            }
        }
        // B seed: one second pass at the tip, inside THINK, at temperature 1. The
        // tip stays. Replies whether ready would close here and the agreed IDs.
        if (state_test && cmd=="B" && ready.enabled && pending.empty() && prompt_ready && session.split && session.think_phase()>0) {
            uint64_t seed;
            if (number(in,seed) && end(in)) {
                const auto x=ready.branch(session,Ready::controls(session),1,1,0,seed,0);
                std::cout<<"BRANCH "<<x.supported<<' '<<x.size;
                for (int i=0;i<x.size;++i) std::cout<<' '<<x.ids[i];
                std::cout<<std::endl;
                continue;
            }
        }
        // K keep crc32 adler32 [ids...]: the prompt is the first `keep` tokens
        // of the engine's own list plus the given suffix. Both checksums of the
        // kept prefix must match, else STALE <tokens> and the adapter resends P.
        long long delta_keep=0;
        if (cmd=="K") {
            uint32_t crc=0, adl=0; long long keep=0;
            if (!number(in,keep) || !number(in,crc) || !number(in,adl) || keep<1 || keep>=session.ctx) {
                std::cout<<"ERR invalid command or context"<<std::endl; continue;
            }
            // A longer keep than the engine holds is a stale mirror (e.g. after
            // R), not a protocol error: the adapter falls back to P.
            const auto* bytes=reinterpret_cast<const unsigned char*>(session.tokens.data());
            const size_t n=size_t(keep)*sizeof(int);
            if (keep>(long long)session.tokens.size() || crc32_bytes(bytes,n)!=crc || adler32_bytes(bytes,n)!=adl) {
                std::cout<<"STALE "<<session.tokens.size()<<std::endl; continue;
            }
            delta_keep=keep;
            cmd="P";
        }
        if (cmd=="P") {
            Tokens ids; int id;
            if (delta_keep) ids.assign(session.tokens.begin(),session.tokens.begin()+delta_keep);
            bool valid=true;
            while (!end(in)) {
                if (!number(in,id) || id<0 || id>=vocab || int(ids.size())>=session.ctx) { valid=false; break; }
                ids.push_back(id);
            }
            for (const auto& row:session.stages[0]->visual.rows)
                if (row.first>=int(ids.size()) || ids[row.first]!=10) { valid=false; break; }
            if (!valid) ids.clear();
            if (!ids.empty()) {
                prompt_ready=false;
                args_saved=false;
                ready.audit={};
                twice.audit={};
                hazard.begin();
                score.begin();
                mean.begin();
                reused=ram.begin(ids);
                ram.completed=0; // partial P/C and X never imply generated output
                replay_ms=0;
                session.anchors.clear();
                // Off-grid checkpoints split the large prefill tiles. Keep
                // D8's aligned schedule on long cold inputs; take adaptive
                // anchors on shorter OCM prompts only, not active appends.
                if(ram.limit && !reused && ids.size()<=32768 && session.stages[0]->visual.rows.empty() && ids.size()>1024) {
                    bool first=true;
                    int last=reused;
                    for(int i=0;i<int(ids.size())-256;++i) {
                        if(ids[i]==session.inst_end && first) {
                            first=false;
                            if(i-128>last+512) {
                                session.early_anchor=i-128;
                                session.anchors.push_back(last=i-128);
                            }
                        }
                        if((ids[i]==session.tool_end || ids[i]==session.inst_end) && i-last>=8192)
                            session.anchors.push_back(last=i+1);
                    }
                }
                // Only verified guesses count. Report deltas per prompt.
                if (report) {
                    attempts=session.draft->attempts;
                    accepted=session.draft->accepted;
                }
                pending=std::move(ids);
                cmd="C";
            }
        }
        if (cmd=="C" && end(in) && !pending.empty()) {
            auto start=snapshot::Clock::now();
            if (hazard.armed || score.from || mean.hi) session.tape=[&](const int* ids,int count) {
                if (hazard.armed) hazard.rows(ids,count);
                if (score.from) score.read(ids,count);
                if (mean.hi) mean.read(count);
            };
            bool finished=session.advance(pending);
            session.tape=nullptr;
            replay_ms+=1000*snapshot::elapsed(start);
            if (finished) {
                ram.completed=int(pending.size());
                prompt_ready=true;
                pending.clear();
                std::cout<<"OK "<<reused<<std::endl;
            } else std::cout<<"MORE "<<session.tokens.size()<<std::endl;
            continue;
        }
        if (cmd=="S" && prompt_ready && !session.tokens.empty() && int(session.tokens.size())<session.ctx) {
            double temp,p,min_p=0; int k; uint64_t seed;
            if (number(in,temp) && number(in,p) && number(in,k) && number(in,seed) &&
                (end(in) || (number(in,min_p) && end(in))) &&
                min_p>=0 && min_p<=1 && std::isfinite(temp) && temp>=0 && p>0 && p<=1 && k>=0 && k<=vocab) {
                if (session.split) session.split->anticipate=temp==1 && p==1 && !k && !min_p;
                int id=ready.enabled ? ready.sample(session,temp,p,k,seed,min_p) :
                       twice.enabled ? twice.sample(session,temp,p,k,seed,min_p) : sharp.sample(session,temp,p,k,seed,min_p);
                // Reply before decoding: the client handles the token while
                // the GPUs advance (every sampled token is decoded, as before;
                // the next command is read once decode returns).
                session.observe(id);
                std::cout<<"T "<<id;
                if (report) std::cout<<" "<<(session.draft->attempts-attempts)<<" "<<(session.draft->accepted-accepted);
                std::cout<<std::endl;
                session.decode(id,topk_detail::supported(temp,p,k,min_p));
                if (id==session.args_id && !std::exchange(args_saved,true)) session.save();
                continue;
            }
        }
        std::cout<<"ERR invalid command or context"<<std::endl;
    }
}
} // namespace nemo
