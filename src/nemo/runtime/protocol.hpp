#pragma once
#include "session.hpp"
#include "../memory23.hpp"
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
#include "swarm.hpp"
void serve(Session& session) {
    RamCache ram(session);
    std::unique_ptr<Swarm> swarm;
    d12::Sharpen sharp;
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
#ifdef NEMO_HYPERLOOP_LITE
    if (!session.stages[3]->tail || !session.stages[0]->graft) throw std::runtime_error("incomplete Hyperloop");
    std::cout<<" lite 68bb3af115f267b5b52b15a65757abd4de91806c0d54a1351b192a0be265ef12"
             <<" 044092a3f0513cc3273f90f59dbb3bfe0941dac749d4783842dad8a0df8c1db8";
#endif
    std::cout<<std::endl;
    std::string line;
    Tokens pending;
    bool prompt_ready=false;
    bool args_saved=false; // one argument checkpoint per reply
    int reused=0;
    double replay_ms=0;
    uint64_t attempts=0, accepted=0;
    const bool report=session.draft && std::getenv("NEMO_DRAFT_STATS");
    CommandInput input(STDIN_FILENO);
    // Only the qualified Zenith layout has both the reversible banks and
    // the two edge head replicas. This is not the state-test handshake.
#ifdef NEMO_HYPERLOOP_LITE
    const bool concurrent=session.helix && session.ctx==500000 && session.batch>=tile_rows &&
                          ram.limit==(size_t(32768)<<20) && report;
#else
    const bool concurrent=false;
#endif
    while (input.line(line,[&]{ram.maintain();})) {
        std::istringstream in(line); std::string cmd; in>>cmd;
        // Only a draw may find lanes of the previous one still in flight.
        if (cmd!="S") session.helix_land();
        if (cmd=="Q" && end(in)) break;
        if(concurrent && !swarm && cmd=="W?" && end(in)) {
            std::cout<<"SWARM 3 FLOW"
#ifdef STRATA_NEMO_MEMORY23
                     <<" M31"
#endif
                     <<std::endl;continue;
        }
        if((concurrent || state_test) && cmd=="W" && prompt_ready && !swarm) {
            int c; Swarm::need(number(in,c) && end(in));
            swarm=std::make_unique<Swarm>(session,c);
            swarm->lane[0].args_saved=args_saved;
            swarm->lane[0].space=ram.space;
            swarm->lane[0].ready=true;
            std::cout<<"OK"<<std::endl;continue;
        }
        ram.staging=nullptr;
        if(swarm && session.batch==8192) {
            static_assert((8192-6*tile_rows)*wide*sizeof(float)>=8*RamCache::stripe);
            ram.staging=reinterpret_cast<char*>(session.pinned+8192*wide)-8*RamCache::stripe;
        }
        if(swarm && cmd!="WS") swarm->duo_rows=-1;
#ifdef STRATA_NEMO_MEMORY23
        // Pure read of the committed tip. Head choice and lifetime belong to
        // the HTTP request, never to the prefix, checkpoint or lane slot.
        if(cmd=="M23" && concurrent) {
            int j,flags;
            Swarm::need(number(in,j) && number(in,flags) && end(in) && flags>=0 && flags<=4);
            if(swarm) Swarm::need(j>=0 && j<swarm->count && swarm->lane[j].ready);
            else Swarm::need(!j && prompt_ready && pending.empty());
            const auto* h=swarm ? swarm->lane[j].hidden.data() : session.previous;
            const int n=swarm ? int(swarm->lane[j].ids.size()) : int(session.tokens.size());
            const int choice=flags==4 ? int(memory23::approve(h))*2 : memory23::route(h,n,flags&1,flags&2);
            std::cout<<"M "<<choice<<std::endl;continue;
        }
        if(cmd=="B23" && concurrent && !swarm && prompt_ready && pending.empty() &&
           !session.tokens.empty() && int(session.tokens.size())<session.ctx) {
            int head; uint64_t seed;
            Swarm::need(number(in,head) && (head==1 || head==2) && number(in,seed) && end(in));
            session.primary_room(session.tokens.size()+Helix::slots);
            if(session.device_winner>=0) session.materialize();
            auto scores=session.scores;
            memory23::apply(session.previous,head,scores.data());
            int id=sample_cpu(scores,1.,1.,0,seed,.005);
            session.split->anticipate=session.defer=false;
            session.observe(id);
            std::cout<<"T "<<id<<' '<<(session.draft->attempts-attempts)<<' '
                     <<(session.draft->accepted-accepted)<<std::endl;
            session.decode(id,false);
            if(id==session.args_id && !std::exchange(args_saved,true)) session.save();
            continue;
        }
        if(cmd=="WM23" && concurrent && swarm) { swarm->generate(in,&input,true);continue; }
#endif
        if(swarm && cmd!="E") {
            int j,id;
            if (state_test && (cmd=="WV" || cmd=="WP" || cmd=="WQ" || cmd=="WG" || cmd=="WD" || cmd=="WR"))
                for(int i=0;i<swarm->count;++i) Swarm::need(swarm->lane[i].pending.empty());
            if(state_test && cmd=="WV") {
                Tokens ids[3];
                for(int i=0;i<swarm->count;++i) {
                    int n; std::string space;
                    Swarm::need(bool(in>>space) && snapshot::digest(space) && number(in,n) && n>0 && n<=session.ctx);
                    if(!i) Swarm::need(space==ram.space);
                    swarm->lane[i].space=space;
                    ids[i].resize(n);
                    for(int& v:ids[i]) Swarm::need(number(in,v));
                }
                Swarm::need(end(in));swarm->waves(ids);
                ram.completed=swarm->lane[0].prompt;
                std::cout<<"OK"<<std::endl;
            } else if(cmd=="W3" && end(in)) {
                swarm->reserve(2,3);std::cout<<"OK"<<std::endl;
            } else if(state_test && cmd=="WR" && number(in,j) && number(in,id) && end(in)) {
                // Pre-grow for a known reservation. Useful for exercising
                // production extents with short, differential continuations.
                Swarm::need(j>=0 && j<swarm->count && id>0 && id<=session.ctx);
                swarm->ensure(j,id);
                std::cout<<"OK"<<std::endl;
            } else if(state_test && cmd=="WP" && number(in,j)) {
                Tokens ids;
                while(!end(in)) {Swarm::need(number(in,id) && id>=0 && id<vocab && ids.size()<8192);ids.push_back(id);}
                swarm->append(j,ids);std::cout<<"OK"<<std::endl;
            } else if((cmd=="WN" || cmd=="WC") && number(in,j)) {
                Swarm::need(j>=0 && j<swarm->count && !(swarm->pair && swarm->pair->active[j]));
                swarm->prompt(j,ram,in,cmd=="WN");
            }
            else if(cmd=="WB" && number(in,j)) swarm->wave_begin(j,ram,in);
            else if(cmd=="WF" && end(in)) swarm->wave_pair();
            else if(cmd=="WX" && number(in,j) && end(in)) {
                swarm->cancel_prompt(j,ram);
                std::cout<<"OK"<<std::endl;
            } else if(cmd=="WS") swarm->generate(in,&input);
            else if(state_test && cmd=="WG") swarm->generate(in);
            else if(cmd=="WL" && number(in,j) && end(in)) {
                Swarm::need(!swarm->pair);
                swarm->collapse(j,ram);
                prompt_ready=swarm->lane[j].ready;
                args_saved=swarm->lane[j].args_saved;
                swarm.reset();
                attempts=session.draft->attempts;accepted=session.draft->accepted;
                std::cout<<"OK "<<session.tokens.size()<<std::endl;
            }
            else if(state_test && cmd=="WD" && number(in,j) && end(in)) swarm->digest(j);
            else if(state_test && cmd=="WQ" && end(in)) {prompt_ready=swarm->lane[0].ready;args_saved=swarm->lane[0].args_saved;swarm->restore();swarm.reset();std::cout<<"OK"<<std::endl;}
            else throw std::runtime_error("bad swarm command");
            continue;
        }
        if (cmd=="E" && end(in)) {
            if (auto& lookup=session.stages[0]->graft) {
                session.stages[0]->select();
                const auto [eval,fired]=lookup->graft.stats();
                const auto io=lookup->table.stats();
                std::cout<<"E "<<engram::manifest<<' '<<engram::scope<<' '<<(eval+lookup->skipped)<<' '<<fired<<' '<<io.reads<<' '<<io.bytes<<' '<<io.cache_hits<<' '<<(io.zeros/24+lookup->skipped)<<std::endl;
            } else std::cout<<"E off 0 0 0 0 0"<<std::endl;
            continue;
        }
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
        if (cmd=="N") {
            std::string space;
            if (!(in>>space) || !snapshot::digest(space) || !end(in))
                throw std::runtime_error("invalid namespace");
            pending.clear(); prompt_ready=args_saved=false;
            ram.transition();
            session.stages[0]->visual.rows.clear();
            session.stages[0]->clear_tokens();
            if(session.draft) session.draft->reset_policy();
            if(session.draft_head) session.draft_head->foreign=DraftHead::window;
            ram.space=space;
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
            session.stages[0]->visual=std::move(next);
            session.stages[0]->clear_tokens();
            if(session.draft_head) session.draft_head->foreign=DraftHead::window;
            std::cout<<"OK "<<count<<std::endl;
            continue;
        }
        if (state_test && !session.stages[0]->graft && session.profile==Profile::Off && (cmd=="SW" || cmd=="SL") && pending.empty()) {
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
            session.stages[0]->clear_tokens();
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
        if (state_test && cmd=="J" && session.draft && end(in) && pending.empty() && !session.tokens.empty()) {
            std::cout<<session.state_digest(true)<<std::endl;
            continue;
        }
        // C1 lab only. Collect the *pre*-target feature for supervised learning,
        // or sample an ephemeral readout delta. Never modify checkpoint scores.
        if (state_test && !swarm && (cmd=="F23" || cmd=="S23") && prompt_ready && pending.empty() &&
            !session.tokens.empty() && int(session.tokens.size())<session.ctx &&
            session.profile==Profile::Off && session.draft) {
            session.primary_room(session.tokens.size()+Helix::slots);
            if(session.device_winner>=0) session.materialize();
            int id=-1;
            if(cmd=="F23") {
                Swarm::need(number(in,id) && end(in) && id>=-1 && id<vocab);
                const auto& logits=session.scores;
                const auto peak=std::max_element(logits.begin(),logits.end());
                std::cout<<"F "<<(peak-logits.begin())<<' '<<(id<0 ? 0.f : *peak-logits[id])<<' ';
                // Raw little-endian FP32 as hex fits the existing line protocol.
                const auto* data=reinterpret_cast<const unsigned char*>(session.previous);
                constexpr char hex[]="0123456789abcdef";
                std::string row(8*width,'0');
                for(int i=0;i<4*width;++i) {
                    row[2*i]=hex[data[i]>>4]; row[2*i+1]=hex[data[i]&15];
                }
                std::cout<<row<<std::endl;
                if(id<0) continue;
            } else {
                uint64_t seed;
                Swarm::need(number(in,seed));
                auto logits=session.scores;
                int last=-1, count=0;
                while(!end(in)) {
                    int token; float change;
                    Swarm::need(number(in,token) && number(in,change) && token>last && token<vocab &&
                                std::isfinite(change) && std::abs(change)<=64 && ++count<=4096);
                    logits[token]+=change;
                    last=token;
                }
                id=sample_cpu(logits,1.,1.,0,seed,.005);
                std::cout<<"T "<<id<<std::endl;
            }
            if(session.split) session.split->anticipate=false;
            session.defer=false;
            session.observe(id);
            session.decode(id,false);
            if(id==session.args_id && !std::exchange(args_saved,true)) session.save();
            continue;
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
                session.primary_room(ids.size()); // before any donor overwrites either plane
                reused=ram.begin(ids);
                session.primary_room(ids.size(),true);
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
            bool finished=session.advance(pending);
            replay_ms+=1000*snapshot::elapsed(start);
            if (finished) {
                ram.completed=int(pending.size());
                prompt_ready=true;
                pending.clear();
                std::cout<<"OK "<<reused<<std::endl;
            } else std::cout<<"MORE "<<session.tokens.size()<<std::endl;
            continue;
        }
        // H is the unit sampler plus two proposal-only lookahead seeds. They
        // are request-local, never restored or consumed by the target sampler.
        const bool hints=cmd=="H" && session.stages[0]->graft;
        if ((cmd=="S" || hints) && prompt_ready && !session.tokens.empty() && int(session.tokens.size())<session.ctx) {
            double temp=1,p=1,min_p=0; int k=0; uint64_t seed,b,c;
            const bool valid=hints ? number(in,seed) && number(in,b) && number(in,c) && end(in)
                : number(in,temp) && number(in,p) && number(in,k) && number(in,seed) &&
                  (end(in) || (number(in,min_p) && end(in))) && min_p>=0 && min_p<=1 &&
                  std::isfinite(temp) && temp>=0 && p>0 && p<=1 && k>=0 && k<=vocab;
            if (valid) {
                // Allow the whole Helix lead or a Pipe3 fork and its backup
                // to land before we can reserve again on the next command.
                session.primary_room(session.tokens.size()+Helix::slots);
                if (session.split) session.split->anticipate=temp==1 && p==1 && !k && !min_p;
                // Reply only after exact sampling. A split draw can already
                // have reversible GPU work in flight when it becomes final.
                // Decode fences before the next command as usual.
                auto reply=[&](int token) {
                    std::cout<<"T "<<token;
                    if (report) std::cout<<" "<<(session.draft->attempts-attempts)<<" "<<(session.draft->accepted-accepted);
                    std::cout<<std::endl;
                };
                session.defer=session.defers(temp,p,k,min_p);
                int id=session.guess(temp,p,k,seed,min_p);
                if (id>=0) id=session.decode_open(id,seed,reply);
                else {
                    session.whole();
                    id=sharp.sample(session,temp,p,k,seed,min_p);
                    if (!hints && session.helix_resume(id)) session.helix_open(id,seed,reply,true);
                    else {
                        session.observe(id);
                        reply(id);
                        session.decode(id,topk_detail::supported(temp,p,k,min_p),
                                       hints ? sampling_detail::uniform(b) : -1,
                                       hints ? sampling_detail::uniform(c) : -1);
                    }
                }
                if (id==session.args_id && !std::exchange(args_saved,true)) session.save();
                continue;
            }
        }
        std::cout<<"ERR invalid command or context"<<std::endl;
    }
    session.helix_land(); // EOF must drain as Q does, including worker failures
}
} // namespace nemo
