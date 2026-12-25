#pragma once
#include "session.hpp"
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
void serve(Session& session) {
    RamCache ram(session);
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
    auto* loop=session.stages[3]->tail.get();
    if(loop) std::cout<<" loop="<<loop->mode;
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
    while (input.line(line,[&]{ram.maintain();})) {
        std::istringstream in(line); std::string cmd; in>>cmd;
        if (session.head_pairs && cmd!="H") session.head_pairs.reset();
        // Re-score a proposed hidden on the actual device head, including
        // lexical ordering and runner-up ties. Only on reset, never in-session.
        if (state_test && cmd=="HEVAL" && session.draft_head && !prompt_ready &&
            !session.tokens.size() && pending.empty() && session.stages[0]->graft && std::getenv("NEMO_HEAD_DIR")) {
            int full;
            std::string hex;
            auto& head=*session.draft_head;
            if(!number(in,full) || (full!=0 && full!=1) || !(in>>hex) || !end(in) ||
               hex.size()!=width*8 || head.restart || head.pair) throw std::runtime_error("invalid head replay");
            auto nibble=[](char c) {
                if(c>='0' && c<='9') return c-'0';
                if(c>='a' && c<='f') return c-'a'+10;
                throw std::runtime_error("bad head hex");
            };
            auto* p=reinterpret_cast<unsigned char*>(head.pinned);
            for(int i=0;i<width*4;++i) p[i]=16*nibble(hex[2*i])+nibble(hex[2*i+1]);
            for(int i=0;i<width;++i) if(!std::isfinite(head.pinned[i])) throw std::runtime_error("bad head input");
            head.pair=true;
            int first=head.project_pinned(full);
            head.pair=false;
            uint32_t bits;
            std::memcpy(&bits,&head.gap,sizeof(bits));
            std::cout<<"HEAD "<<first<<' '<<head.runner<<' '<<bits<<std::endl;
            continue;
        }
        if (state_test && cmd=="HEAD" && prompt_ready && pending.empty() && session.pipe3 &&
            session.stages[0]->graft && session.tentative<0) {
            int index;
            if(!number(in,index) || index<0 || !end(in)) throw std::runtime_error("head capture index");
            session.head_pairs=std::make_unique<HeadPairs>(index);
            std::cout<<"HEAD "<<index<<std::endl;
            continue;
        }
        if (cmd=="Q" && end(in)) break;
        if (state_test && cmd=="PAIR" && loop && loop->dual() && !loop->remaining && pending.empty()) {
            int index,count;
            const auto* dir=std::getenv("NEMO_PAIR_DIR");
            if(!dir || !number(in,index) || index<0 || !number(in,count) || count<=0 || count>8192 || !end(in))
                throw std::runtime_error("capture request");
            loop->pairs.open(std::string(dir)+"/"+std::to_string(index)+".f32",std::ios::binary);
            if(!loop->pairs) throw std::runtime_error("capture path");
            loop->remaining=count;
            std::cout<<"PAIR "<<count<<std::endl;
            continue;
        }
        if (state_test && cmd=="L" && end(in)) {
            std::cout<<"L "<<(loop?loop->mode:"base")<<' '<<(loop?loop->rows:0)<<' '<<(loop?loop->bridges:0)<<std::endl;
            continue;
        }
        if (state_test && cmd=="LC" && prompt_ready && pending.empty()) {
            int id[4];
            for(int& t:id) if(!number(in,t) || t<0 || t>=vocab) throw std::runtime_error("invalid choice");
            if(!end(in)) throw std::runtime_error("invalid choice count");
            if(session.device_winner>=0) session.materialize();
            std::cout<<"LC";
            for(int t:id) std::cout<<' '<<session.scores[t];
            std::cout<<std::endl;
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
                if (session.split) session.split->anticipate=temp==1 && p==1 && !k && !min_p;
                int id=sharp.sample(session,temp,p,k,seed,min_p);
                // Reply before decoding: the client handles the token while
                // the GPUs advance (every sampled token is decoded, as before;
                // the next command is read once decode returns).
                if(session.head_pairs) {
                    int top=session.device_winner;
                    if(top<0) top=int(std::max_element(session.scores.begin(),session.scores.end())-session.scores.begin());
                    session.head_pairs->confirm(int(session.tokens.size()),session.ctx,session.tokens.back(),
                                                session.tentative,id,top,sampling_detail::uniform(seed),session.previous);
                }
                session.observe(id);
                std::cout<<"T "<<id;
                if (report) std::cout<<" "<<(session.draft->attempts-attempts)<<" "<<(session.draft->accepted-accepted);
                std::cout<<std::endl;
                session.decode(id,topk_detail::supported(temp,p,k,min_p),
                               hints ? sampling_detail::uniform(b) : -1,
                               hints ? sampling_detail::uniform(c) : -1);
                if (id==session.args_id && !std::exchange(args_saved,true)) session.save();
                continue;
            }
        }
        std::cout<<"ERR invalid command or context"<<std::endl;
    }
}
} // namespace nemo
