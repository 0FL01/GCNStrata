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
#include "steering.hpp"
#include "sharpen.hpp"
void serve(Session& session) {
    RamCache ram(session);
    enable_steering(session,ram);
    d12::Sharpen sharp;
    if(auto verify=std::getenv("NEMO_D12_VERIFY")) {
        if(!session.plan || std::string(verify)!="1") throw std::runtime_error("invalid D12 verify mode");
        sharp.verify=true;
    }
    std::cout<<"READY"<<std::endl;
    std::string line;
    Tokens pending;
    bool prompt_ready=false, after_reset=false;
    bool args_saved=false; // one argument checkpoint per reply
    int reused=0, cold_edge_row=-1;
    double replay_ms=0;
    uint64_t attempts=0, accepted=0;
    const bool report=session.draft && std::getenv("NEMO_DRAFT_STATS");
    CommandInput input(STDIN_FILENO);
    while (input.line(line,[&]{ram.maintain();})) {
        std::istringstream in(line); std::string cmd; in>>cmd;
        if (cmd=="Q" && end(in)) break;
        const bool can_select=std::exchange(after_reset,false);
        int row=std::exchange(cold_edge_row,-1);
        if(session.plan && (cmd=="P" || cmd=="K" || cmd=="X" || cmd=="R" || cmd=="N" || cmd=="V"))
            sharp.set(session,-1);
        if(session.plan && sharp.verify && cmd=="YC" && end(in)) {
            std::ostringstream result; result.precision(17);
            result<<"YC "<<sharp.gpu_checks<<' '<<sharp.host_checks<<' '<<sharp.max_error;
            std::cout<<result.str()<<std::endl; continue;
        }
        if(session.plan && (cmd=="Y" || cmd=="Y?")) {
            if(!prompt_ready || !pending.empty()) throw std::runtime_error("D12 Y requires completed prompt");
            if(cmd=="Y") {
                double omega;
                if(!number(in,omega) || !end(in) || !std::isfinite(omega) || (omega<0 && omega!=-1))
                    throw std::runtime_error("invalid D12 omega");
                sharp.set(session,omega);
                std::cout<<"OK "<<session.tokens.size()<<std::endl;
            } else {
                if(!end(in) || sharp.margin<0) throw std::runtime_error("missing D12 sample");
                std::ostringstream result; result.precision(17);
                result<<"Y "<<sharp.margin<<' '<<sharp.effective;
                std::cout<<result.str()<<std::endl;
            }
            continue;
        }
        if(session.plan && (cmd=="U" || cmd=="W" || cmd=="A" || cmd=="G")) {
            if(!pending.empty()) throw std::runtime_error("D12 command during prefill");
            steering_command(session,input,cmd,in);
            continue;
        }
        // Only D12 can change the graph with RAM enabled. R must have
        // removed every parked branch and active rewind point first.
        if(cmd=="L" && session.plan && (!state_test || !can_select || !session.tokens.empty() ||
           !session.snapshots.empty() || !pending.empty() || prompt_ready || !session.plan->plain() ||
           session.plan->capture>=0 || !session.stages[0]->visual.rows.empty() || ram.completed ||
           ram.used || !ram.entries.empty() || !ram.radix.roots.empty()))
            throw std::runtime_error("D12 L requires immediate R and empty session");
        if(state_test && cmd=="L" && (!ram.limit || session.plan) && session.tokens.empty() && pending.empty() && !prompt_ready) {
            std::string recipe;
            if(!(in>>recipe) || !end(in)) throw std::runtime_error("bad loop recipe");
            if(session.plan && !d12::recipe_allowed(recipe))
                throw std::runtime_error("D12 requires R then L with off or exact T1/T2 recipe");
            session.configure(recipe);
            if(session.plan && session.committed().words()!=ram.words)
                throw std::runtime_error("D12 changed RAM checkpoint layout");
            session.rewind(0);
            if(session.draft_head) session.draft_head->foreign=DraftHead::window;
            std::cout<<"OK 0"<<std::endl;
            continue;
        }
        // Only the last row of one small, fresh cold P is valid. Invalidate
        // on every command: decode, restore and rewind reuse edge slots.
        const bool direct_prompt=cmd=="P";
        if(state_test && cmd=="E" && end(in) && row>=0 && prompt_ready && pending.empty()) {
            auto edge=session.pinned+row*wide;
            std::ostringstream result; result.precision(9);
            for(int i=0;i<wide;++i) result<<(i?" ":"")<<edge[i];
            std::cout<<result.str()<<std::endl;
            continue;
        }
        if(state_test && cmd=="Z" && prompt_ready && pending.empty()) {
            int ids[4];
            for(int& id:ids) if(!number(in,id) || id<0 || id>=vocab) throw std::runtime_error("invalid score index");
            if(!end(in)) throw std::runtime_error("too many score indices");
            if(session.device_winner>=0) session.materialize();
            std::ostringstream result; result.precision(9);
            for(int i=0;i<4;i++) result<<(i?" ":"")<<session.scores[ids[i]];
            std::cout<<result.str()<<std::endl;
            continue;
        }
        if (cmd=="M" && end(in) && prompt_ready && ram.limit) {
            const size_t prompt=session.plan ? size_t(ram.completed) : session.tokens.size();
            std::cout<<"RAM "<<ram.source<<' '<<ram.lcp<<' '<<reused<<' '<<prompt-reused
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
        // V count LF, then count little-endian (int32 position, float32[3072]) records.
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
        if (state_test && !session.plan && (cmd=="SW" || cmd=="SL") && pending.empty()) {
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
            after_reset=true;
            ram.clear(); ram.completed=0; ram.transition_ms=0;
            pending.clear();
            prompt_ready=false;
            args_saved=false;
            session.rewind(0);
            if(session.plan) session.plan->truncate(0);
            if (session.draft) session.draft->reset_policy();
            std::cout<<"OK"<<std::endl;
            continue;
        }
        if (cmd=="X" && end(in)) {
            session.discard();
            if(session.plan) session.plan->truncate(int(session.tokens.size()));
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
                if(state_test && direct_prompt && !reused && !ram.limit && session.recipe=="off" &&
                   pending.size()<=size_t(std::min(256,session.chunk))) cold_edge_row=int(pending.size())-1;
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
                int id=sharp.sample(session,temp,p,k,seed,min_p);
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
