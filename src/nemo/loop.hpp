#pragma once
// Research-only second visit of the H5 block-12 experts, selected once per
// process by NEMO_LOOP on profile t2. No HIP here: tests/nemo_loop.cpp
// compiles the same gate and the same accounting on the host.
//
// The experts of a block read the residual from before its mixer. In the post
// modes the second visit reads the residual the first one produced (GDP,
// shared FFN, route and steering included), so it sees this block's own output.
// Fixed is not a post mode: it is shipped T2 with the primary's route held.
// Exit is not a post mode either: it splits T2's own correction (see Exit).
// GDP, retain and shared FFN never repeat, and no mode adds committed state.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
#ifdef __HIPCC__
#define NEMO_LOOP_FN __host__ __device__
#else
#define NEMO_LOOP_FN
#endif

namespace nemo::loop {
// Shadow:  computes and records Replay, writes nothing. Must equal T1.
// Replay:  keeps the first visit's expert IDs and weights, new input only.
// Reroute: the same input and gate, but routes again.
// Fixed:   T2's extra steering step, expansion, write and gain .5, evaluated on
//          the primary's expert IDs and weights. T1->Fixed changes only the
//          expert input; Fixed->T2 releases the assignment and the mixture.
// Exit:    both parts of T2's correction, each through its own trainable gate.
// Memory:  Fixed with another input direction and nothing else: this token's
//          own GDP readout instead of the effort vector, turned by no more than
//          the effort step would have turned the same input (see turn).
// Settle:  no new arithmetic. Shipped T2 until the model has written something
//          substantial for the current user message, exact T1 after (see Phase).
enum class Mode { Off, Shadow, Replay, Reroute, Fixed, Exit, Memory, Settle };
inline const char* label(Mode mode) {
    switch(mode) {
        case Mode::Shadow: return "shadow";
        case Mode::Replay: return "replay";
        case Mode::Reroute: return "reroute";
        case Mode::Fixed: return "fixed";
        case Mode::Exit: return "exit";
        case Mode::Memory: return "memory";
        case Mode::Settle: return "settle";
        default: return "off";
    }
}
inline Mode read(const char* value) {
    if(!value) return Mode::Off;
    for(Mode mode:{Mode::Shadow,Mode::Replay,Mode::Reroute,Mode::Fixed,Mode::Exit,Mode::Memory,Mode::Settle})
        if(std::string_view(value)==label(mode)) return mode;
    throw std::runtime_error("invalid NEMO_LOOP");
}

// Post modes only: rel = |second-first|/|first| over the normalized 768-wide
// expert mix. The applied correction has relative size min(gain*(rel-quiet), limit):
// exactly one pass below quiet, damped above it, bounded for large moves.
// quiet is a margin over the 8-bit activation encoding of the latent input.
constexpr float gain=.5f, quiet=.02f, limit=.10f;
NEMO_LOOP_FN inline float dose(float rel) {
    if(!(rel>quiet)) return 0.f; // also NaN
    const float d=gain*(rel-quiet);
    if(d>limit) return limit;
    return d;
}
// Same phase as ramp_input: untouched through age 64, full from age 192.
constexpr int hold=64;
NEMO_LOOP_FN inline float ramp(int age) {
    if(age<=hold) return 0.f;
    const float x=(age-hold)*(1.f/128);
    return x<1.f ? x : 1.f;
}

// What the stages carry from one ID to the next: a fold over the committed IDs,
// so a draft, a cold prefill and a reused prefix all reach the same value. Only
// control IDs and the length between them count, never the text.
// settled: since the last user message, some single tool call had at least
// artifact argument IDs. Nothing inside THINK counts, so it cannot change within
// one thought. It says that something was written, not that it is correct, and
// it neither ends nor shortens a thought. A subagent or a compacted context has
// its own user message and starts unsettled.
constexpr int artifact=512;
struct Phase { int age=0, run=-1; bool settled=false; }; // run: argument IDs so far, or -1
template<class Ids>
Phase advance(const Ids& ids,Phase p,int id) {
    p.age=ids.age(p.age,id);
    if(p.age) p.run=-1; // a control ID sampled inside a thought means nothing
    else if(id==ids.user) { p.run=-1; p.settled=false; }
    else if(id==ids.args) p.run=0;
    else if(id==ids.tools || id==2) p.run=-1; // EOS, as in ThinkTokens
    else if(p.run>=0 && ++p.run==artifact) { p.run=-1; p.settled=true; }
    return p;
}

// Written on the device for each row processed. A rejected draft is
// overwritten by its replacement. Rows outside late THINK are cleared.
// Fixed has no gate: rel = |probe-primary|/|primary| over the expanded
// 3072-wide route, dose = rel/2 is what is applied, without a ramp factor (the
// ramp is in the input step), flags = 0. D11 reported the applied response, so
// compare it with dose; rel is twice that. Do not compare these ratios with
// those of the post modes, which are measured before the expansion.
// Settle: rel and dose as in Fixed but for shipped T2's rerouted probe, both
// zero and capped set on the rows that ran as T1.
// Exit: rel and switched describe T2's whole ungated response, also expanded;
// dose = |written correction|/|primary|; capped = a gain at its bound.
// Memory: rel and dose exactly as in Fixed; capped = the readout was shortened
// to the effort step's angle, otherwise it entered at its own size.
struct Visit { int age, flags; float rel, dose; };
constexpr int capped=1, switched=2;
static_assert(sizeof(Visit)==16);

// Memory's expert input. p is what the experts read in the first visit, m the
// step the GDP write adds to it, s the effort step. Clamp the orthogonal
// displacement to |s_perp| AND the angle to angle(p,p+s) before RMS gain.
// A positive parallel effort step narrows that angle by stretching the base.
// s carries the ramp, so there is no step at all through age 64.
struct Turn { float share, along, norm; }; // x = p + share*(m - along*p), norm = |x|^2
NEMO_LOOP_FN inline Turn turn(float pp,float mm,float pm,float ss,float ps) {
    if(!(pp>0.f)) return {0.f,0.f,0.f};
    const float step=mm-pm*pm/pp, room=ss-ps*ps/pp;
    if(!(step>0.f) || !(room>0.f)) return {0.f,0.f,pp};
    const float stretch=ps>0.f ? pp/(pp+ps) : 1.f;
    const float bound=room*stretch*stretch;
    const float share=step<=bound ? 1.f : sqrtf(bound/step);
    return {share,pm/pp,pp+share*share*step};
}

// Conditional exit. With A the primary route, H the probe on A's expert IDs and
// weights and B the freshly routed probe, all at T2's own inputs, write
//   held*(H-A) + route*(B-H),   each gain = .5*clip(w . (1,f,d,f*d), -1, 1).
// f, familiar: the share of this token's GDP value energy that block 12's
//    memory already predicted before the token was written. Zero on new ground.
// d, decisive: selection margin of the probe's router against how far the extra
//    step moved the scores. Zero at a tie, so the route part closes exactly
//    where the expert set jumps instead of writing the jump at full gain.
// Both are row-local to block 12, hence equal in prefill, decode and drafts.
// w is signed and piecewise linear in the write, with zero in the interior.
struct Exit { float held[4]={}, route[4]={}; };
struct Signal {
    float familiar, decisive, held, route;
    float activation2=0, routing2=0; // same row: |H-A|²/|A|² and |B-H|²/|A|²
};
static_assert(sizeof(Exit)==32 && sizeof(Signal)==24);
NEMO_LOOP_FN inline float familiar(float miss,float total) {
    const float x=1.f-miss/total;
    if(!(x>0.f)) return 0.f; // also an empty total
    return x;
}
NEMO_LOOP_FN inline float decisive(float margin,float move) {
    const float x=margin/(margin+move);
    if(!(margin>0.f) || !(x>0.f)) return 0.f;
    return x;
}
NEMO_LOOP_FN inline float opening(const float* w,float f,float d) {
    const float x=w[0]+w[1]*f+w[2]*d+w[3]*(f*d);
    if(x>=1.f) return gain;
    if(x<=-1.f) return -gain;
    if(!(x==x)) return 0.f;
    return gain*x;
}
// Equal gains must give T2's own expression, bit for bit, and a closed route
// gate Fixed's; the split form would round differently.
NEMO_LOOP_FN inline float correction(float a,float h,float b,float held,float route) {
    if(held==route) return held==0.f ? 0.f : held*(b-a);
    if(route==0.f) return held*(h-a);
    return held*(h-a)+route*(b-h);
}
// NEMO_LOOP_EXIT=zero|live|h1,hf,hd,hfd,r1,rf,rd,rfd. Required by exit and
// rejected elsewhere. The READY line echoes it, so its length is bounded.
constexpr size_t spec_limit=80;
inline Exit read_exit(Mode mode,const char* value) {
    if((mode==Mode::Exit)!=(value!=nullptr)) throw std::runtime_error("NEMO_LOOP_EXIT belongs to NEMO_LOOP=exit");
    Exit out;
    if(!value || std::string_view(value)=="zero") return out;
    if(std::string_view(value)=="live") {
        out.held[1]=1;  // activation in proportion to familiarity
        out.route[3]=1; // routing only if the new assignment is also decisive
        return out;
    }
    const char *at=value, *end=value+std::strlen(value);
    if(size_t(end-at)>spec_limit) throw std::runtime_error("invalid NEMO_LOOP_EXIT");
    for(int i=0;i<8;++i) {
        float& w=i<4 ? out.held[i] : out.route[i-4];
        const auto [next,error]=std::from_chars(at,end,w);
        if(error!=std::errc{} || !std::isfinite(w) || (i<7 ? next==end || *next!=',' : next!=end))
            throw std::runtime_error("invalid NEMO_LOOP_EXIT");
        if(i<7) at=next+1;
    }
    return out;
}

// D/J recipe. Shadow deliberately claims to be T1, which D then verifies. So do
// the three corners of Exit that must reproduce T1, Fixed and T2.
inline std::string recipe(Mode mode,const Exit& exit={}) {
    if(mode==Mode::Exit) {
        auto constant=[](const float* w,float x) { return w[0]==x && w[1]==0 && w[2]==0 && w[3]==0; };
        if(constant(exit.held,0) && constant(exit.route,0)) return recipe(Mode::Shadow);
        if(constant(exit.held,1) && constant(exit.route,0)) return recipe(Mode::Fixed);
        if(constant(exit.held,1) && constant(exit.route,1)) return "12:12:2:1:0.5:steer:-1";
        std::string out="12:12:2:exit1";
        for(int i=0;i<8;++i) {
            unsigned bits;
            const float w=(i<4 ? exit.held[i] : exit.route[i-4])+0.f; // -0 acts as 0
            std::memcpy(&bits,&w,sizeof(bits));
            char hex[10];
            std::snprintf(hex,sizeof(hex),":%08x",bits);
            out+=hex;
        }
        return out+":steer:-1";
    }
    if(mode==Mode::Shadow) return "12:12:1:0:0:steer:-1";
    if(mode==Mode::Fixed) return "12:12:2:1:0.5:held1:steer:-1";
    if(mode==Mode::Memory) return "12:12:2:1:0.5:held1:memory1:steer:-1";
    if(mode==Mode::Settle) return "12:12:2:1:0.5:settle1:"+std::to_string(artifact)+":steer:-1";
    std::ostringstream out;
    out<<"12:12:2:post-"<<label(mode)<<"1:"<<gain<<':'<<quiet<<':'<<limit<<":steer:-1";
    return out.str();
}

// Committed rows computed since the last P/K; no IDs or text. Ratios in ppm.
struct Summary {
    long rows=0, output=0;               // late THINK rows; those sampled, not prompt
    long open=0, capped=0, switched=0;   // nonzero gate; at limit; expert set changed
    long mismatched=0;                   // device age != age from the committed IDs
    long rel_p50=0, rel_p90=0, dose=0;   // rel quantiles, mean dose (zero rows included)
    long switch_energy=0;                // share of sum(rel^2) on switched rows
};
template<class Ids>
Summary summarize(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused,int prompt) {
    if(reused<0 || reused>prompt || size_t(prompt)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    Summary out;
    std::vector<float> rel;
    double dose=0, all=0, moved=0;
    int age=0;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        if(i<reused) continue;
        const Visit& v=visits[i-reused];
        const int expected=age>hold ? age : 0;
        if(v.age!=expected || !std::isfinite(v.rel) || !std::isfinite(v.dose)) { ++out.mismatched; continue; }
        if(!expected) continue;
        ++out.rows;
        out.output+=i>=prompt;
        out.open+=v.dose>0;
        out.capped+=bool(v.flags&capped);
        out.switched+=bool(v.flags&switched);
        rel.push_back(v.rel);
        dose+=v.dose;
        const double e=double(v.rel)*v.rel;
        all+=e;
        if(v.flags&switched) moved+=e;
    }
    if(rel.empty()) return out;
    std::sort(rel.begin(),rel.end());
    auto ppm=[](double x) { return long(x*1e6+.5); };
    out.rel_p50=ppm(rel[(rel.size()-1)/2]);
    out.rel_p90=ppm(rel[(rel.size()-1)*9/10]);
    out.dose=ppm(dose/rel.size());
    out.switch_energy=all>0 ? ppm(moved/all) : 0;
    return out;
}

// Settle only: late THINK rows that ran in the other phase than the committed
// IDs imply. Added to mismatched.
template<class Ids>
long misplaced(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused) {
    if(reused<0 || size_t(reused)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    long out=0;
    Phase p;
    for(int i=0;i<int(tokens.size());++i) {
        p=advance(ids,p,tokens[i]);
        if(i>=reused && p.age>hold) out+=bool(visits[i-reused].flags&capped)!=p.settled;
    }
    return out;
}

// Exit only, ppm. Quantiles cover the rows summarize accepted. head and tail are
// mean familiarity over the first and second half of the sampled ones: equal
// means alone do not rule out token-level variation.
struct ExitSummary {
    long familiar_p10=0, familiar_p50=0, familiar_p90=0, familiar_head=0, familiar_tail=0;
    long decisive_p10=0, decisive_p50=0;
    long activation_rms=0, routing_rms=0, total_rms=0;
    long held=0, route=0;                // mean absolute gain, at most gain
};
inline ExitSummary summarize_exit(const std::vector<Visit>& visits,const std::vector<Signal>& signals,int reused,int prompt) {
    if(visits.size()!=signals.size()) throw std::runtime_error("invalid loop range");
    ExitSummary out;
    std::vector<float> f, d, sampled;
    double held=0, route=0, activation=0, routing=0, total=0;
    for(size_t i=0;i<visits.size();++i) {
        const Signal& s=signals[i];
        if(!visits[i].age || !std::isfinite(visits[i].rel) || !std::isfinite(visits[i].dose)) continue;
        if(!std::isfinite(s.familiar) || !std::isfinite(s.decisive) || !std::isfinite(s.held) ||
           !std::isfinite(s.route) || !std::isfinite(s.activation2) || !std::isfinite(s.routing2))
            throw std::runtime_error("invalid loop signal");
        activation+=s.activation2; routing+=s.routing2;
        total+=double(visits[i].rel)*visits[i].rel;
        f.push_back(s.familiar); d.push_back(s.decisive);
        if(reused+int(i)>=prompt) sampled.push_back(s.familiar);
        held+=std::fabs(s.held); route+=std::fabs(s.route);
    }
    if(f.empty()) return out;
    auto ppm=[](double x) { return long(x*1e6+.5); };
    auto mean=[&](size_t from,size_t to) {
        double sum=0;
        for(size_t i=from;i<to;++i) sum+=sampled[i];
        return to>from ? ppm(sum/(to-from)) : 0;
    };
    out.familiar_head=mean(0,sampled.size()/2);
    out.familiar_tail=mean(sampled.size()/2,sampled.size());
    std::sort(f.begin(),f.end());
    std::sort(d.begin(),d.end());
    const size_t last=f.size()-1;
    out.familiar_p10=ppm(f[last/10]); out.familiar_p50=ppm(f[last/2]); out.familiar_p90=ppm(f[last*9/10]);
    out.decisive_p10=ppm(d[last/10]); out.decisive_p50=ppm(d[last/2]);
    out.activation_rms=ppm(std::sqrt(activation/f.size()));
    out.routing_rms=ppm(std::sqrt(routing/f.size()));
    out.total_rms=ppm(std::sqrt(total/f.size()));
    out.held=ppm(held/f.size()); out.route=ppm(route/f.size());
    return out;
}
} // namespace nemo::loop
