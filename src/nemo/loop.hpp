#pragma once
// Research-only second visit of the H5 block-12 experts, selected once per
// process by NEMO_LOOP on profile t2. No HIP here: tests/nemo_loop.cpp
// compiles the same gate and the same accounting on the host.
//
// The experts of a block read the residual from before its mixer. In the post
// modes the second visit reads the residual the first one produced (GDP,
// shared FFN, route and steering included), so it sees this block's own output.
// Fixed is not a post mode: it is shipped T2 with the primary's route held.
// GDP, retain and shared FFN never repeat, and no mode adds committed state.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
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
enum class Mode { Off, Shadow, Replay, Reroute, Fixed };
inline const char* label(Mode mode) {
    switch(mode) {
        case Mode::Shadow: return "shadow";
        case Mode::Replay: return "replay";
        case Mode::Reroute: return "reroute";
        case Mode::Fixed: return "fixed";
        default: return "off";
    }
}
inline Mode read(const char* value) {
    if(!value) return Mode::Off;
    for(Mode mode:{Mode::Shadow,Mode::Replay,Mode::Reroute,Mode::Fixed})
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

// Written on the device for each row processed. A rejected draft is
// overwritten by its replacement. Rows outside late THINK are cleared.
// Fixed has no gate: rel = |probe-primary|/|primary| over the expanded
// 3072-wide route (D11's relative response), dose = rel/2 without a ramp factor
// (the ramp is in the input step), flags = 0. Do not compare its ratios with
// those of the post modes, which are measured before the expansion.
struct Visit { int age, flags; float rel, dose; };
constexpr int capped=1, switched=2;
static_assert(sizeof(Visit)==16);

// D/J recipe. Shadow deliberately claims to be T1, which D then verifies.
inline std::string recipe(Mode mode) {
    if(mode==Mode::Shadow) return "12:12:1:0:0:steer:-1";
    if(mode==Mode::Fixed) return "12:12:2:1:0.5:held1:steer:-1";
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
} // namespace nemo::loop
