#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include "sampling.hpp"

inline constexpr char nemo_axis_key[]="NEMO_D19_AXIS", nemo_axis_bad[]="invalid NEMO_D19_AXIS";

// NEMO_D19_AXIS, default 0. Proposals only, masked Helix only.
//   1: rank a ballot by the token which the target would DRAW, not by the
//      token it finds most likely. Needs the uniforms of the next positions.
//   2: the same work and counters, but keep the argmax proposals (control).
//
// At T=1 a miss need not be a wrong distribution: the target also draws rank
// two or lower of its own. That draw is a function of its logits and one
// uniform, and the client already owns the next uniforms (forecast_draws does
// this for unfiltered draws). A .005 draw walks the ranks: u<p1 IS rank one.
//
// The CDF of the draft must not be inverted as if it were the target's (D7 R8
// lost acceptance that way). Take the draft logits as noisy target logits and
// vote: perturb, apply the .005 rule at the real u, count the winners. One
// table of private noise, no learned state, nothing from the request RNG.
namespace nemo::axis {
inline int mode() {
    static const int value=[] {
        const char* p=std::getenv(nemo_axis_key);
        if (!p || !*p) return 0;
        const int v=int(*p)-48; // ASCII digit
        if (p[1] || v<0 || v>2) throw std::runtime_error(nemo_axis_bad);
        return v;
    }();
    return value;
}
inline constexpr double min_p=.005;
inline constexpr int most=4;       // future seeds which one draw may carry
inline constexpr int voters=128, ranks=12;
// Assumed error of one draft logit, in nats: after a real hidden row, and
// after a chained estimate. Guesses, not fits. They mostly set how sharp a
// verdict is; between two tokens the crossover in u does not depend on them.
inline constexpr float noise_fresh=1.2f, noise_chained=1.6f;

// Uniforms of positions [first,first+count).
struct Draws {
    int first=0, count=0;
    std::array<double,most> u{};
    void add(uint64_t seed) { u.at(count)=sampling_detail::uniform(seed); ++count; }
    double at(int pos) const { return pos>=first && pos<first+count ? u[pos-first] : -1.; }
};

// first/second/gap: the vote. plain/rival/margin: what argmax would offer.
struct Ballot {
    int plain=-1, rival=-1, first=-1, second=-1;
    float margin=0, gap=0;
    bool known=false, fresh=false;
    int pick(int& runner,float& lead) const {
        const bool vote=mode()!=2;
        runner=vote ? second : rival;
        lead=vote ? gap : margin;
        return vote ? first : plain;
    }
};

struct Noise {
    float gain[2][voters][ranks]; // exp(error), chained then fresh
    Noise() {
        std::mt19937_64 rng(0xa1157);
        auto unit=[&]{ return (double(rng()>>11)+.5)*0x1p-53; };
        for (int v=0;v<voters;v+=2) for (int i=0;i<ranks;++i) {
            const double a=unit(), b=unit();
            const double z=std::sqrt(-2*std::log(a))*std::cos(6.283185307179586*b);
            for (int f=0;f<2;++f) { // antithetic pairs
                const double s=(f ? noise_fresh : noise_chained)*z;
                gain[f][v][i]=float(std::exp(s));
                gain[f][v+1][i]=float(std::exp(-s));
            }
        }
    }
};

// Survivors of the floor from the best Keep of every tile. A crowded tile may
// hide one: harmless here. Negative: a special tile, use the plain reduction.
template<int Keep,class Best>
int roster(const Best* in,int entries,const int* ids,Best* items) {
    float peak=-__builtin_inff();
    for (int i=0;i<entries;i+=Keep) {
        if (in[i].id<0) return -1;
        peak=std::max(peak,in[i].score);
    }
    const double floor=std::log(min_p);
    int n=0;
    for (int i=0;i<entries;i+=Keep)
        for (int j=i;j<i+Keep && double(in[j].score)-peak>=floor;++j) {
            Best x=in[j];
            x.id=ids[x.id];
            items[n++]=x;
        }
    return n;
}

// items: n>0 survivors in any order; reordered. u in [0,1).
template<class Best>
Ballot elect(Best* items,int n,double u,bool fresh) {
    static const Noise noise;
    const int m=std::min(n,ranks);
    std::partial_sort(items,items+m,items+n,[](const Best& a,const Best& b) {
        return a.score!=b.score ? a.score>b.score : a.id<b.id;
    });
    Ballot r;
    r.known=true;
    r.fresh=fresh;
    r.plain=items[0].id;
    r.margin=__builtin_inff();
    if (m>1) { r.rival=items[1].id; r.margin=items[0].score-items[1].score; }
    double w[ranks]={}, tail=0;
    for (int i=0;i<n;++i) {
        const double x=std::exp(double(items[i].score)-items[0].score);
        if (i<m) w[i]=x;
        else tail+=x;
    }
    int votes[ranks]={};
    for (int v=0;v<voters;++v) {
        const float* gain=noise.gain[int(fresh)][v];
        double x[ranks]={}, peak=0, mass=tail;
        for (int i=0;i<m;++i) { x[i]=w[i]*gain[i]; peak=std::max(peak,x[i]); }
        for (int i=0;i<m;++i) {
            if (x[i]<min_p*peak) x[i]=0;
            mass+=x[i];
        }
        const double target=u*mass;
        double prefix=0;
        for (int k=0;k<m;++k) {
            const int i=int(std::max_element(x,x+m)-x);
            if (!(x[i]>0)) break;
            prefix+=x[i];
            if (prefix>target) { ++votes[i]; break; }
            x[i]=0;
        }
        // No vote: this voter drew from the tail, which names no candidate.
    }
    // Equal votes go to the better draft rank.
    const int a=int(std::max_element(votes,votes+m)-votes);
    int b=-1;
    for (int i=0;i<m;++i) if (i!=a && votes[i] && (b<0 || votes[i]>votes[b])) b=i;
    r.first=items[a].id;
    if (b>=0) r.second=items[b].id;
    // On the scale of a logit gap, for the thresholds which Helix already has:
    // below 1 contested, from 4 no alternate.
    r.gap=float(std::log((votes[a]+.5)/((b<0 ? 0 : votes[b])+.5)));
    return r;
}

// Verdicts of offered ballots against the drawn token. Paired on one
// trajectory: both proposals see the same prefix and the same draw.
struct Tally {
    long n=0, switched=0, plain=0, plain2=0, vote=0, vote2=0;
    void add(const Ballot& b,int id) {
        ++n;
        switched+=b.first!=b.plain;
        plain+=b.plain==id; plain2+=b.rival==id;
        vote+=b.first==id; vote2+=b.second==id;
    }
};
} // namespace nemo::axis
// Per kind of ballot: how many met a draw, how often the vote and argmax
// differ, then the first and second choice of each which the draw confirmed.
inline constexpr char nemo_axis_fresh[]="axis fresh ballots=", nemo_axis_chained[]="axis chained ballots=";
inline constexpr char nemo_axis_switched[]=" switched=", nemo_axis_plain[]=" argmax=", nemo_axis_vote[]=" vote=";
