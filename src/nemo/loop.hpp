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
// GDP, retain and shared FFN never repeat. These modes add committed data to block
// 12's append-only cache, handled like a KV row: Steady two doubles per position,
// Reread, Ground and Renew one int. So do Adrift, with 24 bytes, Retrace, with 28, and
// Hindsight, with one float that is written behind block 21.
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
// Deep:    no new arithmetic. Every thought starts as exact T1; only one the
//          model keeps open past onset IDs continues as shipped T2.
// Steady:  no second visit at all. T1 with a dose that answers what the blocks
//          below it read, instead of the same shift for every token (see steady).
// Reread:  shipped T2, and on the rows T2 leaves alone (the start of a thought and
//          of the action after it) the attention of blocks 14 and 19 reads the
//          context a second time without private reasoning (see acting).
// Ready:   shipped T2 as the target, unchanged. The second computation is in the
//          sampler of THINK: see proposal.hpp. ReadyShadow records it only.
// Circuit: shipped T2, then blocks 14 to 18 run twice for every token. In THINK the
//          second pass adds what the first did not already write (see innovation).
// Ground:  shipped T2, and wherever an attention read of blocks 14 and 19 inside THINK
//          returns mostly THINK rows, a second read brings the rest of the context
//          back to half of it (see restored).
// Finish:  no new arithmetic. A thought is shipped T2 while the model searches and exact
//          T1 while it follows through on work it has attempted (see attend).
// Outset:  shipped T2, and until a request has its first substantial action, T2's full
//          response also on the first 64 IDs of thoughts about tool results (see begin).
// Adrift:  shipped T2, and T1's shift grows to as much as three times while a thought
//          goes over its own ground in no order (see order).
// Returns: Outset on the same rows' terms, but a turn that the client writes behind a tool
//          result neither ends that result nor starts a request (see returned).
// Renew: Ground's second read keeps the current thought and discounts earlier
//        thoughts only when preferred to both context share and the current one.
// Retrace: Adrift's shift and scale, but the start of a thought is compared with the
//          reasoning before it, so the reading need not wait for ID 2048 (see compared).
// Firm:    shipped T2 as the target, unchanged. Outside THINK an ID is drawn twice and the
//          more probable one stands: see firm.hpp.
// Broad:   shipped T2, and where a long thought opened on a large batch of tool results (see
//          ingest), blocks 14 and 19 attend to twice as many rows, as far as the model
//          itself gives weight to the added ones (see left_out).
// Asked:   shipped T2, and wherever the model writes, blocks 14 and 19 also attend to the rows
//          of the user's request that their selection left out (see petition).
// Hindsight: shipped T2, and a learned step on the residual that leaves block 21, for the turns
//          that a learned reading of their first rows takes for a detour (see proceed).
enum class Mode { Off, Shadow, Replay, Reroute, Fixed, Exit, Memory, Deep, Steady, Reread, Ready, ReadyShadow, Circuit,
                  Ground, Finish, Outset, Adrift, Returns, Renew, Retrace, Firm, Broad, Asked, Hindsight };
inline bool proposes(Mode mode) { return mode==Mode::Ready || mode==Mode::ReadyShadow; }
inline bool samples(Mode mode) { return proposes(mode) || mode==Mode::Firm; } // the stages run shipped T2
inline bool opens(Mode mode) { return mode==Mode::Outset || mode==Mode::Returns; } // one treatment, two folds
inline bool carries(Mode mode) { // folds Work
    return mode==Mode::Finish || mode==Mode::Broad || mode==Mode::Asked || mode==Mode::Hindsight || opens(mode);
}
inline const char* label(Mode mode) {
    switch(mode) {
        case Mode::Shadow: return "shadow";
        case Mode::Replay: return "replay";
        case Mode::Reroute: return "reroute";
        case Mode::Fixed: return "fixed";
        case Mode::Exit: return "exit";
        case Mode::Memory: return "memory";
        case Mode::Deep: return "deep";
        case Mode::Steady: return "steady";
        case Mode::Reread: return "reread";
        case Mode::Ready: return "ready";
        case Mode::ReadyShadow: return "ready-shadow";
        case Mode::Circuit: return "circuit";
        case Mode::Ground: return "ground";
        case Mode::Finish: return "finish";
        case Mode::Outset: return "outset";
        case Mode::Adrift: return "adrift";
        case Mode::Returns: return "outset-returns";
        case Mode::Renew: return "renew";
        case Mode::Retrace: return "retrace";
        case Mode::Firm: return "firm";
        case Mode::Broad: return "broad";
        case Mode::Asked: return "asked";
        case Mode::Hindsight: return "hindsight";
        default: return "off";
    }
}
inline Mode read(const char* value) {
    if(!value) return Mode::Off;
    for(Mode mode:{Mode::Shadow,Mode::Replay,Mode::Reroute,Mode::Fixed,Mode::Exit,Mode::Memory,Mode::Deep,Mode::Steady,
                    Mode::Reread,Mode::Ready,Mode::ReadyShadow,Mode::Circuit,Mode::Ground,Mode::Finish,
                    Mode::Outset,Mode::Adrift,Mode::Returns,Mode::Renew,Mode::Retrace,Mode::Firm,
                    Mode::Broad,Mode::Asked,Mode::Hindsight})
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
// 3072-wide route, dose = rel/2 is what is applied, without a ramp factor (the
// ramp is in the input step), flags = 0. D11 reported the applied response:
// compare it with dose, rel is twice that. Do not compare these ratios with
// those of the post modes, which are measured before the expansion.
// Deep: rel and dose likewise, but of shipped T2's rerouted probe. Late rows up
// to onset ran as T1: both zero, capped set. Finish: the same for late rows of a
// thought that follows through. Outset: likewise for late rows, never capped, and also
// for the opening rows it changes, see summarize_outset.
// Steady: dose is the applied multiple of T1's shift (before the ramp), rel its
// distance from 1; switched = more than T1, capped = at 0 or 2.
// Exit: rel and switched describe T2's whole ungated response, also expanded;
// dose = |written correction|/|primary|; capped = a gain at its bound. Under
// witness, capped = a changed expert set admitted at less than T2's gain.
// Memory: rel and dose exactly as in Fixed; capped = the readout was shortened
// to the effort step's angle, otherwise it entered at its own size.
// Reread records other rows, by signed age, see summarize_reread; Ground every THINK
// row, see summarize_ground.
// Circuit records every THINK row, from age 1: rel = |second step|/|first step| over
// the three lanes, dose = |written|/|first step|; switched = most of the second
// step's energy was new, capped = a lane was shortened to the first step's length.
struct Visit { int age, flags; float rel, dose; };
constexpr int capped=1, switched=2;
static_assert(sizeof(Visit)==16);

// Deep: age through which this thought uses T1. Length is observable, not
// proof of difficulty. No T2 row in this thought can cause the first switch;
// previous thoughts can still influence it via the committed prefix.
constexpr int onset=2048;
static_assert(onset>=hold);
inline bool shallow(int age) { return age>hold && age<=onset; }

// Finish. An action is what the model writes after a thought, or from a call without
// one, up to EOS. It is substantial from 512 IDs. One such action is often a first
// attempt that changes nothing. A second one, before the context has brought in reach
// IDs that the model did not write, means that work is under way: thoughts that open
// from there on are T1. Every further substantial action starts the reach anew; without
// one it runs out and thoughts are T2 again, so a later task that needs reading of its
// own is searched as the first one was. reach is below the least reading (22.6K IDs)
// seen before a first long thought.
// Only what the model did not write runs the clock: tool results, user text, a meter
// after every turn. THINK does not, however long, nor do small actions. So the choice
// is fixed while a thought is open and cannot depend on that thought's length. It does
// not know whether the work succeeded, nor what any ID says.
// Host only, a fold over committed IDs like the THINK age: nothing to save or restore.
constexpr int substantial=512, reach=16384;
constexpr int bulk=8192;                 // Broad, see ingest
// Asked: the rows of up to requests user blocks, latest first. slot numbers all of them.
constexpr int requests=8;
struct Asked {
    int from[requests]={}, count[requests]={}, n=0;
    NEMO_LOOP_FN int total() const {
        int sum=0;
        for(int i=0;i<n;++i) sum+=count[i];
        return sum;
    }
    NEMO_LOOP_FN int slot(int row) const { // -1: not one of them
        int before=0;
        for(int i=0;i<n;++i) {
            const int j=row-from[i];
            if(j>=0 && j<count[i]) return before+j;
            before+=count[i];
        }
        return -1;
    }
    NEMO_LOOP_FN int row(int slot) const { // -1: there are fewer
        for(int i=0;i<n;++i) {
            if(slot<count[i]) return from[i]+slot;
            slot-=count[i];
        }
        return -1;
    }
};
struct Work {
    int size=-1;                         // IDs of the action being written, -1 outside one
    int read=reach;                      // IDs brought in since the last substantial one
    bool through=false;
    bool seen=false, tried=false;        // Outset's, which uses only these and size
    bool own=false;                      // Returns, Broad, Asked: a thought or a call since the last EOS
    int inflow=0, since=bulk;            // Broad's, both up to bulk: IDs brought in since the
    bool exposed=false;                  // model's last turn, IDs since a batch; this thought
    int at=0;                            // Asked's: IDs folded so far; inside a request;
    bool asking=false;                   // the requests up to here
    Asked asks;
    int turn=0;                          // Hindsight's, see proceed
};
// age is id's own. An action that [THINK] interrupts before EOS does not count.
inline Work attend(Work w,int age,int id,int close,int tools) {
    if(age>0) w.size=-1;
    else if(id==close || (id==tools && w.size<0)) w.size=0;
    else if(w.size>=0 && id!=2) ++w.size;
    else if(w.size>=0) {
        if(w.size>=substantial) { w.through=w.read<reach; w.read=0; }
        w.size=-1;
    } else if(w.read<reach && ++w.read==reach) w.through=false;
    return w;
}

// Outset. T1 and T2 leave the first 64 IDs of every thought at stock MAX, so the text
// that says what the thought is going to do is written before either acts on that thought.
// Here those rows get what T2 gives an ID past age 192. From age 65 the thought is
// shipped T2 again, ramp included: a later difference can only come through the IDs and
// states of the opening.
// Only while the current request has no completed substantial action (Finish's 512 IDs),
// and only for thoughts that open after a tool result: before the first attempt the
// environment has not answered any work yet, and more thought cannot supply that. The
// first thought about a request keeps its MAX opening, and so does every thought after
// the attempt, whatever came of it. A user block without a tool result since the last
// EOS is a new request; one behind the results, such as a meter, is not.
// Nothing here changes inside a thought, so the choice is fixed by its opening ID.
inline Work begin(Work w,int age,int id,int close,int tools,int result,int user) {
    if(age>0) w.size=-1;
    else if(id==2) {
        w.tried|=w.size>=substantial;
        w.seen=false;
        w.size=-1;
    } else if(id==close || (id==tools && w.size<0)) w.size=0;
    else if(w.size>=0) ++w.size;
    else if(id==result) w.seen=true;
    else if(id==user && !w.seen) w.tried=false;
    return w;
}
inline bool outset(int age,const Work& w) { return age>0 && age<=hold && w.seen && !w.tried; }
constexpr int whole=hold+128; // added to an age: ramp_input is at 1 for every row

// Returns. A client may close every tool result with an assistant turn of its own, and
// put a user block behind that. For begin the EOS of that turn ends the result and the
// user block is then a new request, so that Outset hardly ever acts there.
// Here an assistant turn behind a result that has neither a thought nor a call is not the
// model's: its EOS changes nothing, whatever its length. The result stays in reach, so
// the user block after it is no new request either, and an attempt stays an attempt.
// Everything else is begin, on the same IDs without such a turn bit for bit.
// Only control IDs enter. So the model's own last answer counts as the client's if it
// neither thinks nor calls; the request after it is then taken for the same one.
inline Work returned(Work w,int age,int id,int close,int tools,int result,int user) {
    if(id==2 && w.seen && !w.own) return w; // size is -1: only a thought's end or a call starts it
    w.own=id!=2 && (w.own || age>0 || id==close || id==tools);
    return begin(w,age,id,close,tools,result,user);
}

// Broad. A batch is everything brought in since the model's own last turn, up to the end of
// a tool result, once that is bulk IDs: one large result or several smaller ones. As for
// Returns, a turn with neither a thought nor a call is the client's and ends nothing, and
// text without a result behind it, such as a meter or a request, is no batch.
// A thought is exposed if it opens before the context has grown by another bulk IDs since
// the batch, whoever wrote them. That is fixed by its opening ID. Its first onset IDs are
// shipped T2 all the same, so a short thought never differs; only where the model keeps an
// exposed thought open past them is a row widened. Nothing counts turns or knows a tool.
inline Work ingest(Work w,int age,int id,int close,int tools,int result) {
    if(age==1) w.exposed=w.since<bulk;
    if(w.since<bulk) ++w.since;
    if(id==2) {
        if(w.own) w.inflow=0;
        w.own=false;
        return w;
    }
    w.own=w.own || age>0 || id==close || id==tools;
    if(w.own) return w;
    if(w.inflow<bulk) ++w.inflow;
    if(id==result && w.inflow==bulk) w.since=0;
    return w;
}
inline bool widened(int age,const Work& w) { return age>onset && w.exposed; }

// Asked. To stop, a model has to compare what it has done with what it was asked. The request
// is a few hundred rows at the far end of the context, and each sparse read keeps 2048 rows of
// all there is: the longer the work, the more results and thoughts compete for them. A request
// that is not read cannot be seen to be fulfilled, and one more check is always plausible.
// Deciding rows that read THINK (Reread, Ground, Renew) or not enough (Broad) is another
// matter: neither looks at whether the request itself is there.
// So wherever the model writes, thought and action alike, take the rows of the request that
// the selection left out, attend to them with the same query, and make one softmax of the two
// reads as Broad does. The request gets the weight that attention itself gives it: nothing is
// preferred, no row is displaced, and a read that already holds the whole request, or gives
// the missing part no weight, keeps its bits. Nothing here favours stopping. While something
// asked for is still open, the same rows speak for going on.
//
// A request is a user block, [INST] to [/INST], with no tool result since the model's own last
// turn. A block behind results, such as a meter, is none; as for Returns, a turn with neither
// a thought nor a call is the client's and ends nothing. So after an answer without a thought,
// the next user block is missed if results came before that answer. Only control IDs enter.
// first and last are those of a user block.
inline Work petition(Work w,int age,int id,int close,int tools,int result,int first,int last) {
    const int at=w.at++;
    if(id==2) {
        if(w.own) w.seen=false;
        w.own=w.asking=false;
        return w;
    }
    w.own=w.own || age>0 || id==close || id==tools;
    if(w.own) return w; // the model's own rows: w.own is also what asks, see recalls
    if(id==result) w.seen=true;
    if(id==first && !w.seen) {
        for(int i=requests-1;i>0;--i) { w.asks.from[i]=w.asks.from[i-1]; w.asks.count[i]=w.asks.count[i-1]; }
        w.asks.from[0]=at;
        w.asks.count[0]=1;
        if(w.asks.n<requests) ++w.asks.n;
        w.asking=true;
    } else if(w.asking) {
        ++w.asks.count[0];
        w.asking=id!=last;
    }
    return w;
}

// Hindsight. The other modes guess from IDs, lengths or attention where work is wasted. Here the
// model's own finished sessions say it: a turn was a detour if everything the model wrote later
// is about as probable without it, results included (tools/nemo_bench/hindsight.py). A test that
// failed, a file that was read and used, or an edit are not: without them the later text is a
// surprise. That needs no outcome, project, tool name or text, and only sessions of this model.
//
// Two vectors and a number are fitted to such turns, on residuals that leave block 21:
//   read, bias  tells detours from needed turns by the mean of their first overture rows
//   write       mean residual of the direct continuation (the next turn that was needed, put in
//               the detour's place) minus that of the detour, at equal ages
// A turn runs as shipped T2 through its first overture rows. Their mean fixes one gate,
// clip(read.mean + bias, 0, 1), and gate*write is added to every later row of the turn through the
// choice of a tool. From the first [ARGS] on nothing is added, so arguments are written as before.
// The gate reads only rows it has not changed, cannot move within a turn, and no turn is ended by
// it: every ID is still sampled. With a file of zeros, or a closed gate, a row keeps T2's bits.
//
// turn counts the rows of the model's turn from the [THINK] that opens it, 0 outside one and -1
// from its first [ARGS] to EOS. A turn that opens without a thought is left alone: only later IDs
// could tell it from an assistant turn that the client writes.
constexpr int overture=32;
inline Work proceed(Work w,int id,int open,int args) {
    if(id==2) w.turn=0;
    else if(w.turn>0) w.turn=id==args ? -1 : w.turn+1;
    else if(!w.turn && id==open) w.turn=1;
    return w;
}
NEMO_LOOP_FN inline float admitted(float x) {
    if(!(x>0.f)) return 0.f; // also NaN
    return x<1.f ? x : 1.f;
}
// Rows pos..pos+n of one turn, from its row turn. values holds read.r for rows of the overture and is
// not looked at behind it. rows is a cache of one float per position: the running sum within the
// overture, from its last row on the gate. Strictly in order, like follow.
// The record: age = turn, on the last row of the overture switched and rel = the reading before
// the clip; dose = the gate from there on, capped = at 1.
NEMO_LOOP_FN inline void foresee(int turn,int pos,int n,const float* values,float bias,float* rows,Visit* visits) {
    float now=pos ? rows[pos-1] : 0.f;
    for(int i=0;i<n;++i) {
        const int k=turn+i;
        float level=0.f;
        if(k<=overture) {
            now=(k>1 ? now : 0.f)+values[i];
            if(k==overture) { level=now/overture+bias; now=admitted(level); }
        }
        rows[pos+i]=now;
        visits[pos+i]={k,(k==overture ? switched : 0)|(k>=overture && now>=1.f ? capped : 0),
                       level>0.f ? level : 0.f,k>=overture ? now : 0.f};
    }
}

// Steady. The effort vector s is low minus max effort, so x = r.s/|s|^2 is a
// calibrated reading of the residual r that enters block 12: one unit is the
// distance between the two efforts and also exactly T1's shift. T1 adds one unit
// to every token, wherever x already is. That cannot hold an effort level: a
// thought drifting towards max effort gets no more than one that never did.
// Close the loop. level is the mean x of the last hold IDs of this thought, usual
// the mean over every THINK ID of the context before this thought opened:
//   dose = 1 - clip(level - usual, -1, 1)
// Unit gain, because x is measured in shifts; the ends are no shift and T2's two.
// The sign is the stable one. Following the drift instead would amplify a runaway
// thought. x is read below the first steered block, so for given IDs it is the
// same in every profile, and the dose acts on it only through sampled tokens.
// The context supplies its own usual, child contexts too; until it holds that many
// earlier THINK IDs the dose is 1 and the arithmetic T1's.
// At 500K, subtracting two FP32 prefixes can invent an entire shift even
// when every reading is identical. Both fields are hashed; leave no padding.
struct Effort { double sum=0., count=0.; }; // over the THINK IDs up to a position
static_assert(sizeof(Effort)==2*sizeof(double));
NEMO_LOOP_FN inline float steady(Effort now,Effort recent,Effort before) {
    if(before.count<hold) return 1.f;
    const float drift=float((now.sum-recent.sum)/hold-before.sum/before.count);
    if(drift>=1.f) return 0.f;
    if(drift<=-1.f) return 2.f;
    return 1.f-drift;
}
// Rows pos..pos+n, all outside THINK (age 0) or at consecutive ages from age.
// values holds x on entry and the dose of late rows on return. Strictly in order,
// so that every partition into tiles rounds alike.
NEMO_LOOP_FN inline void follow(int age,int pos,int n,float* values,Effort* rows,Visit* visits) {
    Effort now;
    if(pos) now=rows[pos-1];
    for(int i=0;i<n;++i) {
        const int at=pos+i, a=age ? age+i : 0;
        if(a) { now.sum+=values[i]; now.count+=1.f; }
        rows[at]=now;
        if(a<=hold) continue;
        const float dose=steady(now,rows[at-hold],at>=a ? rows[at-a] : Effort{});
        values[i]=dose;
        visits[at]={a,(dose>1.f ? switched : 0)|(dose<=0.f || dose>=2.f ? capped : 0),fabsf(dose-1.f),dose};
    }
}
inline bool consecutive(int age,int next) { return next==(age ? age+1 : 0); }

// Adrift. While a thought gets somewhere, time has a direction in it: a stretch is most
// like the ones just before it. When it goes over the same ground, checking or
// restarting, the stretches most like the present one lie anywhere in the thought.
// The model's own router says what a stretch is like: the counts of the experts that
// block 12 picks for its 128 IDs, here from the residual before any steering. That is
// a function of the committed IDs alone, so a recorded thought reads the same in
// every profile, and the shift cannot act on its own reading except through text.
//
// Take the present stretch and the count earlier ones of the same thought, lag 1 being
// the last. With m the mean lag of the four most alike,
//   order = (m - 2.5) / ((count+1)/2 - 2.5)
// is 0 if they are the last four, about 1 if all orders are equally likely, and more if
// the thought is back at an old place. Only ranks enter, and the scale is that of
// chance for this very count: neither length nor the usual likeness of two stretches
// moves it. It does not know whether a thought is right, or whether going back pays.
//
// level is the mean of the last eight, each with at least eight earlier stretches, so
// nothing can happen through ID 2048. The shift is 1+amplify*opened(level) times T1's:
// exactly shipped T2 until half of chance, then up to three shifts at chance. T2's probe stays
// one shift beyond the primary input. Only complete stretches count, from the next ID on;
// the gate closes again as soon as the thought moves on.
constexpr int stretch=128, alike=4, earlier=8, recent=8;
constexpr float amplify=2.f;
struct Trail { unsigned short picks[10]; float order; }; // order: on the last ID of a stretch, else 0
static_assert(sizeof(Trail)==24);
// likeness[i] is that of stretch i, in order of time. Equals count as the later one.
NEMO_LOOP_FN inline float order(const float* likeness,int count) {
    if(count<earlier) return 0.f;
    float best[alike];
    int lag[alike];
    for(int k=0;k<alike;++k) { best[k]=-1.f; lag[k]=k+1; }
    for(int i=count-1;i>=0;--i) {
        if(!(likeness[i]>best[alike-1])) continue;
        int k=alike-1;
        for(;k>0 && likeness[i]>best[k-1];--k) { best[k]=best[k-1]; lag[k]=lag[k-1]; }
        best[k]=likeness[i];
        lag[k]=count-i;
    }
    int sum=0;
    for(int k=0;k<alike;++k) sum+=lag[k];
    return float(2*sum-alike*(alike+1))/float(alike*(count-alike));
}
// thought points at the row of its opening ID; complete is its number of whole stretches.
NEMO_LOOP_FN inline float level(const Trail* thought,int complete) {
    if(complete<earlier+recent) return -1.f; // no reading yet
    float sum=0.f;
    for(int i=complete-recent;i<complete;++i) sum+=thought[(i+1)*stretch-1].order;
    return sum/recent;
}
NEMO_LOOP_FN inline float opened(float level) {
    const float x=2.f*level-1.f;
    if(!(x>0.f)) return 0.f; // also NaN
    return x<1.f ? x : 1.f;
}
// First ID from age on that completes a stretch.
inline int completes(int age) { return (age+stretch-1)/stretch*stretch; }
// The shifts to add for a late row, 0 for shipped T2. Its record: rel = level, dose =
// opened, switched = there is a reading, capped = all of amplify.
NEMO_LOOP_FN inline float amplified(const Trail* thought,int age,Visit& visit) {
    const float x=level(thought,(age-1)/stretch), open=opened(x);
    visit={age,(x>=0.f ? switched : 0)|(open>=1.f ? capped : 0),x>0.f ? x : 0.f,open};
    return amplify*open;
}

// Retrace. Adrift forgets everything at [THINK]: eight stretches only to compare with and
// eight more to average, in every thought anew. But the context still holds the reasoning
// before it, and a thought that starts by going over that is no less adrift.
// So a stretch is compared with those of its own thought and, while these are fewer than
// reference, with as many of the last ones of earlier thoughts as are missing. The scale
// is again that of chance for the count actually compared. The level is the mean of the
// last orders of this thought, quorum to recent of them: a reading from ID 513 on if the
// context has eight earlier stretches, else as soon as there are.
// From the reference-th stretch on the orders are Adrift's, and from ID 3073 on the whole
// gate is, bit for bit on the same IDs. Only the start of a thought differs.
// Stretches start at the opening ID as there; what is left at the end of a thought counts
// for nothing. whole numbers the complete ones over all thoughts of the context, so a
// search in it finds any of them and the rows are all the state there is.
constexpr int reference=16, quorum=4;
struct Place { unsigned short picks[10]; float order; int whole; }; // order: -1 is no reading
static_assert(sizeof(Place)==28);
static_assert(reference>=earlier && quorum<=recent);
// total: complete stretches before the present one, own: those of its thought among them.
NEMO_LOOP_FN inline int compared(int total,int own) {
    const int want=own>reference ? own : reference;
    return total<want ? total : want;
}
// Row i of consecutive ones from age (0: outside THINK); before is that of the row ahead.
NEMO_LOOP_FN inline int wholes(int before,int age,int i) {
    return age>0 ? before+(age+i)/stretch-(age-1)/stretch : before;
}
// Last row of stretch k of the context, k < rows[last].whole.
NEMO_LOOP_FN inline int ends(const Place* rows,int last,int k) {
    int lo=0, hi=last;
    while(lo<hi) {
        const int mid=lo+(hi-lo)/2;
        if(rows[mid].whole>k) hi=mid;
        else lo=mid+1;
    }
    return lo;
}
NEMO_LOOP_FN inline float retraced(const float* likeness,int count) {
    return count<earlier ? -1.f : order(likeness,count);
}
NEMO_LOOP_FN inline float traced(const Place* thought,int complete) {
    int n=0;
    while(n<recent && n<complete && thought[(complete-n)*stretch-1].order>=0.f) ++n;
    if(n<quorum) return -1.f;
    float sum=0.f;
    for(int i=complete-n;i<complete;++i) sum+=thought[(i+1)*stretch-1].order;
    return sum/n;
}
// As amplified, records included.
NEMO_LOOP_FN inline float resumed(const Place* thought,int age,Visit& visit) {
    const float x=traced(thought,(age-1)/stretch), open=opened(x);
    visit={age,(x>=0.f ? switched : 0)|(open>=1.f ? capped : 0),x>0.f ? x : 0.f,open};
    return amplify*open;
}

// Reread. The other modes all act past the 64th ID of a thought, so a short thought
// and the action after it are stock MAX. Those are the rows that choose the next
// step. Attention has no positions and keeps 2048 rows per query, so there the
// user's request, the calls made and their results compete on content alone with
// every thought the context still holds. Ask the same query twice: once as shipped,
// once with THINK rows withheld before the selection, which lets rows in that the
// thoughts had crowded out. Attention output = the mean of both reads:
//   first + gain*(again-first)
// It is a mixture of stored values, never an extrapolation, and moves only as far
// as private rows had pulled the first read. The current thought is still in the
// first read and, with the older ones, in every GDP state.
//
// Signed age: THINK rows count up from 1. The ID that ends a thought is -1 and the
// rows after it count down to EOS. 0 everywhere else. For ages above 0 this is
// ThinkTokens::age, so T2 is unchanged. Only IDs enter, hence equal in prefill,
// decode, drafts and after any rewind.
inline int acting(int parent,int id,int open,int close,int tools) {
    if(id==open) return 1;
    if(!parent || id==2) return 0;
    if(parent<0) return parent-1;
    return id==close || id==tools ? -1 : parent+1;
}
constexpr int reads=2048; // rows one sparse attention query keeps
NEMO_LOOP_FN inline bool deciding(int age) { return age && age<=hold && age>=-hold; }
NEMO_LOOP_FN inline int row_age(int age,int i) { return age>0 ? age+i : age-i; } // deciding rows only
// The int per position: how many rows up to and including it are outside THINK.
// It marks private rows and says whether a full read without them exists; with
// fewer than reads such rows the second read is not applied.
NEMO_LOOP_FN inline int tally(int before,int age,int i) { return age>0 ? before : before+i+1; }
NEMO_LOOP_FN inline bool withheld(const int* known,int i) { return known[i]==(i ? known[i-1] : 0); }
// Which rows ask a second time: the deciding ones, or for Ground all of THINK.
NEMO_LOOP_FN inline bool asks(int age,bool thinking) { return thinking ? age>0 : deciding(age); }
// Rows of a tile that share one launch: all private or none, all asking at
// consecutive ages or none. age is the parent on entry and the last row on return.
struct Segment { int at, count, age; };
template<class Ids>
std::vector<Segment> segments(const Ids& ids,const int* tokens,int n,int& age,bool thinking=false) {
    std::vector<Segment> out;
    for(int i=0;i<n;++i) {
        const int next=ids.age(age,tokens[i]);
        const bool joined=i && (next>0)==(age>0) && asks(next,thinking)==asks(age,thinking) &&
                          (!asks(next,thinking) || next==row_age(age,1));
        if(joined) ++out.back().count;
        else out.push_back({i,1,next});
        age=next;
    }
    return out;
}
// Broad: the widened rows of a tile. age and work belong to the parent of the first one.
template<class Ids>
std::vector<Segment> exposures(const Ids& ids,const int* tokens,int n,int age,Work work) {
    std::vector<Segment> out;
    bool joined=false; // between two thoughts there is always an opening row, which is none
    for(int i=0;i<n;++i) {
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        const bool now=widened(age,work);
        if(now && joined) ++out.back().count;
        else if(now) out.push_back({i,1,age});
        joined=now;
    }
    return out;
}
// Asked: one second read has reads seats. Whole requests take them from the latest back; one
// that does not fit is passed over, not cut.
inline Asked fitting(const Asked& all) {
    Asked out;
    int left=reads;
    for(int i=0;i<all.n;++i) {
        if(all.count[i]>left) continue;
        out.from[out.n]=all.from[i];
        out.count[out.n++]=all.count[i];
        left-=all.count[i];
    }
    return out;
}
// The rows of a tile that the model wrote, with what they were asked. age and work belong to
// the parent of the first one. A run is of consecutive THINK ages or, age -1, outside THINK.
struct Recall { Segment run; Asked asked; };
template<class Ids>
std::vector<Recall> recalls(const Ids& ids,const int* tokens,int n,int age,Work work) {
    std::vector<Recall> out;
    bool joined=false; // the EOS between two turns belongs to neither
    for(int i=0;i<n;++i) {
        const int before=age;
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        if(work.own && joined && consecutive(before,age)) ++out.back().run.count;
        else if(work.own) out.push_back({{i,1,age ? age : -1},fitting(work.asks)});
        joined=work.own;
    }
    return out;
}
// Hindsight: the rows of a tile that belong to a turn, up to its first [ARGS]. age is the turn's
// count; the overture and what follows it are separate runs. work is that of the first row's parent.
template<class Ids>
std::vector<Segment> strides(const Ids& ids,const int* tokens,int n,int age,Work work) {
    std::vector<Segment> out;
    int before=0;                        // a new turn follows at least an EOS
    for(int i=0;i<n;++i) {
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        const int turn=work.turn;
        if(turn>0 && before>0 && before!=overture) ++out.back().count;
        else if(turn>0) out.push_back({i,1,turn});
        before=turn;
    }
    return out;
}
// What the attention blocks of a stage need; runs are the asking rows of the tile.
struct Reread {
    int* known=nullptr;
    Visit* visits=nullptr;
    bool thinking=false;                 // Ground: other rows, and restored() for gain
    bool renew=false;                    // exclude earlier thoughts only
    bool broad=false;                    // exclude what the first read selected, and weigh; no known
    bool recalls=false;                  // Asked, with broad: only rows of the request, no selection
    std::vector<Segment> runs;
    std::vector<Asked> asked;            // Asked: one per run, never empty
};

// Broad. An attention query keeps the 2048 rows that a small separate index scores highest.
// One large tool result can hold several times as many, and what the index leaves out is
// gone for that query, however much weight attention itself would have given it. So take the
// next 2048 by the same scores, attend to them alike, and make one softmax of the two:
//   out = first + share*(second-first),  share = weight of the second / weight of both
// This is what a cut at 4096 would have returned, up to rounding. Nothing is preferred and no
// row loses its place to another kind of row: where the first 2048 already hold all the
// weight, share is 0 and the read stays shipped T2's. So share also measures whether the
// cut costs anything. It does not say that the added rows are useful, and the model was
// trained with the cut in place. Only widened() rows ask; behind a batch there are always
// two full selections.
static_assert(bulk>=2*reads);
// Each read by its largest logit and its sum of exp(logit-largest).
NEMO_LOOP_FN inline float left_out(float peak,float sum,float next_peak,float next_sum) {
    const float top=peak>next_peak ? peak : next_peak;
    const float a=expf(peak-top)*sum, b=expf(next_peak-top)*next_sum;
    return b/(a+b);
}

// Renew. The opening ID belongs to this thought even on a nested restart. A
// query at causal length n knows its own age; no old Visit is ever needed.
// A private key contributes one vote for its side. Sum in two integer fields
// in one wave, then retain past support only if it beats current support.
constexpr int current_vote=4096;
static_assert(reads<current_vote);
NEMO_LOOP_FN inline bool past(int i,int n,int age) { return i<n-age; }
NEMO_LOOP_FN inline int leading(int votes) {
    const int old=votes%current_vote;
    return old>votes/current_vote ? old : 0;
}
// Do not treat volume as preference: a full selection's worth of history
// must be available, and it must win more seats than its context share.
NEMO_LOOP_FN inline bool renews(int count,int n,int prior) {
    return prior>=reads && count*1LL*n>reads*1LL*prior;
}

// Ground. GDP compresses history into a fixed state; only DSA can directly read
// an arbitrary earlier row. One sparse read keeps 2048 rows, and nothing in the
// selection explicitly separates an observation from the thought
// about it. As a thought grows it can fill its own reads, and then it goes on from
// itself instead of from what it is about. Reread never touched that: it acted on the
// first 64 IDs of a thought, before there was anything to crowd out, and after its
// end, when the action was settled.
// The composition of the read is the signal. With c of its rows private,
//   out = first + restored(c)*(again-first), again being Reread's read without THINK
// gives the rest of the context half of the read, by row count, if it had less, and
// keeps the bits of the first read if it had half or more. So a thought that works on
// its evidence is shipped T2 at any length, no step or length opens the gate, and at
// the far end the mixture is Reread's. Each block decides for itself. It does not
// know whether a thought is right, nor how often it has said the same.
NEMO_LOOP_FN inline float restored(int crowd) {
    const int excess=2*crowd-reads;
    return excess>0 ? float(excess)/float(2*crowd) : 0.f;
}

// Circuit. Blocks 14 to 18 are one period of the network: a sparse read of the
// context, its experts, and four recurrent blocks that work the result in. A token
// passes it once, so what it finds cannot decide what it looks for; that takes
// another token, and in THINK usually many. Here the finished residual goes through
// the same five blocks again. The second read asks the rows and keys of the first
// with a new query and stores nothing. The recurrent blocks keep a second state of
// their own, fed by second passes only and advanced by every token, prompt included,
// as in a network with these blocks repeated. It is state of its block: rewind,
// drafts, RAM donors and D treat it like the first.
//
// With a the residual before the first pass, b the first pass's step and c the
// second's, the second pass writes, separately in each of the three lanes,
//   share*(c - before*a - first*b), the part of c orthogonal to both a and b,
//   share <= 1 so that it is no longer than b.
// What repeats the first step would only make its answer louder, right or wrong,
// and what lies along a and b is also where a second retain ends up. So the gate has
// no threshold on the token: one that finds nothing new keeps the bits of one pass.
// Rows outside THINK keep them too, which leaves prompt and action rows shipped T2's
// apart from the thoughts they read.
constexpr int circuit_first=14, circuit_last=18;
inline bool circling(int block) { return block>=circuit_first && block<=circuit_last; }
struct Step { float before, first, share, size, moved, fresh; }; // size..fresh: |b|^2, |c|^2, |new part|^2
NEMO_LOOP_FN inline Step innovation(float aa,float ab,float bb,float ac,float bc,float cc) {
    Step out={0.f,0.f,0.f,bb,cc,0.f};
    if(!(bb>0.f)) return out;
    const double det=double(aa)*bb-double(ab)*ab;
    double before=0, first=double(bc)/bb;
    if(det>1e-6*aa*bb) {
        before=(double(ac)*bb-double(bc)*ab)/det;
        first=(double(bc)*aa-double(ac)*ab)/det;
    }
    const double fresh=cc-before*ac-first*bc;
    if(!(fresh>1e-6*cc)) return out; // rounding of the sums, or NaN
    out.before=float(before);
    out.first=float(first);
    out.fresh=float(fresh);
    out.share=fresh<=bb ? 1.f : float(sqrt(bb/fresh));
    return out;
}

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
// witness: both gains at .5, then a changed expert set only as far as the router
//    confirms it on the finished block (see corroborated).
struct Exit { float held[4]={}, route[4]={}; bool witness=false; };
struct Signal {
    float familiar, decisive, held, route;
    float activation2=0, routing2=0; // same row: |H-A|²/|A|² and |B-H|²/|A|²
};
static_assert(sizeof(Exit)==36 && sizeof(Signal)==24);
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
// Witness. T2's extra step is one constant vector for every token, so a changed
// expert set says how close the scores were, not that this token needs other
// experts. familiar and decisive cannot tell: the first ignores the experts, the
// second only rereads the probe's own scores. The finished T1 block can. It holds
// what this token recalled from the context and the primary answer, but not the
// extra step. Score the experts at stake there with the same router:
//   push    = newcomers minus the experts they replace, by the probe's scores
//   support = the same difference by the finished block's scores
// Trust is support/push in [0,1]: zero if the block still prefers the replaced
// experts, one if it wants the newcomers at least as much as the probe does.
// Without a change nothing is at stake and the row stays shipped T2.
NEMO_LOOP_FN inline float standing(float logit,float bias) { return 1.f/(1.f+expf(-logit))+bias; } // as select_row
NEMO_LOOP_FN inline float corroborated(const int* first,const int* second,int picks,
                                       const float* probe,const float* block,const float* bias) {
    float push=0.f, support=0.f;
    bool changed=false;
    for(int i=0;i<picks;++i) {
        const int in=second[i], out=first[i];
        bool was=false, stays=false;
        for(int j=0;j<picks;++j) { was|=first[j]==in; stays|=second[j]==out; }
        if(!was) {
            changed=true;
            push+=standing(probe[in],bias[in]); support+=standing(block[in],bias[in]);
        }
        if(!stays) { push-=standing(probe[out],bias[out]); support-=standing(block[out],bias[out]); }
    }
    if(!changed) return 1.f;
    if(!(support>0.f)) return 0.f; // also NaN
    return support<push ? support/push : 1.f;
}
// Applies trust to the route gain and restates the row's records. Trust 1 leaves
// equal gains and trust 0 a closed route, so correction() is then T2's or Fixed's
// own expression.
NEMO_LOOP_FN inline void admit(float trust,float* gains,Visit& visit,Signal& signal) {
    const float held=gains[0], route=trust*gains[1];
    const float energy=held*route*(visit.rel*visit.rel)+
                       (held-route)*(held*signal.activation2-route*signal.routing2);
    gains[1]=route;
    visit.dose=energy>0.f ? sqrtf(energy) : 0.f;
    visit.flags=(visit.flags&switched)|(trust<1.f ? capped : 0);
    signal.decisive=trust;
    signal.route=route;
}
// NEMO_LOOP_EXIT=zero|live|witness|h1,hf,hd,hfd,r1,rf,rd,rfd. Required by exit and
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
    if(std::string_view(value)=="witness") {
        out.held[0]=out.route[0]=1; // shipped T2 until the block objects
        out.witness=true;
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
        if(exit.witness) return "12:12:2:1:0.5:witness1:steer:-1";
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
    // Shipped T2's own: on the same IDs D must be equal, whoever sampled them.
    if(samples(mode)) return "12:12:2:1:0.5:steer:-1";
    if(mode==Mode::Shadow) return "12:12:1:0:0:steer:-1";
    if(mode==Mode::Fixed) return "12:12:2:1:0.5:held1:steer:-1";
    if(mode==Mode::Memory) return "12:12:2:1:0.5:held1:memory1:steer:-1";
    if(mode==Mode::Steady) return "12:12:1:0:0:steady1:"+std::to_string(hold)+":steer:-1";
    if(mode==Mode::Reread) return "12:12:2:1:0.5:reread1:14,19:"+std::to_string(hold)+":0.5:steer:-1";
    if(mode==Mode::Deep) return "12:12:2:1:0.5:onset"+std::to_string(onset)+":steer:-1";
    if(mode==Mode::Circuit) return "12:12:2:1:0.5:circuit1:"+std::to_string(circuit_first)+"-"+
                                   std::to_string(circuit_last)+":steer:-1";
    if(mode==Mode::Renew) return "12:12:2:1:0.5:renew1:14,19:2048:0.5:steer:-1";
    if(mode==Mode::Ground) return "12:12:2:1:0.5:ground1:14,19:0.5:steer:-1";
    if(mode==Mode::Broad) return "12:12:2:1:0.5:broad2:14,19:"+std::to_string(2*reads)+":"+
                                 std::to_string(bulk)+":"+std::to_string(onset)+":steer:-1";
    if(mode==Mode::Asked) return "12:12:2:1:0.5:asked1:14,19:"+std::to_string(reads)+":"+
                                 std::to_string(requests)+":steer:-1";
    // The session appends the hash of the learned file.
    if(mode==Mode::Hindsight) return "12:12:2:1:0.5:hindsight1:22:"+std::to_string(overture)+":steer:-1";
    if(mode==Mode::Finish) return "12:12:2:1:0.5:finish1:"+std::to_string(substantial)+":"+
                                  std::to_string(reach)+":steer:-1";
    if(mode==Mode::Outset) return "12:12:2:1:0.5:outset1:"+std::to_string(hold)+":"+
                                  std::to_string(substantial)+":steer:-1";
    if(mode==Mode::Returns) return "12:12:2:1:0.5:outset1:"+std::to_string(hold)+":"+
                                   std::to_string(substantial)+":returns1:steer:-1";
    if(mode==Mode::Adrift) return "12:12:2:1:0.5:adrift1:128:4:8:8:2:steer:-1";
    if(mode==Mode::Retrace) return "12:12:2:1:0.5:retrace1:128:4:8:8:2:16:4:steer:-1";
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
// Rows up to age untouched have no record: hold for the block-12 modes, 0 for Circuit.
template<class Ids>
Summary summarize(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused,int prompt,
                  int untouched=hold) {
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
        const int expected=age>untouched ? age : 0;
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

// Deep only: rows that ran in the other profile than their age implies. Added to
// mismatched, where summarize has checked the ages against the committed IDs.
inline long misplaced(const std::vector<Visit>& visits) {
    long out=0;
    for(const Visit& v:visits) out+=bool(v.flags&capped)!=shallow(v.age);
    return out;
}
// Finish likewise, against the choice the committed IDs imply. For arguments that
// summarize has accepted; rows it counts for their age are not counted twice.
template<class Ids>
long misattributed(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused) {
    long out=0;
    int age=0;
    Work work;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        if(i<reused || age<=hold) continue;
        const Visit& v=visits[i-reused];
        out+=v.age==age && bool(v.flags&capped)!=work.through;
    }
    return out;
}

// Adrift and Retrace, command A: every thought with a reading whose rows were all computed since reused.
struct Course {
    int from=0, rows=0;                  // position of the opening ID; IDs of the thought
    int opens=0, half=0;                 // first age with a larger shift, and with half of it; 0 never
    int changed=0;                       // rows with a larger shift
    float peak=0;                        // highest level
};
template<class Ids>
std::vector<Course> courses(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused) {
    if(reused<0 || size_t(reused)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    std::vector<Course> out;
    Course now;
    bool reading=false;
    auto close=[&] { if(reading) out.push_back(now); now={}; reading=false; };
    int age=0;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        if(age<=1) close();
        if(age==1) now.from=i;
        if(!age || now.from<reused || i<reused) continue;
        const Visit& v=visits[i-reused];
        now.rows=age;
        if(!(v.flags&switched)) continue;
        reading=true;
        if(v.dose>0) { ++now.changed; if(!now.opens) now.opens=age; }
        if(v.dose>=.5f && !now.half) now.half=age;
        now.peak=std::max(now.peak,v.rel);
    }
    close();
    return out;
}

// Retrace. rows, output and mismatched as in summarize; every other field covers sampled
// rows only, or all of them if nothing was sampled (a replay). switch_energy is the share
// of the open rows through ID 2048, where Adrift has no reading. Which rows have a reading
// follows from the IDs alone: any other set is mismatched.
template<class Ids>
Summary summarize_retrace(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused,int prompt) {
    if(reused<0 || reused>prompt || size_t(prompt)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    Summary out;
    std::vector<float> rel;
    double dose=0;
    long early=0;
    int age=0, total=0, run=0;           // stretches of the context; orders of this thought
    const bool replay=size_t(prompt)==tokens.size();
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        if(age==1) run=0;
        const bool late=age>hold, reading=late && run>=quorum;
        if(age>0 && age%stretch==0) {
            run=compared(total,age/stretch-1)>=earlier ? run+1 : 0;
            ++total;
        }
        if(i<reused) continue;
        const Visit& v=visits[i-reused];
        if(v.age!=(late ? age : 0) || !std::isfinite(v.rel) || !std::isfinite(v.dose) ||
           bool(v.flags&switched)!=reading || (v.dose>0 && !reading)) {
            ++out.mismatched;
            continue;
        }
        if(!late) continue;
        ++out.rows;
        out.output+=i>=prompt;
        if(i<prompt && !replay) continue;
        out.open+=v.dose>0;
        early+=v.dose>0 && age<=stretch*(earlier+recent);
        out.capped+=bool(v.flags&capped);
        out.switched+=reading;
        rel.push_back(v.rel);
        dose+=v.dose;
    }
    if(rel.empty()) return out;
    std::sort(rel.begin(),rel.end());
    auto ppm=[](double x) { return long(x*1e6+.5); };
    out.rel_p50=ppm(rel[(rel.size()-1)/2]);
    out.rel_p90=ppm(rel[(rel.size()-1)*9/10]);
    out.dose=ppm(dose/rel.size());
    out.switch_energy=out.open ? ppm(double(early)/out.open) : 0;
    return out;
}

// Outset and Returns, over the opening rows they change. Late rows have T2's records: they are
// checked, not counted. In the summary:
//   open      changed rows whose probe differed from the primary
//   capped    opening rows left at stock MAX; rows+capped is every row up to hold
//   switched  thoughts opened this way (rows of age 1)
template<class Ids>
Summary summarize_outset(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused,int prompt) {
    if(reused<0 || reused>prompt || size_t(prompt)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    Summary out;
    std::vector<float> rel;
    double dose=0;
    int age=0;
    Work work;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        if(i<reused) continue;
        const Visit& v=visits[i-reused];
        const bool opening=outset(age,work);
        if(v.age!=(opening || age>hold ? age : 0) || v.flags || !std::isfinite(v.rel) || !std::isfinite(v.dose)) {
            ++out.mismatched;
            continue;
        }
        if(!opening) { out.capped+=age>0 && age<=hold; continue; }
        ++out.rows;
        out.output+=i>=prompt;
        out.open+=v.dose>0;
        out.switched+=age==1;
        rel.push_back(v.rel);
        dose+=v.dose;
    }
    if(rel.empty()) return out;
    std::sort(rel.begin(),rel.end());
    auto ppm=[](double x) { return long(x*1e6+.5); };
    out.rel_p50=ppm(rel[(rel.size()-1)/2]);
    out.rel_p90=ppm(rel[(rel.size()-1)*9/10]);
    out.dose=ppm(dose/rel.size());
    return out;
}

// Broad, over the widened rows; no other row has a record. rel = share, the mean over heads,
// dose = |written|/|first read|, each the larger of the two blocks'. In the summary:
//   capped      rows past onset left alone, because their thought is not exposed
//   switched    a head gave the added rows more weight than the first 2048
//   mismatched  also a widened row that no block has read twice
template<class Ids>
Summary summarize_broad(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused,int prompt) {
    if(reused<0 || reused>prompt || size_t(prompt)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    Summary out;
    std::vector<float> rel;
    double dose=0;
    int age=0;
    Work work;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        if(i<reused) continue;
        const Visit& v=visits[i-reused];
        const bool on=widened(age,work);
        if(v.age!=(on ? age : 0) || (v.flags&capped) || !std::isfinite(v.rel) || !std::isfinite(v.dose)) {
            ++out.mismatched;
            continue;
        }
        if(!on) { out.capped+=age>onset; continue; }
        ++out.rows;
        out.output+=i>=prompt;
        out.open+=v.dose>0;
        out.switched+=bool(v.flags&switched);
        rel.push_back(v.rel);
        dose+=v.dose;
    }
    if(rel.empty()) return out;
    std::sort(rel.begin(),rel.end());
    auto ppm=[](double x) { return long(x*1e6+.5); };
    out.rel_p50=ppm(rel[(rel.size()-1)/2]);
    out.rel_p90=ppm(rel[(rel.size()-1)*9/10]);
    out.dose=ppm(dose/rel.size());
    return out;
}

// Asked, over the rows the model wrote, thoughts and actions. A record holds the THINK age, or
// -1 outside THINK, and in the bits above switched how many rows of the request the first read
// had left out. rel = their share of the attention weight, the mean over heads, dose =
// |written|/|first read|; the count and both ratios are each the larger of the two blocks'.
// In the summary:
//   open      rows whose read had left out some of the request
//   capped    rows without a second read: no request that fits, or a context of one selection
//   switched  a head gave the rows left out more weight than all it had read
//   the quantiles, the mean dose and switch_energy, the mean part of the request that was
//   left out, cover every row with a second read
inline bool recalled(int i,const Work& w) { return w.own && i>=reads && fitting(w.asks).n; }
inline bool faithful(const Visit& v,int i,int age,const Work& w) {
    const int count=v.flags>>2;
    if(v.age!=(!w.own ? 0 : age ? age : -1) || !std::isfinite(v.rel) || !std::isfinite(v.dose)) return false;
    if(!recalled(i,w)) return v.flags==(w.own ? capped : 0) && !v.rel && !v.dose;
    return !(v.flags&capped) && count>=0 && count<=fitting(w.asks).total() && (count || (!v.rel && !v.dose));
}
template<class Ids>
Summary summarize_asked(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused,int prompt) {
    if(reused<0 || reused>prompt || size_t(prompt)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    Summary out;
    std::vector<float> rel;
    double dose=0, missing=0;
    int age=0;
    Work work;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        if(i<reused) continue;
        const Visit& v=visits[i-reused];
        if(!faithful(v,i,age,work)) { ++out.mismatched; continue; }
        if(!work.own) continue;
        ++out.rows;
        out.output+=i>=prompt;
        if(v.flags&capped) { ++out.capped; continue; }
        const int count=v.flags>>2;
        out.open+=count>0;
        out.switched+=bool(v.flags&switched);
        rel.push_back(v.rel);
        dose+=v.dose;
        missing+=double(count)/fitting(work.asks).total();
    }
    if(rel.empty()) return out;
    std::sort(rel.begin(),rel.end());
    auto ppm=[](double x) { return long(x*1e6+.5); };
    out.rel_p50=ppm(rel[(rel.size()-1)/2]);
    out.rel_p90=ppm(rel[(rel.size()-1)*9/10]);
    out.dose=ppm(dose/rel.size());
    out.switch_energy=ppm(missing/rel.size());
    return out;
}
// Command A under Asked: the same by turn of the model's, for each turn computed whole since
// reused. The means cover its rows with a second read.
struct Reply {
    int from=0, thought=0, action=0;     // position of the first row; rows in and outside THINK
    bool calls=false, ended=false;       // a tool call; EOS
    int asked=0;                         // rows of the request that the second read can hold
    long read=0;
    double left=0, share=0, dose=0;      // sums: part of the request left out, rel, dose
    float peak=0;                        // largest rel
};
template<class Ids>
std::vector<Reply> replies(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused,int tools) {
    if(reused<0 || size_t(reused)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    std::vector<Reply> out;
    Reply now;
    bool writing=false;
    auto close=[&](bool ended) {
        now.ended=ended;
        if(writing && now.from>=reused) out.push_back(now);
        writing=false;
    };
    int age=0;
    Work work;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        if(!work.own) { close(tokens[i]==2); continue; }
        if(!writing) {
            now={};
            now.from=i;
            now.asked=fitting(work.asks).total();
            writing=true;
        }
        ++(age ? now.thought : now.action);
        now.calls|=tokens[i]==tools;
        if(i<reused || !recalled(i,work)) continue;
        const Visit& v=visits[i-reused];
        ++now.read;
        now.left+=double(v.flags>>2)/now.asked;
        now.share+=v.rel;
        now.dose+=v.dose;
        now.peak=std::max(now.peak,v.rel);
    }
    close(false);
    return out;
}

// Hindsight, over the rows behind the overture of a turn, up to its first [ARGS]. In the summary:
//   open      rows with a step added; dose is the mean gate over all rows
//   capped    rows with a gate of 1
//   switched  turns whose gate was fixed since reused; the quantiles are of their readings, 0 if
//             negative, and switch_energy is the share of them that opened
//   mismatched  also a gate that moved within a turn
template<class Ids>
Summary summarize_hindsight(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused,int prompt) {
    if(reused<0 || reused>prompt || size_t(prompt)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    Summary out;
    std::vector<float> rel;
    double dose=0;
    long opened=0;
    float gate=-1.f;                     // of the turn, -1 before it is known
    int age=0;
    Work work;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        const int turn=std::max(0,work.turn);
        if(turn<=overture) gate=-1.f;
        if(i<reused) continue;
        const Visit& v=visits[i-reused];
        if(v.age!=turn || !std::isfinite(v.rel) || !std::isfinite(v.dose) || v.dose<0 || v.dose>1 ||
           bool(v.flags&switched)!=(turn==overture) || bool(v.flags&capped)!=(v.dose==1.f) ||
           (turn<overture && v.dose) || (turn!=overture && v.rel) || (gate>=0 && v.dose!=gate)) {
            ++out.mismatched;
            continue;
        }
        if(turn<overture) continue;
        gate=v.dose;
        if(turn==overture) { ++out.switched; opened+=v.dose>0; rel.push_back(v.rel); continue; }
        ++out.rows;
        out.output+=i>=prompt;
        out.open+=v.dose>0;
        out.capped+=bool(v.flags&capped);
        dose+=v.dose;
    }
    auto ppm=[](double x) { return long(x*1e6+.5); };
    if(out.rows) out.dose=ppm(dose/out.rows);
    if(rel.empty()) return out;
    std::sort(rel.begin(),rel.end());
    out.rel_p50=ppm(rel[(rel.size()-1)/2]);
    out.rel_p90=ppm(rel[(rel.size()-1)*9/10]);
    out.switch_energy=ppm(double(opened)/rel.size());
    return out;
}
// Command A under Hindsight: every turn whose gate was fixed since reused. rows ends at its first [ARGS]
// or EOS.
struct Verdict { int from=0, rows=0; bool calls=false; float reading=0, gate=0; };
template<class Ids>
std::vector<Verdict> verdicts(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused) {
    if(reused<0 || size_t(reused)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    std::vector<Verdict> out;
    bool listed=false;
    int age=0;
    Work work;
    for(int i=0;i<int(tokens.size());++i) {
        const int before=work.turn;
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        if(listed && before>0 && work.turn<0) out.back().calls=true;
        if(work.turn<=0) { listed=false; continue; }
        if(work.turn==overture && i>=reused) {
            const Visit& v=visits[i-reused];
            out.push_back({i-overture+1,0,false,v.rel,v.dose});
            listed=true;
        }
        if(listed) out.back().rows=work.turn;
    }
    return out;
}

// Reread, over the deciding rows instead of late THINK. A record holds the signed
// age, capped if the second read was not applied, and in the bits above switched
// how many of the first read's rows were private. rel = |again-first|/|first| of
// the attention output and dose = gain*rel. rel and the count are each the larger
// of the two blocks'. In the summary:
//   open      second read applied; the quantiles and means below cover these
//   capped    rows after the thought, the others open it
//   switched  open rows whose first read was mostly private
//   switch_energy  mean private share of the first read, ppm
template<class Ids>
Summary summarize_reread(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused,int prompt) {
    if(reused<0 || reused>prompt || size_t(prompt)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    Summary out;
    std::vector<float> rel;
    double dose=0, crowd=0;
    int age=0;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        if(i<reused) continue;
        const Visit& v=visits[i-reused];
        const int count=v.flags>>2;
        if(v.age!=(deciding(age) ? age : 0) || !std::isfinite(v.rel) || !std::isfinite(v.dose) || count<0 || count>reads) {
            ++out.mismatched;
            continue;
        }
        if(!v.age) continue;
        ++out.rows;
        out.output+=i>=prompt;
        out.capped+=v.age<0;
        if(v.flags&capped) continue;
        ++out.open;
        out.switched+=2*count>reads;
        rel.push_back(v.rel);
        dose+=v.dose;
        crowd+=double(count)/reads;
    }
    if(rel.empty()) return out;
    std::sort(rel.begin(),rel.end());
    auto ppm=[](double x) { return long(x*1e6+.5); };
    out.rel_p50=ppm(rel[(rel.size()-1)/2]);
    out.rel_p90=ppm(rel[(rel.size()-1)*9/10]);
    out.dose=ppm(dose/rel.size());
    out.switch_energy=ppm(crowd/rel.size());
    return out;
}

// Renew uses this report with earlier-only support (zero unless leading)
// and switched counting the gate. Dense rows never run a second read.
// Ground, over all THINK rows. Records are Reread's, but dose = restored*rel, the larger
// of the two blocks'. In the summary:
//   open      rows that were changed: a read was mostly private
//   capped    rows without a second read (too little context outside THINK)
//   switched  rows whose read held more THINK than the context does, so that the
//             thought was preferred to the evidence and not merely longer
//   the quantiles, the mean dose and switch_energy, the mean private share of the
//   first read, cover every row with a second read, changed or not
template<class Ids>
Summary summarize_ground(const Ids& ids,const std::vector<int>& tokens,const std::vector<Visit>& visits,int reused,int prompt,bool renew=false) {
    if(reused<0 || reused>prompt || size_t(prompt)>tokens.size() || visits.size()!=tokens.size()-reused)
        throw std::runtime_error("invalid loop range");
    Summary out;
    std::vector<float> rel;
    double dose=0, crowd=0;
    long long own=0;                     // THINK rows up to and including i
    int age=0;
    for(int i=0;i<int(tokens.size());++i) {
        age=ids.age(age,tokens[i]);
        own+=age>0;
        if(i<reused) continue;
        const Visit& v=visits[i-reused];
        const int count=v.flags>>2;
        const int prior=int(own)-age;
        const bool gate=renew ? renews(count,i+1,prior) : restored(count)>0;
        if(v.age!=(age>0 ? age : 0) || !std::isfinite(v.rel) || !std::isfinite(v.dose) || count<0 || count>reads ||
           (renew && age>0 && (count>prior || bool(v.flags&capped)!=(i<reads || i+1-prior<reads))) ||
           (v.dose>0 && !gate)) {
            ++out.mismatched;
            continue;
        }
        if(!v.age) continue;
        ++out.rows;
        out.output+=i>=prompt;
        if(v.flags&capped) { ++out.capped; continue; }
        out.open+=v.dose>0;
        out.switched+=renew ? gate : count*(i+1LL)>reads*own;
        rel.push_back(v.rel);
        dose+=v.dose;
        crowd+=double(count)/reads;
    }
    if(rel.empty()) return out;
    std::sort(rel.begin(),rel.end());
    auto ppm=[](double x) { return long(x*1e6+.5); };
    out.rel_p50=ppm(rel[(rel.size()-1)/2]);
    out.rel_p90=ppm(rel[(rel.size()-1)*9/10]);
    out.dose=ppm(dose/rel.size());
    out.switch_energy=ppm(crowd/rel.size());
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
