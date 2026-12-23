#pragma once
// Profile t2-broad: shipped T2, and in a long thought that opened on a large batch of
// tool results, blocks 14 and 19 attend to 4096 selected rows instead of 2048.
// No HIP here: tests/nemo_broad.cpp compiles the same fold on the host.
//
// Which rows are widened is a fold over committed IDs, like the THINK age: there is no
// state to save, and prefill, decode, drafts, rewind and RAM donors agree.
#include <algorithm>
#include <cmath>
#ifdef __HIPCC__
#define NEMO_BROAD_FN __host__ __device__
#else
#define NEMO_BROAD_FN
#endif

namespace nemo::broad {
constexpr int reads=2048;                // rows one sparse attention query selects at a time
constexpr int bulk=8192;                 // IDs that make a batch, and how long it stays near
constexpr int onset=2048;                // IDs of a thought that are always shipped T2
constexpr int blocks[]={14,19};
// Identifies everything above and the kernels in dsa_broad.hpp. Change it with any of them.
constexpr char recipe[]="broad2:14,19:4096:8192:2048";
static_assert(2*reads==4096 && bulk==8192 && onset==2048 && blocks[0]==14 && blocks[1]==19);
static_assert(bulk>=2*reads);            // behind a batch there are always two full selections

struct Work {
    int inflow=0, since=bulk;            // both up to bulk: IDs brought in since the model's
    bool own=false, exposed=false;       // last turn, IDs since a batch; the model is writing
};
// A batch is everything brought in since the model's own last turn, up to the end of a tool
// result, once that is bulk IDs: one large result or several smaller ones. A turn with
// neither a thought nor a call is the client's and ends nothing, and text without a result
// behind it, such as a meter or a request, is no batch. A thought is exposed if it opens
// before the context has grown by another bulk IDs since the batch, whoever wrote them.
// That is fixed by its opening ID. age is id's own.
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

// A stage tile is shorter than onset. A new thought within it cannot
// reach the threshold, so at most one contiguous interval can widen.
struct Run { int at=0, count=0; };
template<class Ids>
Run exposure(const Ids& ids,const int* tokens,int n,int age,Work& work) {
    Run run;
    for(int i=0;i<n;++i) {
        age=ids.age(age,tokens[i]);
        work=ids.work(work,age,tokens[i]);
        if(widened(age,work)) {
            if(!run.count) run.at=i;
            ++run.count;
        }
    }
    return run;
}

// Join two softmaxes over disjoint rows into the one over both:
//   out = first + share*(second-first),  share = weight of the second / weight of both.
// Each read is given by its largest logit and its sum of exp(logit-largest). Where the
// first 2048 rows hold all the weight, share is 0 and the read keeps its bits.
NEMO_BROAD_FN inline float left_out(float peak,float sum,float next_peak,float next_sum) {
    const float top=peak>next_peak ? peak : next_peak;
    const float a=expf(peak-top)*sum, b=expf(next_peak-top)*next_sum;
    return b/(a+b);
}

#undef NEMO_BROAD_FN
} // namespace nemo::broad
