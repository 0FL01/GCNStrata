#pragma once
// Lab-only profile "evidence": edit the recurrent memory at the [THINK]
// answering a tool observation or a follow-up ticket. Host code only.
//
// A is a head before the result batch and S after the batch. Decompose
// S = W + gamma*A with W perpendicular to A. Scale only the retained
// component by exp(-u), then restore the norm. This cannot write -A into a
// head that forgot A, or flip the sign of either component. Positive u
// emphasizes the innovation. Negative u emphasizes the surviving prior.
// A sham rotates equally far toward an unrelated head's observation delta.
// It controls state angle, NOT the magnitude of the change in logits.
//
// Everything after the edit is the unmodified graph, so the edit is ordinary
// committed state: a pure function of the prefix, the policy and the plan.
//
// Policy file, little-endian, exactly 112 bytes:
//   0  8  "D13EVI03"    8  8  FP64 limit, 0<limit<=2    16  FP64 w[4][3]
// lambda[d] = limit*tanh(w[d] . {1, novelty[d], log2(1+rows)/16}) on stage d.
// All zero is the null policy.
#include "credit.hpp"
#include <climits>
namespace nemo::evidence {
inline constexpr int stages=4, terms=3, heads=24, max_plan=64;
inline constexpr double max_lambda=2;
inline constexpr size_t file_bytes=16+stages*terms*sizeof(double);
static_assert(file_bytes==112);

enum class Mark { None, Anchor, Decide };
struct Markers {
    int open=-1, results=-1, results_end=-1, inst=-1, inst_end=-1, close=-1;
    static constexpr int eos=2;
    // Parallel results form one observation: only the first follows EOS.
    Mark at(int previous,int id) const {
        if((id==results || id==inst) && previous==eos) return Mark::Anchor;
        if(id==open && (previous==results_end || previous==inst_end)) return Mark::Decide;
        return Mark::None;
    }
    // A marked row changes state before it runs, so it may never be in flight
    // as a proposal. Its predecessor is one of these barrier IDs.
    bool barrier(int id) const { return id==eos || id==results_end || id==inst_end; }
    // Longest run from pos in which only the first row can be marked.
    int clip(const int* ids,int pos,int n) const {
        for(int i=1;i<n;++i) if(at(ids[pos+i-1],ids[pos+i])!=Mark::None) return i;
        return n;
    }
    // A follow-up after a completed, answered turn starts a new observation.
    // Do NOT replace the pre-tool anchor at a meter (results, text, EOS,
    // INST). Only recognize plain final text following a closed thought.
    bool ticket(const int* ids,int row) const {
        if(row<2 || ids[row-1]!=eos) return false;
        int i=row-2;
        while(i>0 && ids[i]>=1000) --i;
        return ids[i]==close;
    }
    // First row of the observation answered at row, or -1.
    int anchor(const int* ids,int row) const {
        // Solo OCM appends an instruction (step meter) after the result
        // batch. There may be assistant text and EOS before that block.
        // Never skip an earlier thought, another instruction, or tool call.
        int i=row-1;
        if(i>0 && ids[i]==inst_end) {
            --i;
            while(i>0 && ids[i]>=1000) --i;
            if(i<=0 || ids[i]!=inst) return -1;
            if(ticket(ids,i)) return i;
            --i;
            if(i>0 && ids[i]==eos) --i;
            while(i>0 && ids[i]>=1000) --i;
        }
        while(i>0 && ids[i]==results_end) {
            --i;
            while(i>0 && ids[i]>=1000) --i;
            if(i<=0 || ids[i]!=results) return -1;
            if(at(ids[i-1],ids[i])==Mark::Anchor) return i;
            --i;
        }
        return -1;
    }
};

struct Action {
    std::array<double,stages> lambda{};
    bool sham=false;
    bool operator==(const Action& o) const { return lambda==o.lambda && sham==o.sham; }
};
// An explicit action for the decision at this absolute row. Rows without an
// entry use the policy.
struct Entry {
    int row=0;
    Action action;
    bool operator==(const Entry& o) const { return row==o.row && action==o.action; }
};
using Plan=std::vector<Entry>; // strictly ascending rows
inline bool valid(const Plan& plan,int ctx) {
    int last=0;
    for(const auto& e:plan) {
        if(e.row<=last || e.row>=ctx) return false;
        for(double v:e.action.lambda) if(!(std::fabs(v)<=max_lambda)) return false;
        last=e.row;
    }
    return plan.size()<=size_t(max_plan);
}
// First row that the two plans treat differently.
inline int diverge(const Plan& a,const Plan& b) {
    size_t i=0;
    while(i<a.size() && i<b.size() && a[i]==b[i]) ++i;
    return std::min(i<a.size()?a[i].row:INT_MAX,i<b.size()?b[i].row:INT_MAX);
}

struct Policy {
    std::string sha;
    double limit=1;
    std::array<std::array<double,terms>,stages> w{};
    double lambda(int stage,double novelty,int rows) const {
        const auto& a=w[stage];
        const double z=a[0]+a[1]*novelty+a[2]*(std::log2(1.+rows)/16);
        if(!std::isfinite(z)) throw std::runtime_error("nonfinite evidence policy");
        return limit*std::tanh(z);
    }
};
inline Policy parse(const std::array<unsigned char,file_bytes>& raw) {
    Policy p;
    p.sha=credit::sha256(raw.data(),raw.size());
    std::memcpy(&p.limit,raw.data()+8,8);
    std::memcpy(p.w.data(),raw.data()+16,sizeof(p.w));
    bool finite=true;
    for(const auto& a:p.w) for(double v:a) finite&=std::isfinite(v);
    if(std::memcmp(raw.data(),"D13EVI03",8) || !(p.limit>0 && p.limit<=max_lambda) || !finite)
        throw std::runtime_error("invalid evidence policy");
    return p;
}
// No path is the null policy, with the hash of its canonical bytes.
inline Policy load(const char* path,const std::string& pin) {
    std::array<unsigned char,file_bytes> raw{};
    if(!path) {
        if(!pin.empty()) throw std::runtime_error("evidence pin without a policy");
        const double limit=1;
        std::memcpy(raw.data(),"D13EVI03",8);
        std::memcpy(raw.data()+8,&limit,8);
        return parse(raw);
    }
    std::ifstream input(path,std::ios::binary);
    if(!input.read(reinterpret_cast<char*>(raw.data()),std::streamsize(raw.size())) ||
       input.peek()!=std::ifstream::traits_type::eof() || input.bad())
        throw std::runtime_error("expected a 112-byte evidence policy");
    auto p=parse(raw);
    if(p.sha!=pin) throw std::runtime_error("evidence policy SHA mismatch");
    return p;
}

// FP64 inner products of one head: S.S, S.D, D.D and S.D of the next head.
struct Sums { double ss=0, sd=0, dd=0, sx=0; };
// S' = self*S + cross*X, X=D or, for the sham, D of the next head.
struct Blend { double self=1, cross=0; };
static_assert(sizeof(Sums)==32 && sizeof(Blend)==16);
// Usable on both sides. The null keeps the bits, including a negative zero.
#if defined(__HIP__)
__host__ __device__
#endif
constexpr float mix(float s,double x,const Blend& b) {
    return b.self==1 && b.cross==0 ? s : float(b.self*double(s)+b.cross*x);
}
// next is D.D of the next head. cosine is between S and S', 1 if left alone.
inline Blend blend(const Sums& s,double next,double lambda,bool sham,double& cosine) {
    cosine=1;
    if(lambda==0 || !(s.ss>0)) return {};
    // A = S - D. A tiny projection is not a license to fabricate memory.
    const double aa=s.ss-2*s.sd+s.dd, sa=s.ss-s.sd;
    if(!(aa>1e-12*s.ss && sa>0)) return {};
    const double z=-std::expm1(-lambda)*(sa/aa);
    const double tt=s.ss+z*(z*aa-2*sa); // |S - z*A|^2
    if(!(tt>s.ss*1e-12)) return {};
    const double c=std::clamp((s.ss-z*sa)/std::sqrt(s.ss*tt),-1.,1.);
    if(!sham) {
        cosine=c;
        const double scale=std::sqrt(s.ss/tt);
        return {scale*(1-z),scale*z};
    }
    const double sine=std::fabs(z)*std::sqrt(std::max(0.,aa-sa*sa/s.ss)/tt);
    const double perpendicular=next-s.sx*s.sx/s.ss;
    if(!(perpendicular>next*1e-12)) return {};
    cosine=c;
    const double cross=std::copysign(sine*std::sqrt(s.ss/perpendicular),lambda);
    return {c-cross*s.sx/s.ss,cross};
}

// Telemetry of the last decision this process executed, replays included.
struct Decision {
    int row=0, rows=0; // position, and length of the observation
    bool planned=false, sham=false;
    // Per stage: strength, mean |D|^2/(|S|^2+|A|^2) in [0,2], and the RMS
    // relative change |S'-S|/|S| that was applied.
    std::array<double,stages> lambda{}, novelty{}, turn{}, inverted{};
};
// Each stage decides from its own heads. No value crosses a device edge.
inline void decide(int stage,const Sums* sums,int count,const Policy& policy,const Action* action,
                   Blend* out,Decision& made) {
    double novelty=0;
    made.inverted[stage]=0;
    for(int i=0;i<count;++i) {
        const auto& s=sums[i];
        if(!std::isfinite(s.ss+s.sd+s.dd+s.sx)) throw std::runtime_error("nonfinite recurrent memory");
        const double both=2*s.ss-2*s.sd+s.dd; // |S|^2+|A|^2
        if(both>0) novelty+=s.dd/both;
        // At +.25 the previous rule (1.25 S - .25 A) reverses any
        // nonnegative projection smaller than .2 A. Not a reward signal.
        const double sa=s.ss-s.sd, aa=s.ss-2*s.sd+s.dd;
        if(sa>=0 && 5*sa<aa) made.inverted[stage]+=1./count;
    }
    novelty/=count;
    const double lambda=action ? action->lambda[stage] : policy.lambda(stage,novelty,made.rows);
    double turn=0;
    for(int i=0;i<count;++i) {
        const int next=i/heads*heads+(i%heads+1)%heads;
        double cosine;
        out[i]=blend(sums[i],sums[next].dd,lambda,action && action->sham,cosine);
        turn+=2*(1-cosine);
    }
    made.lambda[stage]=lambda;
    made.novelty[stage]=novelty;
    made.turn[stage]=std::sqrt(std::max(0.,turn/count));
}

// Full T=1 softmax, natural logs. Common continuous uniform in vocabulary
// order: matching draws occupy the intersection of each pair of CDF bins.
struct Contrast { double base, alt, kl, tv, different; };
inline Contrast compare(const std::vector<float>& base,const std::vector<float>& alt,size_t observed) {
    if(observed>=base.size() || base.size()!=alt.size()) throw std::runtime_error("invalid KL pair");
    const double a=*std::max_element(base.begin(),base.end());
    const double b=*std::max_element(alt.begin(),alt.end());
    double z=0, w=0, total=0;
    for(size_t i=0;i<base.size();++i) {
        const double x=base[i]-a, y=alt[i]-b, p=std::exp(x);
        z+=p;
        w+=std::exp(y);
        total+=p*(x-y);
    }
    const double kl=total/z+std::log(w/z);
    if(!std::isfinite(kl) || kl< -1e-10) throw std::runtime_error("invalid KL");
    double u=0, v=0, tv=0, same=0;
    for(size_t i=0;i<base.size();++i) {
        const double left=std::max(u/z,v/w);
        const double p=std::exp(base[i]-a), q=std::exp(alt[i]-b);
        u+=p;
        v+=q;
        tv+=std::fabs(p/z-q/w);
        same+=std::max(0.,std::min(u/z,v/w)-left);
    }
    return {base[observed]-a-std::log(z),alt[observed]-b-std::log(w),std::max(0.,kl),
            std::min(1.,tv/2),std::clamp(1-same,0.,1.)};
}

// State-test only. Store the common history once, including each observed
// continuation. Plan changes and RAM restores must not rewind this block.
class ReferenceBlock {
    std::vector<int> path;
    std::vector<std::vector<float>> rows;
public:
    bool record(size_t slot,const std::vector<int>& ids,int observed,std::vector<float> scores) {
        if(slot>=64 || ids.empty() || size_t(observed)>=scores.size()) return false;
        if(slot==0) {
            rows.clear();
            path=ids;
        } else if(slot!=rows.size() || path!=ids || rows.front().size()!=scores.size()) return false;
        path.push_back(observed);
        rows.push_back(std::move(scores));
        return true;
    }
    bool check(size_t slot,const std::vector<int>& ids,const std::vector<float>& scores,Contrast& out) const {
        if(slot>=rows.size() || ids.size()!=path.size()-rows.size()+slot ||
           !std::equal(ids.begin(),ids.end(),path.begin())) return false;
        out=compare(rows[slot],scores,path[ids.size()]);
        return true;
    }
};

struct Control {
    Policy policy;
    Markers markers;
    Plan plan;
    std::vector<int> labels; // of each plan entry
    std::vector<Action> seen;
    Decision last;
    uint64_t applied=0;
    std::vector<float> reference;
    std::vector<int> reference_ids;
    static double kl(const std::vector<float>& base,const std::vector<float>& other) {
        return compare(base,other,0).kl;
    }
    Control(Policy p,Markers m): policy(std::move(p)),markers(m) {}
    // The caller first rewinds the live prefix to diverge(plan,next).
    void install(Plan next) {
        std::vector<int> names;
        for(const auto& e:next) {
            auto it=std::find(seen.begin(),seen.end(),e.action);
            if(it==seen.end()) it=seen.insert(seen.end(),e.action);
            names.push_back(-1-int(it-seen.begin()));
        }
        plan.swap(next);
        labels.swap(names);
    }
    const Action* planned(int row) const {
        for(const auto& e:plan) if(e.row==row) return &e.action;
        return nullptr;
    }
    struct Entering {
        evidence::Mark mark=evidence::Mark::None;
        const evidence::Action* action=nullptr;
    };
    // What the next row does to memory. Call once per committed row.
    Entering entering(const std::vector<int>& tokens,int id) {
        const int row=int(tokens.size());
        if(!row) return {};
        const auto mark=markers.at(tokens.back(),id);
        if(mark==Mark::Anchor && id==markers.inst && !markers.ticket(tokens.data(),row)) return {};
        if(mark!=evidence::Mark::Decide) return {mark,nullptr};
        const int first=markers.anchor(tokens.data(),row);
        if(first<0) return {};
        const auto* action=planned(row);
        last={};
        last.row=row;
        last.rows=row-first;
        last.planned=action!=nullptr;
        last.sham=action && action->sham;
        ++applied;
        return {mark,action};
    }
    // RAM keys. A planned row gets a negative ID naming its action, so two arms
    // over the same IDs share every row before the decision and none from it.
    const std::vector<int>& relabel(const std::vector<int>& ids,std::vector<int>& out) const {
        if(plan.empty() || size_t(plan.front().row)>=ids.size()) return ids;
        out=ids;
        // Never erase a different ID at a planned position. A plan may be
        // installed before the prompt, or outlive an edit to that prompt.
        for(size_t i=0;i<plan.size() && size_t(plan[i].row)<out.size();++i) {
            const int row=plan[i].row;
            if(markers.at(ids[row-1],ids[row])==Mark::Decide) out[row]=labels[i];
        }
        return out;
    }
};
} // namespace nemo::evidence
