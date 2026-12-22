// D13 token rows: block-0 projections kept per token ID, against fresh ones.
//   nemo-token H5.gguf [PROMPT [IDS [FILE]]]
// Needs NEMO_DECODE_PLAN=mi50 NEMO_MTP=1 and four GPUs. NEMO_CHAIN_TIMES=1
// adds the slot times. FILE holds decimal prompt IDs; without it the prompt is
// synthetic and its hit rate means nothing. Any bit difference is fatal and
// names the first cycle; times are reported, never judged here.
#include "../../src/nemo/runtime/protocol.hpp"

namespace {
using namespace nemo;
using gdp_detail::TokenRows;
using Clock=std::chrono::steady_clock;
double since(Clock::time_point t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct Times {
    std::vector<double> v;
    double sum() const {return std::accumulate(v.begin(),v.end(),0.);}
    double mean() const {return v.empty() ? 0 : sum()/v.size();}
    double median() const {
        if(v.empty()) return 0;
        auto x=v;
        std::nth_element(x.begin(),x.begin()+x.size()/2,x.end());
        return x[x.size()/2];
    }
};

constexpr int row_words=gdp_detail::token_row;
constexpr int decay_at=gdp_detail::channels, beta_at=decay_at+gdp_detail::heads,
              gate_at=beta_at+gdp_detail::steps*gdp_detail::heads;
struct Row {
    float* p=nullptr;
    Row() {HIP_OK(hipMalloc(&p,row_words*sizeof(float)));}
    Row(const Row&)=delete;
    ~Row() {(void)hipFree(p);}
};
// The raw reference: the released one-row launches from the ID to the six
// projections. Touches only buffers that no pass keeps. Stage 0 is selected.
void project_row(Stage& st,int id,float* out) {
    auto& b=*st.blocks.front();
    auto& g=*b.gdp;
    const auto s=st.stream;
    HIP_OK(hipMemcpyAsync(st.ids,&id,sizeof(id),hipMemcpyHostToDevice,s));
    embedding<<<dim3(12,1),256,0,s>>>(st.table,st.ids,st.r);
    Pending none;
    pending_norm(st.r,none,b.mixer->read,b.mixer->gain,b.x,nullptr,nullptr,nullptr,s);
    gdp_detail::project<<<gdp_detail::integer_rows/q8i::fused_rows,512,0,s>>>(
        g.wq,g.wk,g.wv,g.wd,g.wb,g.wg,b.x,out,out+decay_at,out+beta_at,out+gate_at);
    HIP_OK(hipGetLastError());
    HIP_OK(hipStreamSynchronize(s));
}
// Every kept row, read through recall as decode reads it.
void check_rows(Session& s,const char* when) {
    auto& st=*s.stages[0];
    auto& memo=*st.memo;
    st.select();
    Row fresh,kept;
    std::vector<float> want(row_words),got(row_words);
    int rows=0;
    for(int slot=0;slot<TokenRows::slots;++slot) {
        const int id=memo.id_of[slot];
        if(id<0) continue;
        if(memo.slot_of[id]!=slot) throw std::runtime_error("token index is inconsistent");
        project_row(st,id,fresh.p);
        HIP_OK(hipMemsetAsync(kept.p,0xff,row_words*sizeof(float),st.stream)); // NaN wherever recall fails to write
        gdp_detail::recall<<<gdp_detail::token_grid,256,0,st.stream>>>(
            reinterpret_cast<const float4*>(memo.bank+size_t(slot)*row_words),reinterpret_cast<float4*>(kept.p),
            reinterpret_cast<float4*>(kept.p+decay_at),reinterpret_cast<float4*>(kept.p+beta_at),
            reinterpret_cast<float4*>(kept.p+gate_at));
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(st.stream));
        HIP_OK(hipMemcpy(want.data(),fresh.p,row_words*sizeof(float),hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got.data(),kept.p,row_words*sizeof(float),hipMemcpyDeviceToHost));
        for(int i=0;i<row_words;++i) {
            if(!std::isfinite(want[i])) throw std::runtime_error("nonfinite reference projection");
            if(!std::memcmp(&want[i],&got[i],sizeof(float))) continue;
            const char* part=i<gdp_detail::nq ? "q" : i<gdp_detail::nq+gdp_detail::nk ? "k" : i<decay_at ? "v" :
                             i<beta_at ? "decay" : i<gate_at ? "beta" : "gate";
            std::fprintf(stderr,"%s: id=%d slot=%d %s word=%d fresh=%a kept=%a\n",when,id,slot,part,i,want[i],got[i]);
            throw std::runtime_error("kept row differs from its projection");
        }
        ++rows;
    }
    if(!rows) throw std::runtime_error("no kept rows to check");
    std::printf("%s: %d kept rows bitwise equal to fresh one-row projections\n",when,rows);
}

// What prefill left in the bank. Every arm starts from it, so no arm profits
// from IDs that an earlier one decoded.
struct Kept {
    TokenRows index; // host metadata; its pointers are the live ones
    std::vector<float> rows=std::vector<float>(size_t(TokenRows::slots)*row_words);
    explicit Kept(Stage& st): index(*st.memo) {
        st.select();
        index.hits=index.fills=0;
        HIP_OK(hipMemcpy(rows.data(),index.bank,rows.size()*sizeof(float),hipMemcpyDeviceToHost));
    }
    void restore(Stage& st) const {
        st.select();
        *st.memo=index;
        HIP_OK(hipMemcpy(index.bank,rows.data(),rows.size()*sizeof(float),hipMemcpyHostToDevice));
    }
};
void reset(Session& s,int base,unsigned mode,const Kept& kept) {
    d13::mode()=mode;
    s.rewind(base);
    if(int(s.tokens.size())!=base) throw std::runtime_error("lost the prompt checkpoint");
    s.draft->reset_policy();
    s.committed().lexical_window();
    kept.restore(*s.stages[0]);
}

struct Arm {const char* name; unsigned mode;};
struct Cycle {
    int id;
    std::array<int,3> next;
    uint64_t target,draft; // hidden of this ID; last input of the draft head
    bool steady;
};
struct Run {
    std::vector<Cycle> cycles;
    std::string target,draft;
    Times hit,miss;
    double p3[7]={},rs[6]={};
    long p3n=0,rsn=0;
    size_t hits=0,fills=0;
};
uint64_t bits(const float* p) { // locates a difference; D and J prove equality
    uint64_t h=1469598103934665603ull,w;
    for(int i=0;i<width;i+=2) {
        std::memcpy(&w,p+i,sizeof(w));
        h=(h^w)*1099511628211ull;
    }
    return h;
}
Run decode(Session& s,int base,int count,unsigned mode,const Kept& kept) {
    reset(s,base,mode,kept);
    std::fill(std::begin(s.p3),std::end(s.p3),0.); s.p3n=0;
    std::fill(std::begin(s.rs),std::end(s.rs),0.); s.rsn=0;
    Run r;
    r.cycles.reserve(count);
    for(int i=0;i<count;++i) {
        const int id=s.sample(0,1,0,7,0);
        const bool steady=s.tentative==id && s.tentative2>=0;
        const auto t0=Clock::now();
        s.decode(id,false);
        (steady ? r.hit : r.miss).v.push_back(since(t0));
        r.cycles.push_back({id,{s.tentative,s.tentative2,s.sibling},bits(s.previous),bits(s.draft_head->pinned),steady});
    }
    r.target=s.state_digest();
    r.draft=s.state_digest(true);
    std::copy_n(s.p3,7,r.p3); std::copy_n(s.rs,6,r.rs);
    r.p3n=s.p3n; r.rsn=s.rsn;
    r.hits=s.stages[0]->memo->hits; r.fills=s.stages[0]->memo->fills;
    return r;
}
void same(const Run& want,const Run& got,const char* arm,int base) {
    auto text=[](bool equal) {return equal ? "equal" : "DIFFERS";};
    for(size_t i=0;i<want.cycles.size();++i) {
        const auto &a=want.cycles[i], &b=got.cycles[i];
        if(a.id==b.id && a.next==b.next && a.target==b.target && a.draft==b.draft) continue;
        std::fprintf(stderr,"%s: first difference at cycle %zu, position %zu (%s): id %d/%d, target hidden %s, "
                     "draft hidden %s, proposals %d %d %d / %d %d %d\n",arm,i,base+i,a.steady?"hit":"miss",a.id,b.id,
                     text(a.target==b.target),text(a.draft==b.draft),a.next[0],a.next[1],a.next[2],b.next[0],b.next[1],b.next[2]);
        throw std::runtime_error("trajectory drift");
    }
    if(want.target!=got.target || want.draft!=got.draft) {
        std::fprintf(stderr,"%s: every cycle equal, D %s, J %s\n",arm,text(want.target==got.target),text(want.draft==got.draft));
        throw std::runtime_error("state drift");
    }
}

// Stage 0 by itself at fixed IDs: released, row kept, and ID seen first.
void alone(Session& s,const Tokens& ids,int base,const Kept& kept) {
    auto& st=*s.stages[0];
    auto& memo=*st.memo;
    constexpr int kinds=3;
    const char* names[kinds]={"stock","kept","new ID"};
    const int rows=std::min(48,int(ids.size()));
    Times t[kinds];
    std::vector<float> want;
    for(int round=0;round<4;++round) for(int j=0;j<kinds;++j) {
        const int a=round&1 ? kinds-1-j : j;
        reset(s,base,a ? d13::token : 0u,kept);
        st.select();
        if(a==1) for(int k=0;k<rows;++k) {
            const auto row=memo.find(ids[k]);
            if(!row.ready) project_row(st,ids[k],row.raw);
        }
        std::vector<float> got(size_t(rows)*wide);
        for(int k=0;k<rows;++k) {
            const int pos=base+k;
            if(a==2) memo.clear();
            const size_t hits=memo.hits, fills=memo.fills;
            const auto t0=Clock::now();
            st.step(&ids[k],pos,1,nullptr,s.slot_edge(0,pos),true);
            t[a].v.push_back(1000*since(t0));
            if(memo.hits-hits!=size_t(a==1) || memo.fills-fills!=size_t(a==2)) throw std::runtime_error("wrong stage-0 path");
            std::copy_n(s.slot_edge(0,pos),wide,got.data()+size_t(k)*wide);
            s.tokens.push_back(ids[k]); // makes the next reset restore the state
        }
        if(want.empty()) want=got;
        else if(std::memcmp(want.data(),got.data(),got.size()*sizeof(float)))
            throw std::runtime_error(std::string("stage-0 residual differs: ")+names[a]);
    }
    std::printf("stage 0 alone at %d, median us:",base);
    for(int a=0;a<kinds;++a) std::printf(" %s %.1f",names[a],t[a].median());
    std::puts("");
}

int probe(int argc,char** argv) {
    if(argc<2 || argc>5) throw std::runtime_error("usage: nemo-token H5.gguf [PROMPT [IDS [FILE]]]");
    if(!mi50_plan() || !use_mtp) throw std::runtime_error("set NEMO_DECODE_PLAN=mi50 NEMO_MTP=1");
    const int base=argc>2 ? std::stoi(argv[2]) : 8192, count=argc>3 ? std::stoi(argv[3]) : 512;
    if(base<336 || count<64 || base+count+16>500000) throw std::runtime_error("invalid PROMPT or IDS");
    Tokens prompt;
    if(argc==5) {
        std::ifstream in(argv[4]);
        for(int id;int(prompt.size())<base && in>>id;) {
            if(id<0 || id>=vocab) throw std::runtime_error("invalid prompt ID");
            prompt.push_back(id);
        }
        if(int(prompt.size())<base) throw std::runtime_error("FILE is shorter than PROMPT");
    } else for(int i=0;i<base;++i) prompt.push_back(1000+(i*7919ll)%100000);

    using d13::mtp;
    using d13::token;
    d13::mode()=mtp|token; // stage 0 allocates the bank; prefill fills it
    Model model(argv[1]);
    Session s(model,base+count+16);
    if(!s.pipe3 || !s.stages[0]->memo) throw std::runtime_error("requires the pipelined session");
    s.warmup();
    s.begin_prompt(prompt);
    while(!s.advance(prompt)) {}
    check_rows(s,"after prefill");
    const Kept kept(*s.stages[0]);

    const Run want=decode(s,base,count,0,kept); // untimed; also warms every stream
    Tokens ids;
    for(const auto& c:want.cycles) ids.push_back(c.id);
    alone(s,ids,base,kept);

    const Arm arms[]={{"stock",0},{"mtp",mtp},{"token",token},{"mtp+token",mtp|token}};
    constexpr int kinds=sizeof(arms)/sizeof(*arms), rounds=4;
    Run total[kinds];
    for(int round=0;round<rounds;++round) for(int j=0;j<kinds;++j) {
        const int a=round&1 ? kinds-1-j : j;
        const size_t before=s.draft->mtp.forked_runs;
        const Run r=decode(s,base,count,arms[a].mode,kept);
        same(want,r,arms[a].name,base);
        if((s.draft->mtp.forked_runs>before)!=bool(arms[a].mode&mtp) || (r.hits+r.fills>0)!=bool(arms[a].mode&token))
            throw std::runtime_error("arm did not run");
        if(!round && (arms[a].mode&token)) check_rows(s,arms[a].name); // rows that decode filled
        auto& sum=total[a];
        sum.hit.v.insert(sum.hit.v.end(),r.hit.v.begin(),r.hit.v.end());
        sum.miss.v.insert(sum.miss.v.end(),r.miss.v.begin(),r.miss.v.end());
        for(int i=0;i<7;++i) sum.p3[i]+=r.p3[i];
        for(int i=0;i<6;++i) sum.rs[i]+=r.rs[i];
        sum.p3n+=r.p3n; sum.rsn+=r.rsn;
        sum.hits+=r.hits; sum.fills+=r.fills;
    }
    std::printf("decode %d+%d, %d rounds, equal IDs, hiddens, proposals, D and J\n",base,count,rounds);
    for(int a=0;a<kinds;++a) {
        const auto& r=total[a];
        std::printf("%-10s %.3f ms/ID | hit %.3f (median %.3f, n=%zu) | miss %.3f (median %.3f, n=%zu)",arms[a].name,
            (r.hit.sum()+r.miss.sum())/(rounds*count),r.hit.mean(),r.hit.median(),r.hit.v.size(),
            r.miss.mean(),r.miss.median(),r.miss.v.size());
        if(arms[a].mode&token) std::printf(" | rows kept %.1f%% of %zu passes",100.*r.hits/(r.hits+r.fills),r.hits+r.fills);
        std::puts("");
        if(!s.time_chain) continue;
        const double p=std::max(1l,r.p3n), q=std::max(1l,r.rsn);
        std::printf("  steady A %.3f/%.3f B %.3f/%.3f C draft %.3f S0 %.3f total %.3f\n",
            r.p3[0]/p,r.p3[1]/p,r.p3[2]/p,r.p3[3]/p,r.p3[4]/p,r.p3[5]/p,r.p3[6]/p);
        std::printf("  restart S0 %.3f S1 %.3f S2 %.3f S3 %.3f head %.3f total %.3f\n",
            r.rs[0]/q,r.rs[1]/q,r.rs[2]/q,r.rs[3]/q,r.rs[4]/q,r.rs[5]/q);
    }
    return 0;
}
} // namespace

int main(int argc,char** argv) try {
    return probe(argc,argv);
} catch(const std::exception& e) {
    std::fprintf(stderr,"nemo-token: %s\n",e.what());
    return 1;
}
