// Symbolic HIP runtime: runs the real host code of strata-nemo without a GPU.
// A buffer holds one 64-bit word per logical row: hash of everything it was
// computed from, plus the newest position (KV row) and a draft flag. Kernels
// combine words, so a stale read, a wrong bank or a missing event changes the
// trajectory hash. Hardware queues block in order as in ROCclr: streams share
// them beyond GPU_MAX_HW_QUEUES. No numerics and no timing claims.
#include <hip/hip_runtime.h>
#include <cxxabi.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <dlfcn.h>
#include <atomic>
#include <csignal>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>
using u64=uint64_t; using std::string;
namespace {
constexpr int W3=9216, W1=3072, PICKS=10;
constexpr u64 FLAG=1ull<<19, POSM=FLAG-1;
// NEMO_SPLIT_GDP: gdp_k rows 3072.. carry their own weight tag and output word.
constexpr size_t K_BYTES=size_t(9216)*3264, K_TAIL=size_t(3072)*96*16, QKV_TAIL=6144;
[[noreturn]] void die(const string& s) { fprintf(stderr,"MOCK %s\n",s.c_str()); fflush(stderr); _Exit(70); }
u64 mix(u64 a,u64 b) { a^=b+0x9e3779b97f4a7c15ull+(a<<6)+(a>>2); a^=a>>31; a*=0xbf58476d1ce4e5b9ull; a^=a>>29; a*=0x94d049bb133111ebull; return a^(a>>32); }
struct Alloc { size_t n; int dev; bool weight=false; }; // dev -1: pinned host
std::mutex mem_lock; std::map<char*,Alloc> mem;
std::atomic<bool> loading{true}; std::atomic<long> launches[4], waits_far{0}, copies{0};
thread_local int cur=0;
std::pair<char*,Alloc*> find(const void* p) {
    auto it=mem.upper_bound((char*)p); if (it==mem.begin()) return {nullptr,nullptr}; --it;
    return (char*)p<it->first+it->second.n ? std::make_pair(it->first,&it->second) : std::make_pair((char*)nullptr,(Alloc*)nullptr);
}
struct Signal { std::mutex m; std::condition_variable c; bool done=false; int dev=0;
    void set() { { std::lock_guard<std::mutex> g(m); done=true; } c.notify_all(); }
    void wait() { std::unique_lock<std::mutex> g(m); c.wait(g,[&]{return done;}); } };
struct Queue { // one hardware queue
    int dev, refs=0; std::mutex m; std::condition_variable c; std::deque<std::function<void()>> q; std::thread t;
    explicit Queue(int d):dev(d) { t=std::thread([this]{ for (;;) { std::function<void()> f; { std::unique_lock<std::mutex> g(m); c.wait(g,[&]{return !q.empty();}); f=std::move(q.front()); q.pop_front(); } f(); } }); t.detach(); }
    void push(std::function<void()> f) { { std::lock_guard<std::mutex> g(m); q.push_back(std::move(f)); } c.notify_one(); }
};
std::mutex queue_lock; std::vector<Queue*> pool[4];
int max_queues() { static int n=[]{ auto p=getenv("GPU_MAX_HW_QUEUES"); return p?atoi(p):4; }(); return n; }
Queue* acquire(int d) {
    std::lock_guard<std::mutex> g(queue_lock); auto& v=pool[d];
    if ((int)v.size()<max_queues()) { for (auto q:v) if (!q->refs) { ++q->refs; return q; } v.push_back(new Queue(d)); ++v.back()->refs; return v.back(); }
    auto b=v[0]; for (auto q:v) if (q->refs<b->refs) b=q; ++b->refs; return b;
}
struct Stream { int dev; Queue* q; };
struct Event { int dev; std::shared_ptr<Signal> s; std::mutex m; };
Stream* S(hipStream_t s) { static Stream* def[4]={}; static std::mutex m; if (s) return (Stream*)s;
    std::lock_guard<std::mutex> g(m); if (!def[cur]) def[cur]=new Stream{cur,acquire(cur)}; return def[cur]; }
void jitter() { // uneven delays shake out missing dependencies
    static const int seed=getenv("MOCK_SEED")?atoi(getenv("MOCK_SEED")):1; static std::atomic<int> k{0};
    thread_local std::mt19937 r(seed*7919+k++); unsigned x=r()%64;
    if (x<4) std::this_thread::sleep_for(std::chrono::microseconds(20+r()%200)); else if (x<20) std::this_thread::yield();
}
struct Kernel { string name; std::vector<string> type; };
std::map<const void*,Kernel> kernels;
u64 ld(const void* p) { u64 v; memcpy(&v,p,8); return v; }
void st(void* p,u64 v) { memcpy(p,&v,8); }
bool is_weight(const void* p) { std::lock_guard<std::mutex> g(mem_lock); auto a=find(p); return a.second && a.second->weight; }
struct Acc { u64 h; u64 pos=0; Acc(const string& n) { h=1469598103934665603ull; for (char c:n) h=(h^(unsigned char)c)*1099511628211ull; }
    void w(const void* p) { h=mix(h,ld(p)); }                 // weight tag: content only
    void v(u64 x) { h=mix(h,x); pos=(std::max(pos&POSM,x&POSM))|((pos|x)&FLAG); }
    void r(const void* p) { if (!p) return; if (is_weight(p)) w(p); else v(ld(p)); }
    void n(long x) { h=mix(h,x); }
    u64 out(int j=0) const { return (mix(h,j+1)&~((1ull<<20)-1))|pos; } };
std::vector<int> tape; double accept_rate=.62; unsigned tape_seed=1; FILE* trace=nullptr; std::mutex trace_lock;
std::map<const void*,std::vector<u64>> encoded; std::map<const void*,std::pair<const char*,int>> groups; std::mutex side_lock;
int predicted(u64 v) {
    size_t p=v&POSM; bool d=v&FLAG; size_t at=p+(d?2:1); if (at>=tape.size()) return 200000;
    if (!d) return tape[at];
    return (mix(tape_seed,at)%10000)<accept_rate*10000 ? tape[at] : 190000+int(at%5000);
}
struct Best { float score; int id; };
struct Arg { void* p; double f; long i; };
thread_local const Kernel* running=nullptr; thread_local const std::vector<Arg>* with=nullptr; thread_local dim3 grid_now;
void crash(int) { if (running) { fprintf(stderr,"MOCK fault in %s grid %u %u %u\n",running->name.c_str(),grid_now.x,grid_now.y,grid_now.z); for (auto& x:*with) { auto m=find(x.p); fprintf(stderr,"  %p i=%ld in %p+%zu card %d\n",x.p,x.i,m.first,m.second?m.second->n:0,m.second?m.second->dev:-9); } } fflush(stderr); _Exit(71); }
void execute(const Kernel& k,const std::vector<Arg>& a,dim3 g,int dev) {
    running=&k; with=&a; grid_now=g;
    const string& s=k.name; auto P=[&](int i){return (char*)a[i].p;}; auto F=[&](int i,size_t n){return (float*)a[i].p+n;};
    auto base=[&](const string& x){ return s.compare(0,x.size(),x)==0 && (s.size()==x.size() || s[x.size()]=='<'); };
    auto tmpl=[&](const char* x){ return s.find(x)!=string::npos; };
    if (base("split_mx")||base("split_pairs")||base("prepare_wide")) return;
    if (base("relay")) { memcpy(a[0].p,a[1].p,size_t(a[2].i)*16); return; }
    if (base("embedding")) { if (loading.exchange(false)) { std::lock_guard<std::mutex> l(mem_lock); long u[5]={}; for (auto& m:mem) u[m.second.dev+1]+=m.second.n; fprintf(stderr,"MOCK allocated MiB cards %ld %ld %ld %ld pinned %ld\n",u[1]>>20,u[2]>>20,u[3]>>20,u[4]>>20,u[0]>>20); } for (unsigned t=0;t<g.y;++t) { Acc c("embed"); c.n(((int*)a[1].p)[t]); st(F(2,t*W3),c.out()); } return; }
    if (base("unpack_rows")) { for (unsigned t=0;t<g.x*256/W1;++t) { Acc c("unpack"); c.w(P(0)+t*3264); st(F(1,t*W1),c.out()); } return; }
    if (base("wide_norm")) { for (unsigned t=0;t<g.x;++t) { Acc c("norm"); c.r(F(0,t*W3)); Acc d=c; c.w(P(1)); c.w(P(2)); st(F(3,t*W1),c.out()); if (a[4].p) { d.w(P(4)); d.w(P(5)); st(F(6,t*W1),d.out()); } } return; }
    if (base("update")||base("update_route")||base("update_norm")) { // canonical: residual, then norm of the result
        const bool fused=base("update_norm"), plain=base("update"); const char* routed=plain?nullptr:P(2); const int wr=plain?2:3;
        for (unsigned t=0;t<(plain?g.y:1);++t) { Acc c("blend"); c.r(F(0,t*W3)); Acc u("sum"); u.r(F(1,t*W1)); if (routed) u.r(routed); c.v(routed?u.out():ld(F(1,t*W1))); c.w(P(wr)); c.w(P(wr+1)); st(F(0,t*W3),c.out()); }
        if (fused) { Acc c("norm"); c.r(P(0)); Acc d=c; c.w(P(5)); c.w(P(6)); st(P(7),c.out()); if (a[8].p) { d.w(P(8)); d.w(P(9)); st(P(10),d.out()); } } return; }
    // One launch, two steps: the host must predict the ticket and the count the second step waits for.
    auto phase=[&](char* words,long first,long target,unsigned jobs,unsigned groups) { unsigned* w=(unsigned*)words; if (w[0]!=(unsigned)first) die(s+" first ticket"); w[0]+=jobs; w[64]+=groups; if (w[64]!=(unsigned)target) die(s+" step target"); };
    if (base("fused_step")) { // NEMO_GDP_CHAIN: words of prepare + quad_step (+ q8); qkv, decay and beta stay raw
        Acc c("hist"); c.r(P(12)); c.r(P(7)); c.r(F(7,QKV_TAIL)); const u64 hist=c.out(); Acc p("prep"); p.v(hist); p.w(P(0)); u64 g_[2]; for (int j:{5,6}) { Acc e("gate"); e.r(P(j+3)); g_[j-5]=e.out(j); }
        Acc t("state"); t.r(P(10)); t.v(p.out()); t.v(g_[0]); t.v(g_[1]); st(P(11),t.out()); st(P(13),hist); Acc n("gn"); n.v(t.out(1)); n.r(P(5)); n.w(P(6)); st(P(14),n.out());
        if (tmpl("<true")) { phase(P(17),a[18].i,a[19].i,g.x,24); Acc q("q8"); q.w(P(15)); q.r(P(14)); st(P(16),q.out()); } return; }
    if (base("project_heads")) { // NEMO_GDP_HEADS: words of project<0> + prepare + quad_step; qkv, decay and beta stay raw
        Acc c("gdp"); for (int j=0;j<6;++j) c.w(P(j)); c.r(P(6)); for (int j=0;j<4;++j) st(P(7+j),c.out(j)); Acc d("q8"); d.w(P(1)+K_TAIL); d.r(P(6)); st(F(7,QKV_TAIL),d.out());
        Acc h("hist"); h.r(P(19)); h.r(P(7)); h.r(F(7,QKV_TAIL)); const u64 hist=h.out(); Acc p("prep"); p.v(hist); p.w(P(11)); u64 z[2]; for (int j:{5,6}) { Acc e("gate"); e.r(P(j+3)); z[j-5]=e.out(j); }
        Acc t("state"); t.r(P(17)); t.v(p.out()); t.v(z[0]); t.v(z[1]); st(P(18),t.out()); st(P(20),hist); Acc n("gn"); n.v(t.out(1)); n.r(P(10)); n.w(P(16)); st(P(21),n.out()); return; }
    if (base("up_down")) { phase(P(5),a[6].i,a[7].i,g.x,512); Acc c("q8"); c.w(P(0)); c.r(P(2)); Acc d("act"); d.v(c.out()); st(P(3),d.out()); Acc e("q8"); e.w(P(1)); e.r(P(3)); st(P(4),e.out()); return; }
    if (base("tail_coefficients")) { st(P(2),ld(P(0))); st(P(2)+8,ld(P(1))); return; } // tags of write and retain
    if (base("project_norm")) { // NEMO_TAIL_NORM: words of q8 + update_norm; the projection row itself is never stored
        Acc q("q8"); q.w(P(0)); q.r(P(1)); u64 u=q.out(); if (a[3].p) { Acc c("sum"); c.v(u); c.r(P(3)); u=c.out(); }
        Acc b("blend"); b.r(P(2)); b.v(u); b.w(P(4)); b.w(P(4)+8); st(P(2),b.out());
        Acc c("norm"); c.r(P(2)); Acc d=c; c.w(P(5)); c.w(P(6)); st(P(7),c.out()); if (a[8].p) { d.w(P(8)); d.w(P(9)); st(P(10),d.out()); } return; }
    if (base("add_route")) { for (unsigned t=0;t<g.x*256/W1;++t) { Acc u("sum"); u.r(F(1,t*W1)); u.r(F(0,t*W1)); st(F(1,t*W1),u.out()); } return; }
    if (base("activate_rows")) { for (unsigned t=0;t<g.x*256/4096;++t) { Acc c("act"); c.r(F(0,t*4096)); st(F(0,t*4096),c.out()); } return; }
    if (base("encode")) { std::vector<u64> v(a[2].i); for (long i=0;i<a[2].i;++i) v[i]=ld(F(0,i*32)); std::lock_guard<std::mutex> l(side_lock); encoded[a[1].p]=std::move(v); return; }
    if (base("batch")) { long B=a[3].i,M=a[4].i,n=a[5].i; std::vector<u64> v; { std::lock_guard<std::mutex> l(side_lock); v=encoded[a[1].p]; } if ((long)v.size()<n*B) die("batch without encode");
        for (long t=0;t<n;++t) { Acc c("q8"); c.w(P(0)); c.v(v[t*B]); st(F(2,t*M),c.out()); } return; }
    if (base("panel")) { int T,K; if (sscanf(s.c_str(),"panel<%d, %d",&T,&K)!=2) die(s); long M=a[3].i; for (long t=0;t<a[4].i;++t) { Acc c("q8"); c.w(P(0)); c.r(F(1,t*K*32)); st(F(2,t*M),c.out()); } return; }
    if (base("prefetch")) { Acc c("q8"); c.w(P(0)); c.r(P(1)); if (tmpl("Activated")) { Acc d("act"); d.v(c.out()); st(P(2),d.out()); } else st(P(2),c.out()); return; }
    if (base("gate_logits")||base("gate_logits_tile")) { long n=base("gate_logits")?g.y:a[3].i; for (long t=0;t<n;++t) { Acc c("gate"); c.w(P(0)); c.r(F(1,t*W1)); st(F(2,t*512),c.out()); } return; }
    auto pick=[&](u64 logits,const void* bias,void* ids,void* weights) { Acc c("pick"); c.v(logits); c.w(bias); st(ids,c.out(0)); st(weights,c.out(1)); };
    if (base("select_experts")) { for (unsigned t=0;t<g.x;++t) pick(ld(F(0,t*512)),P(1),F(2,t*PICKS),F(3,t*PICKS)); return; }
    if (base("route_raw")) { Acc c("gate"); c.w(P(0)); c.r(P(1)); st(P(2),c.out()); pick(c.out(),P(3),P(4),P(5)); return; }
    if (base("pack")) { int B; sscanf(s.c_str(),"pack<%d",&B); for (unsigned t=0;t<g.x*64/(B*32);++t) { Acc c("pack"); c.r(F(0,t*B*32)); st(P(1)+t*B*68,c.out()); } return; }
    auto expert=[&](bool up,const char* w,const char* ids,const char* packed,float* y,int token,int slot) { Acc c(up?"mx_up":"mx_down"); c.w(w); c.r(ids+token*PICKS*4); c.r(packed+size_t(up?token:slot)*(up?24:128)*68); c.n(slot-token*PICKS); st(y+size_t(slot)*(up?4096:768),c.out()); };
    if (base("project_rows")||(base("project")&&a.size()==4)) { const bool up=tmpl("<true"); for (unsigned z=0;z<(base("project")?g.z:1);++z) for (int j=0;j<PICKS;++j) expert(up,P(0),P(1),P(2),F(3,0),z,z*PICKS+j); return; }
    if (base("mx_group_tiles")) { std::lock_guard<std::mutex> l(side_lock); groups[a[3].p]={P(0),int(a[4].i)}; return; }
    if (base("mx_ws_up")||base("mx_ws_down")) { std::pair<const char*,int> q; { std::lock_guard<std::mutex> l(side_lock); q=groups[a[2].p]; } if (!q.first) die("mx without groups"); for (int j=0;j<q.second;++j) expert(base("mx_ws_up"),P(0),q.first,P(4),F(5,0),j/PICKS,j); return; }
    if (base("mix_norm")) { for (unsigned t=0;t<g.x;++t) { Acc c("mix"); for (int j=0;j<PICKS;++j) c.r(F(0,(t*PICKS+j)*768)); c.r(F(1,t*PICKS)); c.w(P(2)); st(F(3,t*768),c.out()); } return; }
    if (base("project")&&a.size()==11) { // GDP input: <0> also computes the K tail, else a helper's prefetch must
        Acc c("gdp"); for (int j=0;j<6;++j) c.w(P(j)); c.r(P(6)); for (int j=0;j<4;++j) st(P(7+j),c.out(j));
        if (tmpl("<0>")) { Acc d("q8"); d.w(P(1)+K_TAIL); d.r(P(6)); st(F(7,QKV_TAIL),d.out()); } return; }
    if (base("prepare")) { // GDP
        if (tmpl("<true")) { long n=g.y; u64 chain=ld(P(1)); for (long t=0;t<n;++t) { Acc c("hist"); c.v(chain); c.v(ld(F(9,t*W1))); c.v(ld(F(9,n*W1+t*3*W1))); chain=c.out(); Acc d("prep"); d.v(chain); d.w(P(2)); st(F(0,t*16896),d.out()); for (int j:{5,6}) { Acc e("gate"); e.r(F(j,t*(j==5?24:72))); st(F(j,t*(j==5?24:72)),e.out(j)); } } return; }
        Acc c("hist"); c.r(P(1)); c.r(P(0)); c.r(F(0,QKV_TAIL)); st(a[tmpl("true")?10:1].p,c.out()); Acc d("prep"); d.v(c.out()); d.w(P(2)); st(P(0),d.out()); for (int j:{5,6}) { Acc e("gate"); e.r(P(j)); st(P(j),e.out(j)); } return; }
    if (base("finish_history")) { long n=a[2].i; u64 chain=ld(P(0)); for (long t=0;t<n;++t) { Acc c("hist"); c.v(chain); c.v(ld(F(1,t*W1))); c.v(ld(F(1,n*W1+t*3*W1))); chain=c.out(); } st(P(0),chain); return; }
    if (base("recur")) { u64 x=ld(P(0)); for (long t=0;t<a[5].i;++t) { Acc c("state"); c.v(x); c.r(F(1,t*16896)); c.r(F(2,t*24)); c.r(F(3,t*72)); x=c.out(); st(F(4,t*1536),c.out(1)); } st(P(0),x); return; }
    if (base("quad_step")||base("head_step")) { Acc c("state"); c.r(P(0)); c.r(P(1)); c.r(P(2)); c.r(P(3)); st(P(5),c.out()); Acc d("gn"); d.v(c.out(1)); d.r(P(6)); d.w(P(7)); st(P(4),d.out()); return; }
    if (base("gate_norm")) { for (unsigned t=0;t<g.x/24;++t) { Acc d("gn"); d.r(F(0,t*1536)); d.r(F(1,t*1536)); d.w(P(2)); st(F(0,t*1536),d.out()); } return; }
    auto at=[&](Acc& c,u64 pos) { c.pos=(c.pos&FLAG)|std::max(c.pos&POSM,pos); };
    if (base("store")) { const long cs=tmpl("<true")?132:256; char* b; { std::lock_guard<std::mutex> l(mem_lock); b=find(a[5].p).first; }
        for (unsigned t=0;t<g.y;++t) { const u64 pos=((float*)a[5].p-(float*)b)/cs+t; Acc c("kv"); c.r(F(0,t*256)); c.r(F(1,t*256)); at(c,pos); st(F(5,t*cs),c.out());
            if (g.x>4) { Acc d("idx"); d.r(F(2,t*128)); d.w(P(3)); d.w(P(4)); at(d,pos); st(F(6,t*64),d.out()); } } return; } // a grid of four leaves the index alone
    if (base("attend")) { const bool many=tmpl("<true,"); const long cs=tmpl("true>")?132:256; for (unsigned t=0;t<(many?g.y:1);++t) { Acc c("attn"); c.r(F(0,t*4096)); for (long i=0;i<a[2].i+long(t);++i) c.r(F(1,i*cs)); st(F(4,t*4096),c.out()); st(F(3,size_t(t)*16*g.z*258),c.out()); } return; }
    if (base("merge")) { for (unsigned t=0;t<g.y;++t) st(F(2,t*4096),ld(F(0,size_t(t)*16*a[1].i*258))); return; }
    // ---- sparse DSA. A selection word carries its row count, so attention
    // hashes every cache row it might gather, including the newest one.
    auto matrix=[&](const char* w,const void* x) { Acc c("q8"); c.w(w); c.r(x); return c.out(); };
    auto scores=[&](unsigned t,long n,float* keys) { Acc c("score"); for (long i=0;i<n;++i) c.r(F(0,i*64)); c.r(F(1,t*512)); c.r(F(2,t*4)); c.pos=(c.pos&FLAG)|u64(n-1); st(keys,c.out()); };
    auto select=[&](const void* keys,long n,void* ids) { Acc c("sel"); c.r(keys); c.pos=(c.pos&FLAG)|u64(n-1); st(ids,c.out()); };
    if (base("norm_query")) { for (unsigned t=0;t<g.x;++t) { Acc c("nq"); c.r(F(0,t*W1)); c.w(P(1)); c.w(P(2)); st(F(3,t*W1),c.out()); } return; }
    if (base("project")&&a.size()==13) { const long rows=long(g.x)*16; st(F(8,0),matrix(P(0),P(6))); st(F(8,256),matrix(P(1),P(6))); st(P(9),matrix(P(2),P(6)));
        if (rows>640) st(P(10),matrix(P(3),P(6))); if (rows>4736) { st(P(11),matrix(P(4),P(7))); st(P(12),matrix(P(5),P(6))); } return; }
    if (base("index_front")) { char* b; { std::lock_guard<std::mutex> l(mem_lock); b=find(a[11].p).first; } const u64 raw=matrix(P(0),P(3)); st(P(8),raw);
        Acc c("nq"); c.r(P(3)); c.w(P(4)); c.w(P(5)); Acc q("q8"); q.w(P(1)); q.v(c.out()); st(P(9),q.out()); st(P(10),matrix(P(2),P(3)));
        Acc d("idx"); d.v(raw); d.w(P(6)); d.w(P(7)); at(d,((float*)a[11].p-(float*)b)/64); st(P(11),d.out()); return; }
    if (base("score")) { for (unsigned t=0;t<g.x;++t) scores(t,a[4].i+t,F(3,size_t(t)*g.y*32)); return; }
    if (base("score_tiled")) { for (long t=0;t<a[5].i;++t) scores(t,a[4].i+t,F(3,t*a[6].i)); return; }
    if (base("resident")) { select(P(0),a[1].i,P(2)); return; }
    // NEMO_DSA_SELECT: words of score + resident. The counters and the edge list carry the
    // tag of the scores they came from; a stale or uncleared one stops the run.
    if (base("score_count")) { if (ld(P(4))) die("score_count: counters not cleared"); scores(0,a[6].i,F(3,0)); st(P(4),ld(P(3))); return; }
    if (base("rank_gather")) { if (ld(P(2))!=ld(P(0))) die("rank_gather: counters of other scores"); st(P(5),ld(P(0))); return; }
    if (base("rank_place")) { if (ld(P(4))!=ld(P(0))) die("rank_place: edge keys of other scores"); st(P(5),0); select(P(0),a[1].i,P(6)); return; }
    if (base("compact")&&a.size()==6) { static const long top=getenv("MOCK_TOP")?atol(getenv("MOCK_TOP")):2048; if (tmpl("<true")) for (unsigned t=0;t<g.y;++t) select(F(0,t*a[5].i),a[1].i+t,F(4,t*top)); return; }
    if (base("histogram")||base("prefix")||(base("choose")&&a.size()==4)) return; // compact<true> stands for the radix passes
    if (base("attend_mqa")) { const long cs=tmpl("<true")?132:256; for (unsigned t=0;t<g.z;++t) { const u64 ids=ld(F(2,size_t(t)*g.y*32)); Acc c("attn"); c.r(F(0,t*4096)); c.v(ids); for (u64 i=0;i<=(ids&POSM);++i) c.r(F(1,i*cs)); st(F(3,size_t(t)*16*g.y*258),c.out()); } return; }
    if (base("pair_norm")) { for (unsigned t=0;t<g.x/2;++t) { Acc c("pair"); c.r(F(0,t*W1)); c.r(F(1,t*W1)); c.w(P(2)); c.w(P(3)); c.pos|=FLAG; st(F(4,t*2*W1),c.out()); } return; }
    if (base("row_norm")) { for (unsigned t=0;t<g.x;++t) { Acc c("rown"); c.r(F(0,t*W1)); if (a[3].p) { c.r(F(3,t*W1)); st(F(3,t*W1),c.out(1)); } c.w(P(1)); st(F(2,t*W1),c.out()); } return; }
    if (base("ramp_input")) { for (unsigned t=0;t<g.x*256/W3;++t) { Acc c("ramp"); c.r(F(0,t*W3)); c.w(P(2)); c.n(std::min<long>(128,a[3].i+t-64)); st(F(0,t*W3),c.out()); if (a[1].p) st(F(1,t*W3),c.out(1+int(a[5].f))); } return; }
    if (base("route_response")) { for (unsigned t=0;t<g.x*256/W1;++t) { Acc c("resp"); c.r(F(0,t*W3)); c.r(F(1,t*W1)); c.r(F(2,t*W1)); c.w(P(3)); st(F(0,t*W3),c.out()); } return; }
    // ---- heads: real logit arrays, 50 at the scripted ID of this quarter, else 0
    if (base("streamed")||base("tiled")||base("rows")) { const u64 v=ld(P(2)), w=ld(P(0)); const bool full=(w>>16)==0x4e454d4f4844ull; const int id=predicted(v), q=full?w&3:9; float* y=F(3,0);
        memset(y,0,size_t(g.x)*16*4); if (q==id/65536) y[id%65536]=50; // the lexical half never wins
        if (!(v&FLAG) && q==0 && trace) { std::lock_guard<std::mutex> l(trace_lock); fprintf(trace,"%llu %016llx\n",(unsigned long long)(v&POSM),(unsigned long long)v); } return; }
    auto scan=[&](const float* x,int n){ for (int i=0;i<n;++i) if (x[i]==50.f) return i; return -1; };
    auto top=[&](const char* x,int& local){ local=scan((const float*)x,65536); const bool in=local>=0; if (!in) local=0; return in; };
    if (base("reduce")) { const int i=scan(F(0,0),g.x*1024); ((Best*)a[1].p)[0]={i<0?-20.f:20.f,i<0?0:i}; return; }
    if (base("finish")||base("finish_pair")) { const bool pair=base("finish_pair"); Best* o=(Best*)a[pair?2:1].p; o[0]=*(Best*)a[pair?1:0].p; if (pair) o[1]={-30.f,1}; return; }
    if (base("shortlist")) { const int K=s[10]-'0', tiles=g.x*4; int id; const bool in=top(P(0),id); Best* o=(Best*)a[1].p; for (int b=0;b<tiles;++b) { for (int j=0;j<K;++j) o[b*K+j]={-50.f-j,int(a[2].i)+(id+1+b*K+j)%65536}; if (tmpl("true")) ((double*)(o+tiles*K))[b]=1; } if (in) { o[0]={20.f,int(a[2].i)+id}; o[1].score=18.f; } return; }
    if (base("masses")) { int id; const bool in=top(P(0),id); double* o=(double*)a[1].p; for (unsigned b=0;b<g.x*4;++b) o[b]=in&&int(b)==id/256?1.:1e-15; return; }
    if (base("choose")&&k.type.size()==7) { char* b; { std::lock_guard<std::mutex> l(mem_lock); b=find(a[0].p).first; } int id; const bool in=top(b,id); const long tile=((float*)a[0].p-(float*)b)/256; *(int*)a[1].p=in&&tile==id/256?id%256:256; return; }
    if (base("summarize")) { struct Tile { double lo[3],hi[3]; float score; int id; }; int id; const bool in=top(P(0),id); Tile* o=(Tile*)a[1].p; for (unsigned b=0;b<g.x*4;++b) { o[b]={}; const bool me=in&&int(b)==id/256; o[b].score=me?20.f:-50.f; o[b].id=int(a[2].i)+(me?id:int(b*256)); } return; }
    // generic: const pointers in, other pointers out
    Acc c(s); for (size_t i=0;i<a.size();++i) { if (k.type[i].find('*')==string::npos) c.n(a[i].i); else if (k.type[i].find("const*")!=string::npos) c.r(a[i].p); }
    int j=0; for (size_t i=0;i<a.size();++i) if (k.type[i].find('*')!=string::npos && k.type[i].find("const*")==string::npos && a[i].p) st(a[i].p,c.out(j++));
}
thread_local struct { dim3 g,b; size_t sh; hipStream_t s; } call;
void* reserve(size_t n) { void* p=mmap(nullptr,(n+8191)&~size_t(4095),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0); if (p==MAP_FAILED) die("mmap"); return p; }
void init() { static std::once_flag f; std::call_once(f,[]{ signal(SIGSEGV,crash); signal(SIGBUS,crash); if (auto p=getenv("MOCK_TAPE")) { FILE* t=fopen(p,"r"); if (!t) die("tape"); int x; while (fscanf(t,"%d",&x)==1) tape.push_back(x); fclose(t); }
    if (auto p=getenv("MOCK_ACCEPT")) accept_rate=atof(p); if (auto p=getenv("MOCK_TAPE_SEED")) tape_seed=atoi(p); if (auto p=getenv("MOCK_TRACE")) { trace=fopen(p,"w"); setvbuf(trace,nullptr,_IOLBF,0); } }); }
void copy(void* d,const void* s,size_t n) { if (loading && n>65536) { memcpy(d,s,4096); if (n==K_BYTES) memcpy((char*)d+K_TAIL,(const char*)s+K_TAIL,64); } else memcpy(d,s,n); ++copies; }
} // namespace
extern "C" {
void* __hipRegisterFatBinary(const void*) { static void* h[2]; init(); return h; }
void __hipUnregisterFatBinary(void*) {}
void __hipRegisterFunction(void*,const void* f,char*,const char* name,unsigned,void*,void*,void*,void*,int*) {
    int st_=0; char* d=abi::__cxa_demangle(name,nullptr,nullptr,&st_); if (st_) die(string("demangle ")+name); string s=d; free(d);
    // [void ]ns::name<..>(types)
    int depth=0; size_t open=string::npos; for (size_t i=0;i<s.size();++i) { if (s[i]=='<') ++depth; else if (s[i]=='>') --depth; else if (s[i]=='('&&!depth&&s.compare(i,6,"(anony")) { open=i; break; } }
    string head=s.substr(0,open), args=s.substr(open+1,s.rfind(')')-open-1); if (head.compare(0,5,"void ")==0) head=head.substr(5);
    depth=0; size_t cut=0; for (size_t i=0;i+1<head.size();++i) { if (head[i]=='<') ++depth; else if (head[i]=='>') --depth; else if (!depth&&head[i]==':'&&head[i+1]==':') cut=i+2; }
    Kernel k{head.substr(cut),{}}; depth=0; string t; for (char c:args) { if (c=='<'||c=='(') ++depth; if (c=='>'||c==')') --depth; if (c==','&&!depth) { k.type.push_back(t); t.clear(); } else if (!(t.empty()&&c==' ')) t+=c; } if (!t.empty()) k.type.push_back(t);
    kernels[f]=k;
}
hipError_t __hipPushCallConfiguration(dim3 g,dim3 b,size_t sh,hipStream_t s) { call={g,b,sh,s}; return hipSuccess; }
hipError_t __hipPopCallConfiguration(dim3* g,dim3* b,size_t* sh,hipStream_t* s) { *g=call.g; *b=call.b; *sh=call.sh; *s=call.s; return hipSuccess; }
hipError_t hipLaunchKernel(const void* f,dim3 g,dim3 b,void** args,size_t,hipStream_t h) {
    auto it=kernels.find(f); if (it==kernels.end()) die("unknown kernel"); const Kernel& k=it->second; Stream* s=S(h);
    if (s->dev!=cur) die(k.name+" launched on another card's stream");
    if (!g.x||!g.y||!g.z||size_t(b.x)*b.y*b.z>1024) die(k.name+" invalid grid");
    std::vector<Arg> a(k.type.size());
    for (size_t i=0;i<a.size();++i) { const string& t=k.type[i]; if (t.find('*')!=string::npos) { a[i].p=*(void**)args[i]; if (a[i].p) { std::lock_guard<std::mutex> l(mem_lock); auto m=find(a[i].p); if (!m.second) die(k.name+" arg "+std::to_string(i)+" is not device or pinned memory"); if (m.second->dev>=0&&m.second->dev!=s->dev) die(k.name+" arg "+std::to_string(i)+" belongs to card "+std::to_string(m.second->dev)+", stream on "+std::to_string(s->dev)); } }
        else if (t=="float") a[i].f=*(float*)args[i],a[i].i=0; else if (t=="double") a[i].f=*(double*)args[i],a[i].i=0; else a[i].i=*(int*)args[i]; }
    ++launches[s->dev]; const Kernel* kp=&k; const int dev=s->dev;
    s->q->push([kp,a,g,dev]{ jitter(); execute(*kp,a,g,dev); }); return hipSuccess;
}
hipError_t hipSetDevice(int d) { if (d<0||d>3) return hipErrorInvalidDevice; cur=d; return hipSuccess; }
hipError_t hipGetDevice(int* d) { *d=cur; return hipSuccess; }
hipError_t hipGetDeviceCount(int* n) { *n=4; return hipSuccess; }
hipError_t hipGetDeviceProperties(hipDeviceProp_t* p,int) { memset(p,0,sizeof *p); strcpy(p->gcnArchName,"gfx906:sramecc+:xnack-"); return hipSuccess; }
hipError_t hipMemGetInfo(size_t* f,size_t* t) { size_t n=0; { std::lock_guard<std::mutex> g(mem_lock); for (auto& m:mem) if (m.second.dev==cur) n+=m.second.n; } *t=size_t(16368)<<20; *f=*t>n?*t-n:0; if (*t<n) die("card "+std::to_string(cur)+" over 16 GiB"); return hipSuccess; }
const char* hipGetErrorString(hipError_t) { return "mock error"; }
hipError_t hipGetLastError() { return hipSuccess; }
hipError_t hipMalloc(void** p,size_t n) { *p=reserve(n); std::lock_guard<std::mutex> g(mem_lock); mem[(char*)*p]={n,cur}; return hipSuccess; }
hipError_t hipHostMalloc(void** p,size_t n,unsigned) { *p=reserve(n); std::lock_guard<std::mutex> g(mem_lock); mem[(char*)*p]={n,-1}; return hipSuccess; }
hipError_t hipFree(void* p) { if (!p) return hipSuccess; std::lock_guard<std::mutex> g(mem_lock); auto it=mem.find((char*)p); if (it==mem.end()) die("free"); munmap(p,(it->second.n+8191)&~size_t(4095)); mem.erase(it); return hipSuccess; }
hipError_t hipHostFree(void* p) { return hipFree(p); }
static hipError_t sync_copy(void* d,const void* s,size_t n,hipMemcpyKind k) { { std::lock_guard<std::mutex> g(mem_lock); auto m=find(d); if (loading&&m.second&&m.second->dev>=0&&k==hipMemcpyHostToDevice) m.second->weight=true; } copy(d,s,n); return hipSuccess; }
hipError_t hipMemcpy(void* d,const void* s,size_t n,hipMemcpyKind k) { return sync_copy(d,s,n,k); }
hipError_t hipMemset(void* p,int v,size_t n) { if (loading&&!v) return hipSuccess; memset(p,v,n); return hipSuccess; }
hipError_t hipMemsetAsync(void* p,int v,size_t n,hipStream_t h) { S(h)->q->push([=]{ memset(p,v,n); }); return hipSuccess; }
hipError_t hipMemcpyAsync(void* d,const void* s,size_t n,hipMemcpyKind k,hipStream_t h) {
    Stream* q=S(h); bool pinned; { std::lock_guard<std::mutex> g(mem_lock); auto a=find(s), b=find(d); pinned=a.second; for (auto m:{a.second,b.second}) if (m&&m->dev>=0&&m->dev!=q->dev) die("async copy touches another card"); }
    if (!pinned) { auto t=std::make_shared<std::vector<char>>((const char*)s,(const char*)s+n); q->q->push([=]{ jitter(); copy(d,t->data(),n); }); } // pageable source is staged at the call
    else q->q->push([=]{ jitter(); copy(d,s,n); });
    return hipSuccess; }
hipError_t hipStreamCreateWithFlags(hipStream_t* s,unsigned) { *s=(hipStream_t)new Stream{cur,acquire(cur)}; return hipSuccess; }
hipError_t hipStreamDestroy(hipStream_t s) { std::lock_guard<std::mutex> g(queue_lock); --((Stream*)s)->q->refs; return hipSuccess; }
hipError_t hipStreamSynchronize(hipStream_t s) { auto x=std::make_shared<Signal>(); S(s)->q->push([x]{ x->set(); }); x->wait(); return hipSuccess; }
hipError_t hipDeviceSynchronize() { std::vector<Queue*> v; { std::lock_guard<std::mutex> g(queue_lock); v=pool[cur]; } for (auto q:v) { auto x=std::make_shared<Signal>(); q->push([x]{ x->set(); }); x->wait(); } return hipSuccess; }
hipError_t hipEventCreateWithFlags(hipEvent_t* e,unsigned) { auto v=new Event; v->dev=cur; *e=(hipEvent_t)v; return hipSuccess; }
hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
hipError_t hipEventRecord(hipEvent_t e,hipStream_t h) { auto v=(Event*)e; Stream* s=S(h); if (v->dev!=s->dev) die("event recorded on another card"); auto x=std::make_shared<Signal>(); x->dev=s->dev; { std::lock_guard<std::mutex> g(v->m); v->s=x; } s->q->push([x]{ x->set(); }); return hipSuccess; }
hipError_t hipStreamWaitEvent(hipStream_t h,hipEvent_t e,unsigned) { auto v=(Event*)e; Stream* s=S(h); std::shared_ptr<Signal> x; { std::lock_guard<std::mutex> g(v->m); x=v->s; } if (!x) return hipSuccess; if (x->dev!=s->dev) ++waits_far; s->q->push([x]{ x->wait(); }); return hipSuccess; }
// Map only the data extents of the sparse model: holes stay the shared zero page.
void* mmap(void* a,size_t n,int prot,int fl,int fd,off_t off) noexcept {
    auto real=[](void* a,size_t n,int prot,int fl,int fd,off_t off) { return (void*)syscall(SYS_mmap,a,n,prot,fl,fd,off); };
    if (fd<0||n<(size_t(1)<<34)) return real(a,n,prot,fl,fd,off);
    char* p=(char*)real(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0); if (p==MAP_FAILED) return p;
    for (off_t x=lseek(fd,0,SEEK_DATA);x>=0;) { off_t y=lseek(fd,x,SEEK_HOLE); while (x<y) { ssize_t r=pread(fd,p+x,y-x,x); if (r<=0) die("model read"); x+=r; } x=lseek(fd,y,SEEK_DATA); }
    return p; }
__attribute__((destructor)) void report() { fprintf(stderr,"MOCK launches %ld %ld %ld %ld cross-card waits %ld queues %zu %zu %zu %zu\n",launches[0].load(),launches[1].load(),launches[2].load(),launches[3].load(),waits_far.load(),pool[0].size(),pool[1].size(),pool[2].size(),pool[3].size()); }
}
