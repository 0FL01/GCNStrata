// Host-only Session double: exercise the production planner and slab lifecycle.
#include <bits/stdc++.h>
#include <sys/mman.h>
#include <dlfcn.h>
#include <poll.h>
#include "../src/nemo/command_input.hpp"
static thread_local int fail_at=-1;
void* operator new(size_t n) {
    if(fail_at>=0 && fail_at--==0) throw std::bad_alloc();
    if(auto p=std::malloc(n)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p,size_t) noexcept { std::free(p); }

using Tokens=std::vector<int>;
// Only HIP calls are doubled. Exercise the real allocator, including its
// recycling, prewarm, and exhaustion paths.
constexpr int hipSuccess=0,hipHostMallocPortable=1;
static int pinned_calls=0;
static bool exhaust=false;
int hipHostMalloc(void** p,size_t n,int) {
    ++pinned_calls;
    if(exhaust) return 1;
    *p=std::malloc(n); return !*p;
}
void hipHostFree(void* p){std::free(p);}
#include "../src/nemo/pinned_alloc.hpp"
using State=std::vector<float,PinnedAlloc<float>>;
namespace snapshot {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
}
constexpr int width=1,vocab=2;
struct Span {float* ptr; size_t count;};
struct Layer {std::vector<Span> caches;};
struct Block {Layer l;};
struct Stage {int stream=0; std::vector<Block*> blocks; struct {Tokens rows;} visual;};
struct Draft {Layer layer; int hits=0; void reset_policy(){};};
struct DraftHead {
    static constexpr int window=64;
    int foreign=window;
    void note(const int* tokens,int n) {
        for(int i=0;i<n;++i) foreign=tokens[i]==17?window:std::max(0,foreign-1);
    }
};
struct Checkpoint {int pos; State state; std::vector<float> scores,hidden;};
struct Session {
    static constexpr int ctx=20000;
    bool pipe3=true,observed=false;
    Stage st; Stage* stages[4]={&st,&st,&st,&st};
    Draft d,*draft=&d; DraftHead h,*draft_head=&h;
    struct Split {bool ranked=false,current=false;struct Part {int stream=0;} part[4];} sp,*split=&sp;
    Tokens tokens; std::deque<Checkpoint> snapshots;
    size_t words=1;
    template<class F> void history(F f){f(Span{nullptr,words});}
    void discard(bool=false){}
    void save(bool){if(snapshots.empty() || snapshots.back().pos!=int(tokens.size()))
        snapshots.push_back({int(tokens.size()),State(words, tokens.front()),{0,0},{0}});}
    void rewind(int n){tokens.resize(n);}
    int begin_prompt(const Tokens& ids){
        int n=std::mismatch(tokens.begin(),tokens.end(),ids.begin(),ids.end()).first-tokens.begin();
        rewind(n); return n;
    }
};
// Emulate device delivery only at the corresponding stream fence.
static bool emulate=false;
static constexpr int hipMemcpyDeviceToHost=0, hipMemcpyHostToDevice=1;
using Copy=std::tuple<void*,const void*,size_t>;
static std::vector<Copy> queued[4];
static void hipMemcpy(void* dst,const void* src,size_t n,int) { std::memcpy(dst,src,n); }
static void hipMemcpyAsync(void* dst,const void* src,size_t n,int,int d) { queued[d].emplace_back(dst,src,n); }
static void hipSetDevice(int) {}
static void hipStreamSynchronize(int d) {
    for(auto [dst,src,n]:queued[d]) std::memcpy(dst,src,n);
    queued[d].clear();
}
#define HIP_OK(x) do {if(emulate) x;} while(0)
#include "../src/nemo/ram_cache.hpp"
static int id_hashes;
static RamCache::Hash real_hash;
static uint64_t count_hash(const void* ptr,size_t n) {
    if(n==32768) ++id_hashes;
    return real_hash(ptr,n);
}
int main(){
    int fds[2]; assert(!pipe(fds));
    CommandInput input(fds[0]); std::string cmd;
    auto idle=[](){assert(false);};
    const char cmds[]="V 1\nA\0\nB C\nX\n";
    assert(write(fds[1],cmds,sizeof(cmds)-1)==sizeof(cmds)-1);
    assert(input.line(cmd,idle,10) && cmd=="V 1");
    char payload[4]; assert(input.read(payload,4) && !memcmp(payload,"A\0\nB",4));
    assert(input.line(cmd,idle,10) && cmd==" C");
    assert(input.line(cmd,idle,10) && cmd=="X");
    close(fds[0]); close(fds[1]);
    setenv("NEMO_RAM_MIB","65",1);
    Session s; float data[20000]={}; Block block; block.l.caches.push_back({data,1}); s.st.blocks.push_back(&block); RamCache c(s); c.memory_probe=[](){return 40*RamCache::GiB;};
    assert(pinned_calls==8);
    {
        std::array<State,8> live;
        exhaust=true;
        for(auto& slot:live) slot.resize(1);
        assert(pinned_calls==8);
        fail_at=0;
    }
    assert(fail_at==0); // destruction did not allocate
    PromptAnchors anchors;
    for(int i=1;i<=8;++i) anchors.push_back(i);
    assert(fail_at==0 && anchors.end()-anchors.begin()==5);
    fail_at=-1;
    s.tokens.assign(8192,1000); c.park({});
    // Six active CPs, one prepared donor, one transient tip at once.
    Tokens target=s.tokens; s.tokens.clear();
    for(int i=0;i<6;++i) {s.tokens.push_back(2);s.save(false);}
    s.tokens.push_back(3);
    s.sp.ranked=s.sp.current=true;
    assert(c.begin(target)==8192 && pinned_calls==8 && !c.alloc_failures);
    assert(!s.sp.ranked && !s.sp.current); // shared RAM and SL restore policy
    s.snapshots.clear(); s.tokens.clear();
    {
        std::array<State,8> live;
        for(auto& slot:live) slot.resize(1);
        assert(c.begin(target)==0 && c.alloc_failures==1);
        s.tokens.assign(100,77); c.park({}); assert(c.alloc_failures==2);
    }
    exhaust=false; s.tokens.clear();
    // Restore staging allocation failures are misses. No async allocation
    // (including shared state #5) may escape or occur after installation.
    for(int i=0;i<15;++i) {
        s.snapshots.clear(); s.tokens.clear();
        fail_at=i; int reused=c.begin(target); fail_at=-1;
        assert((!reused && s.tokens.empty()) || (reused==8192 && s.tokens==target));
    }
    c.clear(); s.snapshots.clear(); s.tokens=target; c.park({});
    real_hash=c.hash; c.hash=count_hash;
    fail_at=0; assert(c.lookup(s.tokens).donor && id_hashes==1); fail_at=-1; c.hash=real_hash;
    // Force a replacement. Every failed planning/mapping/index allocation
    // must leave the previous checkpoint and index usable.
    Tokens old=s.tokens; auto old_used=c.used; c.limit=old_used;
    s.tokens.assign(8192,2000);
    int failures=0;
    for(int i=0;i<150;++i) {
        auto count=c.alloc_failures; fail_at=i; c.park({}); fail_at=-1;
        if(c.alloc_failures==count) break;
        ++failures; assert(c.lookup(old).donor && c.used==old_used && c.entries.size()==1);
    }
    assert(failures>15 && c.lookup(s.tokens).donor); c.limit=65<<20; c.clear();
    s.tokens.assign(8192,1000); s.save(false); s.tokens.push_back(1);
    Tokens extend(8192,1000); extend.push_back(2);
    c.completed=8192;
    assert(c.begin(extend)==8192 && !c.used && !c.save_ms);
    s.snapshots.clear(); c.park({}); auto tip=c.entries.front(); c.park({});
    assert(c.entries.front()==tip); tip.reset(); c.clear();
    Tokens a(17000,10),b=a; std::fill(b.begin()+16384,b.end(),11);
    s.tokens.assign(a.begin(),a.begin()+16384); s.save(false);
    s.tokens=a; s.save(false); c.completed=17000;
    assert(c.begin(b)==16384 && c.entries.size()==1);
    s.snapshots.pop_back(); s.tokens=b; s.save(false); c.completed=17000;
    assert(c.begin(a)==17000 && s.tokens==a && c.entries.size()==2);
    assert(c.begin(b)==17000 && s.tokens==b);
    s.snapshots.clear(); c.clear(); c.completed=0;
    for(int fault=0;fault<4;++fault){
        c.clear(); s.tokens.assign(8192,1000); c.park({}); s.tokens.clear();
        auto& b=*c.entries.front(); Tokens ids(8192,1000);
        if(fault==0) reinterpret_cast<int*>(b.ids->p)[7]=ids[7]=1001;
        if(fault==1) b.n=9000;
        if(fault==2) b.points.front().pos--;
        if(fault==3) b.space="bad";
        assert(c.begin(ids)==0 && c.entries.empty());
    }

    for(bool corrupt_row:{true,false}) {
        c.clear(); s.tokens.assign(8192,1000); c.park({}); s.tokens.clear();
        auto& b=*c.entries.front();
        (corrupt_row?b.rows.back()->data:b.points.front().data)->p[0]^=1;
        bool failed=false;
        try { c.begin(Tokens(8192,1000)); } catch(const std::runtime_error&) {failed=true;}
        assert(failed && s.tokens.empty());
    }
    c.clear();
    s.tokens.assign(8192,1000);
    c.memory_probe=[](){return size_t(6000000)*1024;}; c.park({}); assert(!c.used);
    c.memory_probe=[](){return 14*RamCache::GiB;}; c.park({}); assert(!c.used);
    c.memory_probe=[](){return 20*RamCache::GiB;}; c.park({}); assert(c.used);
    c.entries.front()->touched-=std::chrono::hours(3);
    c.begin(s.tokens); assert(!c.used && c.expired==1);
    c.memory_probe=[](){return 12*RamCache::GiB+4096;}; c.park({}); assert(!c.used);
    c.memory_probe=[](){return 40*RamCache::GiB;};
    for(int n=100;n<125;++n) {s.tokens.assign(n,1000); c.park({});}
    assert(c.entries.size()==1 && c.entries.front()->points.size()==8); c.clear();
    s.words=c.words=(32<<18)-3;
    s.tokens.assign(8192,1000); s.snapshots.push_back({4096,State(s.words),{0,0},{0}});
    c.park({}); size_t retained=c.used; assert(retained>64*1024*1024);
    s.tokens.push_back(1); c.park({}); assert(c.used==retained && c.entries.size()==1);
    s.snapshots.clear(); s.tokens.assign(100,33); c.park({}); assert(c.used==retained);
    c.clear(); s.tokens.assign(500,11); s.st.visual.rows={1};
    c.transition_ms=12; assert(c.begin(s.tokens)==500 && c.source==1 && c.lcp==500 && c.save_ms==12);
    s.st.visual.rows.clear(); c.transition(); assert(c.transition_ms>0);
    c.entries.front()->touched-=std::chrono::hours(3); c.maintain(); assert(!c.used);
    c.memory_probe=[](){return 6*RamCache::GiB;}; s.tokens.assign(100,1); c.transition(); assert(!c.used);
    // A pressure event can drop the index after planning. Only the borrowed
    // donor survives until its last user releases it; a new cache starts cold.
    c.memory_probe=[](){return 40*RamCache::GiB;};
    s.tokens.assign(500,12); c.park({});
    auto held=c.entries.front();
    c.memory_probe=[](){return 6*RamCache::GiB;}; c.maintain();
    assert(c.entries.empty() && c.used && c.valid(*held));
    held.reset(); assert(!c.used);
    s.tokens.clear(); s.words=1;
    { RamCache restart(s); assert(restart.begin(Tokens(500,12))==0); }
    // Discard 64 local tokens: the retained checkpoint has a foreign ID
    // and a five-token local tail. Simulate both RAM bypass paths.
    for(int visual:{0,1}) {
        c.limit=visual ? size_t(65)<<20 : 0;
        if(visual)s.st.visual.rows={1};
        s.tokens.assign(96,1); s.tokens[26]=17; s.h.foreign=0;
        auto prompt=s.tokens; prompt.resize(32);
        assert(c.begin(prompt)==32 && s.h.foreign==59);
        s.st.visual.rows.clear();
    }
    // A parked auxiliary draft uses its own two host planes, with no row
    // for the first input ID. Do not copy a partial suffix over their tips.
    s.tokens.clear(); s.snapshots.clear();
    s.d.layer.caches={{data,1},{data+1,2}};
    std::vector<float> aux((Session::ctx-1)*3), saved;
    std::iota(aux.begin(),aux.end(),1.f); saved=aux;
    {
        RamCache aux_cache(s);
        aux_cache.memory_probe=[](){return 40*RamCache::GiB;};
        aux_cache.backing=aux.data();
        Tokens prompt(500,3); s.tokens=prompt; aux_cache.park({});
        s.tokens.clear(); s.snapshots.clear();
        std::fill(aux.begin(),aux.end(),0.f);
        assert(aux_cache.begin(prompt)==500 && aux_cache.source==2);
        for(size_t i=0;i<aux.size();++i) {
            bool live=i<499 || (i>=Session::ctx-1 && i<Session::ctx-1+998);
            assert(aux[i]==(live?saved[i]:0.f));
        }
    }
    for(int ramp:{4,5,6}) {
        constexpr int len=10243;
        Stage st[4];Block b[4];std::vector<float> rows[4],original[4];
        Session test;test.d.layer.caches={{data,1},{data+1,2}};
        for(int d=0;d<4;++d) {
            test.sp.part[d].stream=d;test.stages[d]=&st[d];st[d].stream=d;st[d].blocks={&b[d]};
            rows[d].resize(3*len);
            std::iota(rows[d].begin(),rows[d].end(),float(d*100000));original[d]=rows[d];
            b[d].l.caches={{rows[d].data(),2},{rows[d].data()+2*len,1}};
        }
        std::vector<char> stripes(8*RamCache::stripe);
        emulate=true;
        RamCache store(test);store.backing=aux.data();store.staging=stripes.data();store.ramp=ramp;
        store.memory_probe=[](){return 40*RamCache::GiB;};
        const Tokens prompt(len,3);
        test.tokens=prompt;std::copy(saved.begin(),saved.end(),aux.begin());
        if(ramp==6) {
            // No publication or eviction at capture. Simulate WX and
            // pressure; partially filled mappings must not survive either.
            store.preseal(1,prompt,2048);
            assert(store.used && !store.lookup(prompt).donor);
            store.early[1].reset(); assert(!store.used);
            store.preseal(1,prompt,2048);
            store.memory_probe=[](){return 10*RamCache::GiB;};store.maintain();
            assert(!store.used && store.paused);
            store.memory_probe=[](){return 40*RamCache::GiB;};
            store.maintain();
            // No capacity to preseal or private map failure: no branch
            // and no leaked charge. A later real park remains possible.
            auto cap=store.limit; store.limit=1;
            store.preseal(1,prompt,2048); assert(!store.early[1] && !store.used);
            store.limit=cap;
            fail_at=0; store.preseal(1,prompt,2048); fail_at=-1;
            assert(!store.early[1] && !store.used);
            // Namespace change and a fork after capture must never publish
            // another lane's slab, even if its owner still happens to exist.
            for(bool rebind:{false,true}) {
                store.preseal(2,prompt,2048);store.complete(2);
                auto detached=store.early[2]->rows[0];
                if(rebind) store.space="replacement";
                else test.tokens[17]=9;
                store.park({},2);
                auto e=store.lookup(test.tokens).donor;
                assert(e && store.valid(*e) && e->rows[0]!=detached);
                store.clear();store.space.clear();test.snapshots.clear();test.tokens=prompt;
            }
            for(int i=2048;i<len;i+=2048)store.preseal(1,prompt,i);
            store.complete(1);
            auto* first=store.early[1]->rows.front().get();
            assert(store.valid(*store.early[1]) && !store.lookup(prompt).donor);
            store.park({},1);
            assert(store.lookup(prompt).donor->rows[0].get()==first && !store.early[1]);
            auto bytes=store.used;
            store.preseal(2,prompt,2048);assert(store.used==bytes && !store.early[2]);
        } else store.park({});
        if (ramp>=5) {
            // Share only the first, whole immutable fragment. The new
            // owners begin at index 1, not 0, and a fork in the middle of
            // fragment 1 cannot expose a sibling's bytes to the DMA reader.
            auto parent=store.entries.front();
            auto sibling=prompt;
            sibling[2051]=42;
            test.tokens=sibling;
            test.snapshots.clear();
            store.park({});
            auto* child=store.lookup(sibling).donor;
            assert(child && child!=parent.get() && store.valid(*parent) && store.valid(*child));
            assert(parent->rows[0]==child->rows[0] && parent->rows[1]!=child->rows[1]);
            for(int d=0;d<4;++d)for(auto& part:child->rows) {
                auto bytes=part->offset[d+1]-part->offset[d];
                assert(store.hash(part->data->p+part->offset[d],bytes)==part->sum[d]);
            }
            test.tokens=prompt;
        }
        for(int d=0;d<4;++d)std::fill(rows[d].begin(),rows[d].end(),-1.f);
        std::fill(aux.begin(),aux.end(),-1.f);
        // A non-aligned shared prefix must never be copied over.
        test.tokens.resize(2051);
        assert(store.begin(prompt)==len && store.source==2);
        for(int d=0;d<4;++d) {
            assert(queued[d].empty());
            for(int i=0;i<3*len;++i) {
                int row=i<2*len?i/2:i-2*len;
                assert(rows[d][i]==(row>=2051?original[d][i]:-1.f));
            }
        }
        for(size_t i=0;i<aux.size();++i) {
            int row=i<Session::ctx-1?i:(i-(Session::ctx-1))/2;
            assert(aux[i]==(row>=2050 && row<len-1?saved[i]:-1.f));
        }
        // A complete, immutable donor can supply either auxiliary RAM planes
        // or the primary device planes. Exercise a strict subspan inside the
        // first and final stripes; user-visible rows outside it must survive.
        if(ramp==5) {
            auto* owner=store.lookup(prompt).donor;
            const int lo=1, hi=len-2;
            std::vector<float> device(aux.size(),-2.f);
            store.backing=nullptr;
            test.d.layer.caches={{device.data(),1},{device.data()+Session::ctx-1,2}};
            for(auto& plane:rows) std::fill(plane.begin(),plane.end(),-2.f);
            RamCache::Restore plan;
            plan.arm(store,*owner,lo,hi);
            plan.install();
            for(int d=0;d<4;++d) {
                assert(queued[d].empty());
                for(int i=0;i<3*len;++i) {
                    int row=i<2*len?i/2:i-2*len;
                    assert(rows[d][i]==(row>=lo && row<hi?original[d][i]:-2.f));
                }
            }
            for(size_t i=0;i<device.size();++i) {
                int row=i<Session::ctx-1?i:(i-(Session::ctx-1))/2;
                assert(device[i]==(row<hi-1?saved[i]:-2.f));
            }
            store.backing=aux.data();
            test.d.layer.caches={{data,1},{data+1,2}};
        }
        // A prelaunch abandoned at the mutation barrier must neither
        // write nor strand a future, even if an owner is not yet waiting.
        for (auto& plane: rows) std::fill(plane.begin(),plane.end(),-1.f);
        { RamCache::Restore cancelled; cancelled.arm(store,*store.lookup(prompt).donor,0,len); }
        int failed_arms=0;
        auto* donor=store.lookup(prompt).donor;
        for(int i=0;i<32;++i) {
            fail_at=i;
            try {
                RamCache::Restore partial;
                partial.arm(store,*donor,0,len);
                fail_at=-1;
                break;
            } catch(const std::bad_alloc&) {
                fail_at=-1;
                ++failed_arms;
            }
        }
        assert(failed_arms>4 && failed_arms<32);
        for (auto& plane: rows) for(float x:plane) assert(x==-1.f);
        test.tokens.clear();test.snapshots.clear();
        store.lookup(prompt).donor->rows[1]->data->p[0]^=1;
        bool failed=false;
        try { store.begin(prompt); } catch(const std::runtime_error&) {failed=true;}
        assert(failed && test.tokens.empty());
        for (auto& pending:queued) assert(pending.empty());
        emulate=false;
    }
    s.pipe3=false; bool rejected=false;
    try {RamCache unsupported(s);} catch(const std::runtime_error&) {rejected=true;}
    assert(rejected);
}
