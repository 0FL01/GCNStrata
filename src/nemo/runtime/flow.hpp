#pragma once
// D13 lab scheduler, opt-in through NEMO_D13_PIPE. No HIP in this file:
// tests/nemo_flow.cpp runs the same control flow against a host model.
//
// Pipe3 joins its three slots after each committed token. A cycle lasts as
// long as the slowest slot, while inputs that are already complete wait for
// the next call: C's edge for stage 1, B's prefix for the rest of stage 2 and
// hidden[n] for the next MTP step. Moving one of them alone only moves the
// bottleneck (D7 R6). Here a host thread carries each speculative token p
// through all of them, without a barrier between tokens:
//
//   MTP step(p-3) | verdict(p-2) | chain, pick | S0 | S1 | S2  ->  S3, head
//
// The caller runs stage 3, the target head and the commit, verified IDs only.
//
// Ownership:
// - done[d] admits tokens to stage d in position order, one at a time. The
//   owner alone touches that stage's streams, scratch and GDP ring. A token
//   drafts only after its predecessor has left stage 0.
// - Three GDP banks hold the committed token and two descendants. p needs a
//   verdict on p-2 before stage 0, hence on every later stage as well.
// - A miss starts a new epoch. Older tokens finish the stage they occupy,
//   publish nothing and take no further stage. Host edges alternate by epoch
//   parity, so a stale reader never shares a slot with the restarted token.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <ostream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace d13 {
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point from) {
    return std::chrono::duration<double,std::milli>(Clock::now()-from).count();
}
constexpr int lanes=3;

template<class Ops> class Flow {
    enum class Kind { Steady, Fresh, Chain };
    struct Pass { Kind kind=Kind::Steady; int pos=-1, parent=-1; uint64_t epoch=0; };
    struct Draft { int pos=-1, token=-1, sibling=-1; bool check=false; uint64_t epoch=0; };
    struct Verdict { int copy=-1, window=0; };
    struct Worker {
        std::thread thread;
        Pass pass;
        bool busy=false, parked=false;
        int at=-1; // stage currently owned
    };
    using Lock=std::unique_lock<std::mutex>;
    // Longer than any stage, so handoffs inside a reply avoid a futex wake.
    // Idle sessions sleep.
    static constexpr int spin_us=3000;

    Ops& ops;
    const bool late; // issue the MTP step after the verdict, not at hidden[n]
    std::mutex m;
    std::condition_variable cv;
    std::atomic<uint64_t> beat{0}; // changes under m, observed by spinners
    int sleepers=0;
    bool stopping=false;
    std::exception_ptr failure;
    uint64_t epoch=1; // written by the caller only
    int verified=-1;
    std::array<int,lanes> done{{-1,-1,-1}};
    std::array<Draft,lanes> drafts;
    std::array<Verdict,lanes> verdicts;
    std::array<Worker,lanes> workers;
    // Positions of the live speculative banks. Touched by the stage owner.
    std::array<std::deque<int>,lanes> ring;
    int proposal=-1;

    long steady=0, ready=0, restarts=0, recovered=0, paused=0, passes=0;
    std::array<double,4> hit_ms{};
    std::array<double,6> miss_ms{};
    std::array<double,lanes> vacate_ms{};
    std::array<double,5> pass_ms{};

    void changed() {
        beat.fetch_add(1,std::memory_order_release);
        if (sleepers) cv.notify_all();
    }
    template<class P> void until(Lock& g,P condition) {
        while (!condition()) {
            const uint64_t seen=beat.load(std::memory_order_relaxed);
            g.unlock();
            const auto limit=Clock::now()+std::chrono::microseconds(spin_us);
            while (beat.load(std::memory_order_acquire)==seen && Clock::now()<limit) std::this_thread::yield();
            g.lock();
            if (beat.load(std::memory_order_relaxed)!=seen) continue;
            ++sleepers;
            cv.wait(g,[&]{return beat.load(std::memory_order_relaxed)!=seen;});
            --sleepers;
        }
    }
    // Caller side. A worker failure is fatal, as in Pipe3.
    template<class P> void wait(P condition) {
        Lock g(m);
        until(g,[&]{return failure || condition();});
        if (failure) std::rethrow_exception(failure);
    }
    bool live(const Pass& q) const { return !stopping && !failure && epoch==q.epoch; }

    void settle(int d,int through) {
        while (!ring[d].empty() && ring[d].front()<=through) {
            ops.commit(d);
            ring[d].pop_front();
        }
    }
    void release(int d,int through) {
        settle(d,through);
        ops.flush(d);
        ring[d].clear();
    }

    // ---- speculative tokens, one worker each ----
    bool enter(Worker& w,const Pass& q,int d) {
        int through;
        {
            Lock g(m);
            until(g,[&]{return !live(q) || done[d]>=q.pos-1;});
            if (!live(q)) return false;
            w.at=d;
            through=verified;
        }
        settle(d,through);
        return true;
    }
    void leave(Worker& w,const Pass& q,int d) {
        Lock g(m);
        w.at=-1;
        if (live(q)) done[d]=q.pos;
        changed();
    }
    void run(Worker& w,const Pass& q) {
        const int p=q.pos;
        Draft before;
        {
            Lock g(m);
            until(g,[&]{return !live(q) || done[0]>=p-1;});
            if (!live(q)) return;
            before=drafts[(p-1)%lanes];
        }
        // A sibling took the predecessor's slot: nothing to descend from.
        if (q.kind==Kind::Steady && before.token<0) return;
        std::array<double,5> spent{};
        auto t=Clock::now();
        auto lap=[&](int i) { spent[i]=ms(t); t=Clock::now(); };
        Draft out;
        out.pos=p;
        out.epoch=q.epoch;
        if (q.kind==Kind::Fresh) {
            ops.step_previous(q.parent,p-2);
            out.token=ops.pick(p-2,false,true,0);
        } else {
            Verdict verdict;
            if (q.kind==Kind::Steady) {
                if (!late) ops.step(p-3,q.parent,p-3);
                bool go;
                {
                    Lock g(m);
                    w.parked=true;
                    changed();
                    until(g,[&]{return !live(q) || verified>=p-2;});
                    w.parked=false;
                    go=live(q);
                    verdict=verdicts[p%lanes];
                }
                if (!go) {
                    if (!late) ops.fence();
                    return;
                }
                lap(0);
                if (late) ops.step(p-3,q.parent,p-3);
            }
            const bool restart=q.kind==Kind::Chain, gap=p-1>=Ops::long_gate;
            if (verdict.copy>=0) {
                // The step already wrote the real MTP row that Pipe3 appends.
                ops.fence();
                ops.copied();
                out.token=verdict.copy;
            } else {
                if (!restart && before.check && p-2>=Ops::long_gate) {
                    const int alt=ops.pick(p-3,false,false,verdict.window);
                    ops.checked(alt!=before.token);
                    if (alt!=before.token) {
                        if (!enter(w,q,0)) return;
                        ops.sibling(alt,p-1,q.epoch);
                        ring[0].push_back(p-1);
                        out.sibling=alt;
                        // Publish after stage 0: a win resumes from its edge.
                        Lock g(m);
                        w.at=-1;
                        if (live(q)) { drafts[p%lanes]=out; done[0]=p; }
                        changed();
                        return;
                    }
                }
                ops.chain(before.token,p-2);
                out.token=ops.pick(p-2,gap,restart,verdict.window);
                out.check=gap && ops.gap()<Ops::cutoff;
            }
        }
        {
            Lock g(m);
            if (!live(q)) return;
            drafts[p%lanes]=out;
            changed();
        }
        lap(1);
        for (int d=0;d<lanes;++d) {
            if (!enter(w,q,d)) return;
            const auto begun=Clock::now();
            ring[d].push_back(p);
            ops.stage(d,out.token,p,true,q.epoch);
            leave(w,q,d);
            spent[2+d]=ms(begun);
        }
        Lock g(m);
        ++passes;
        for (size_t i=0;i<spent.size();++i) pass_ms[i]+=spent[i];
    }
    void loop(Worker& w) {
        Lock g(m);
        for (;;) {
            until(g,[&]{return stopping || w.busy;});
            if (!w.busy) return;
            const Pass q=w.pass;
            g.unlock();
            std::exception_ptr error;
            try { run(w,q); } catch (...) { error=std::current_exception(); }
            g.lock();
            if (error && !failure) failure=error;
            w.busy=w.parked=false;
            w.at=-1;
            changed();
        }
    }

    // ---- verified tokens, caller's thread ----
    void post(Kind kind,int pos,int parent) {
        Lock g(m);
        auto& w=workers[pos%lanes];
        until(g,[&]{return failure || !w.busy;});
        if (failure) std::rethrow_exception(failure);
        w.pass={kind,pos,parent,epoch};
        w.busy=true;
        changed();
    }
    Draft drafted(int pos) {
        Draft out;
        wait([&]{
            out=drafts[pos%lanes];
            return out.pos==pos && out.epoch==epoch;
        });
        return out;
    }
    void verify(int pos,int copy,int window) {
        Lock g(m);
        verdicts[(pos+2)%lanes]={copy,window};
        verified=pos;
        changed();
    }
    void cancel() {
        Lock g(m);
        ++epoch;
        changed();
    }
    bool resting() const {
        return std::none_of(workers.begin(),workers.end(),[](const Worker& w){return w.busy;});
    }
    void vacate(int d) {
        const auto begun=Clock::now();
        wait([&]{return std::none_of(workers.begin(),workers.end(),[&](const Worker& w){return w.at==d;});});
        vacate_ms[d]+=ms(begun);
    }
    // Verified, but nothing usable behind it: a losing sibling or context end.
    int pause(int id,int pos,bool sibling) {
        wait([&]{return done[2]>=pos;});
        const uint64_t edges=epoch;
        cancel();
        wait([&]{return resting();});
        if (sibling) ops.restore(pos);
        for (int d=0;d<lanes;++d) {
            settle(d,pos-1);
            if (ring[d].empty() || ring[d].front()!=pos) throw std::runtime_error("D13 ring lost the verified token");
            // Exactly one: the sibling's bank carries the same position.
            ops.commit(d);
            ops.flush(d);
            ring[d].clear();
        }
        ops.append(id,pos-1);
        ops.tail(id,pos,edges);
        ops.head(id,pos);
        ++paused;
        return -1;
    }
    int restart(int id,int pos,int ctx,bool recover) {
        const auto begun=Clock::now();
        const uint64_t old=epoch;
        cancel();
        if (pos+2>=ctx) {
            wait([&]{return resting();});
            for (int d=0;d<lanes;++d) release(d,pos-1);
            ops.forward(id);
            return -1;
        }
        std::array<double,6> at{};
        vacate(0);
        if (recover) {
            settle(0,pos-1);
            ops.adopt(pos,old,epoch);
            ring[0].clear();
            ++recovered;
        } else {
            release(0,pos-1);
            ops.stage(0,id,pos,false,epoch);
        }
        at[0]=ms(begun);
        {
            Lock g(m);
            verified=pos;
            done={{pos,pos-1,pos-1}};
            changed();
        }
        // Chain first. It waits for Fresh to leave stage 0 anyway, and its
        // worker may still be fencing a stale MTP step.
        post(Kind::Chain,pos+2,-1);
        post(Kind::Fresh,pos+1,id);
        for (int d=1;d<lanes;++d) {
            vacate(d);
            release(d,pos-1);
            ops.stage(d,id,pos,false,epoch);
            at[d]=ms(begun);
            Lock g(m);
            done[d]=pos;
            changed();
        }
        ops.tail(id,pos,epoch);
        at[3]=ms(begun);
        // Fresh reads the previous hidden row, which head() replaces.
        const Draft fresh=drafted(pos+1);
        if (pos+3<ctx) post(Kind::Steady,pos+3,fresh.token);
        ops.head(id,pos);
        at[4]=at[5]=ms(begun);
        ++restarts;
        for (size_t i=0;i<at.size();++i) miss_ms[i]+=at[i];
        return proposal=fresh.token;
    }
public:
    Flow(Ops& device,bool late_step): ops(device), late(late_step) {
        try { for (auto& w:workers) w.thread=std::thread([this,&w]{loop(w);}); }
        catch (...) { shutdown(); throw; }
    }
    ~Flow() { shutdown(); }
    Flow(const Flow&)=delete;
    Flow& operator=(const Flow&)=delete;
    void shutdown() noexcept {
        {
            Lock g(m);
            stopping=true;
            changed();
        }
        for (auto& w:workers) if (w.thread.joinable()) w.thread.join();
    }

    // Commit id at pos. Returns the proposal that the next ID will verify.
    int decode(int id,int pos,int ctx) {
        const auto begun=Clock::now();
        const int expected=std::exchange(proposal,-1);
        const bool hit=expected>=0 && expected==id;
        Draft after;
        if (expected>=0) after=drafted(pos+1);
        if (!hit) return restart(id,pos,ctx,after.sibling>=0 && after.sibling==id && pos+2<ctx);
        if (after.token<0 || pos+2>=ctx) return pause(id,pos,after.sibling>=0);
        verify(pos,ops.copy(id,after.token),ops.window());
        bool early=false;
        {
            Lock g(m);
            early=done[2]>=pos;
        }
        wait([&]{return done[2]>=pos;});
        std::array<double,4> at{};
        at[0]=ms(begun);
        ops.tail(id,pos,epoch);
        at[1]=ms(begun);
        if (pos+3<ctx) post(Kind::Steady,pos+3,after.token);
        ops.head(id,pos);
        at[2]=at[3]=ms(begun);
        ++steady;
        ready+=early;
        for (size_t i=0;i<at.size();++i) hit_ms[i]+=at[i];
        return proposal=after.token;
    }
    // Committed state becomes readable and proposals stay alive. The youngest
    // token may be parked in front of its verdict, holding no stage.
    void quiet(int committed) {
        wait([&]{
            return std::all_of(workers.begin(),workers.end(),[&](const Worker& w){
                return !w.busy || (w.parked && w.pass.epoch==epoch && verified<w.pass.pos-2);
            });
        });
        // An early step can still have device work enqueued at its verdict
        // barrier. Fence it before the caller reads or snapshots the cache.
        if (!late && proposal>=0) ops.fence();
        for (int d=0;d<lanes;++d) settle(d,committed);
    }
    // Drop every proposal. No speculative work runs after this returns.
    void halt(int committed) {
        // A hit publishes the verdict before the worker rewrites its shifted
        // MTP row. Dropping that worker at X/N/P could park a *chained* row
        // instead of the committed one. Drain through the verdict first.
        quiet(committed);
        cancel();
        wait([&]{return resting();});
        for (int d=0;d<lanes;++d) release(d,committed);
        proposal=-1;
    }
    // Error path: join the device work, keep the original exception.
    void abandon() noexcept {
        Lock g(m);
        ++epoch;
        changed();
        until(g,[&]{return resting();});
        proposal=-1;
    }
    // After shutdown() only.
    void report(std::ostream& out) const {
        const double a=std::max(1L,steady), b=std::max(1L,restarts), c=std::max(1L,passes);
        out<<"d13 steady n="<<steady<<" x: S2 "<<hit_ms[0]/a<<" S3 "<<hit_ms[1]/a<<" head "<<hit_ms[2]/a
           <<" total "<<hit_ms[3]/a<<" | S2 ready on entry "<<ready<<" paused "<<paused<<'\n';
        out<<"d13 restart n="<<restarts<<" x: S0 "<<miss_ms[0]/b<<" S1 "<<miss_ms[1]/b<<" S2 "<<miss_ms[2]/b
           <<" S3 "<<miss_ms[3]/b<<" head "<<miss_ms[4]/b<<" total "<<miss_ms[5]/b<<" | vacate "<<vacate_ms[0]/b
           <<' '<<vacate_ms[1]/b<<' '<<vacate_ms[2]/b<<" recovered "<<recovered<<'\n';
        out<<"d13 pass n="<<passes<<" step+verdict "<<pass_ms[0]/c<<" draft "<<pass_ms[1]/c<<" S0 "<<pass_ms[2]/c
           <<" S1 "<<pass_ms[3]/c<<" S2 "<<pass_ms[4]/c<<'\n';
    }
};
} // namespace d13
