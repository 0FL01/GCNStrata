#pragma once
#include <array>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace agnes {
// Persistent stage workers. The caller runs the last stage. A rejected round
// stops issuing at once; its in-flight rows finish behind the next anchor.
template<int Stages>
class Handoff {
public:
    struct Row { int epoch,base,index; };
    using Stage=std::function<void(int,const Row&)>;
private:
    static constexpr int Last=Stages-1;
    Stage stage;
    const int ahead;
    std::mutex mutex;
    std::condition_variable changed;
    std::array<int,Stages> done{};
    std::array<bool,Stages> busy{};
    int epoch=0,base=0,width=0,overlapped=0;
    bool live=false,ready=false,quit=false;
    std::exception_ptr error;
    std::array<std::thread,Last> workers;

    bool runnable(int g) const {
        const int i=done[g];
        if(!live || i>=width) return false;
        if(g) return i<done[g-1];
        return !i || (ready && i<=done[Last]+ahead);
    }
    void work(int g) {
        std::unique_lock<std::mutex> lock(mutex);
        for(;;) {
            changed.wait(lock,[&]{ return quit || runnable(g); });
            if(quit) return;
            const Row row{epoch,base,done[g]};
            busy[g]=true;
            lock.unlock();
            std::exception_ptr issue;
            try { stage(g,row); } catch(...) { issue=std::current_exception(); }
            lock.lock();
            busy[g]=false;
            if(issue) { if(!error) error=issue; live=false; }
            else if(row.epoch==epoch) done[g]=row.index+1; // dead rows never publish
            changed.notify_all();
        }
    }
    void shutdown() {
        { std::lock_guard<std::mutex> lock(mutex); live=false; quit=true; }
        changed.notify_all();
        for(auto& w:workers) if(w.joinable()) w.join();
    }
public:
    Handoff(int lookahead,Stage fn):stage(std::move(fn)),ahead(lookahead) {
        try { for(int g=0;g<Last;++g) workers[g]=std::thread([this,g]{ work(g); }); }
        catch(...) { shutdown(); throw; }
    }
    ~Handoff() { shutdown(); }
    Handoff(const Handoff&)=delete;
    Handoff& operator=(const Handoff&)=delete;

    // Row 0 (the known anchor) may start immediately; others wait for publish().
    void begin(int pos,int rows) {
        std::lock_guard<std::mutex> lock(mutex);
        if(error) std::rethrow_exception(error);
        for(bool b:busy) if(b) { ++overlapped; break; }
        ++epoch; base=pos; width=rows;
        done.fill(0); ready=false; live=true;
        changed.notify_all();
    }
    void publish() {
        std::lock_guard<std::mutex> lock(mutex);
        ready=true;
        changed.notify_all();
    }
    // Returns once stage 0 is idle, so the caller may edit the token tape.
    // Stages 1..Last-1 may still be finishing dead rows.
    template<class Consume> void run(Consume consume) {
        for(int i=0;;++i) {
            Row row{};
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock,[&]{ return error || i<done[Last-1]; });
                if(error) std::rethrow_exception(error);
                row=Row{epoch,base,i};
            }
            stage(Last,row);
            const bool more=consume(i);
            std::unique_lock<std::mutex> lock(mutex);
            if(more && i+1<width) {
                done[Last]=i+1;
                changed.notify_all();
                continue;
            }
            live=false;
            changed.wait(lock,[&]{ return !busy[0]; });
            if(error) std::rethrow_exception(error);
            return;
        }
    }
    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        live=false;
        changed.wait(lock,[&]{ for(bool b:busy) if(b) return false; return true; });
        if(error) std::rethrow_exception(error);
    }
    int overlaps() { std::lock_guard<std::mutex> lock(mutex); return overlapped; }
};
} // namespace agnes
