#pragma once
#include <array>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace agnes {
// Single producer and consumer for each card boundary. Each stage publishes a
// coherent host packet only after its stream has drained. Recycle a slot only
// after the final stage retires it. With lookahead=2, for example, no device
// will touch row 3 before row 0 is accepted. A rejected packet never releases
// a credit. All active streams must still drain before the next anchor.
template<int Stages,class Produce,class Stage,class Consume>
void wave(int count,int lookahead,Produce produce,Stage stage,Consume consume) {
    std::mutex mutex;
    std::condition_variable changed;
    std::array<int,Stages> complete{};
    bool ready=false,abort=false;
    std::exception_ptr error;
    auto cancel=[&](std::exception_ptr issue) {
        std::lock_guard lock(mutex);
        if(!error) error=issue;
        abort=true;
        changed.notify_all();
    };
    auto execute=[&](int g) {
        try {
            for(int i=0;i<count;i++) {
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock,[&]{
                        if(abort) return true;
                        if(g) return i<complete[g-1];
                        return !i || (ready && i<=complete.back()+lookahead);
                    });
                    if(abort) break;
                }
                stage(g,i);
                if(g==Stages-1 && !consume(i)) { cancel(nullptr); break; }
                std::lock_guard lock(mutex);
                complete[g]=i+1;
                changed.notify_all();
            }
        } catch(...) { cancel(std::current_exception()); }
    };
    std::array<std::thread,Stages-1> workers;
    try {
        for(int g=0;g<Stages-1;g++) workers[g]=std::thread(execute,g);
        // The known anchor starts on GPU0 while GPU3 produces its successors.
        produce();
        {
            std::lock_guard lock(mutex);
            ready=true;
            changed.notify_all();
        }
        execute(Stages-1);
    } catch(...) { cancel(std::current_exception()); }
    for(auto& worker:workers) if(worker.joinable()) worker.join();
    if(error) std::rethrow_exception(error);
}
} // namespace agnes
