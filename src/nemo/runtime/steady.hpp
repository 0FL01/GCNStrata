#pragma once
#include <condition_variable>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace nemo {
// Single producer, one outstanding steady cycle. The session owns both
// workers; constructing C can fail without leaving B joinable on unwind.
struct SteadyLanes {
    template<class R> class Lane {
        using Task=std::packaged_task<R()>;
        std::mutex mutex;
        std::condition_variable changed;
        Task pending;
        bool stop=false;
        std::thread worker;
        void loop() {
            for (;;) {
                Task task;
                {
                    std::unique_lock<std::mutex> guard(mutex);
                    changed.wait(guard,[&]{return stop || pending.valid();});
                    if (!pending.valid()) return;
                    task.swap(pending);
                }
                task(); // publish the result or exception to the caller
            }
        }
    public:
        Lane():worker([this]{loop();}) {}
        ~Lane() {
            { std::lock_guard<std::mutex> guard(mutex); stop=true; }
            changed.notify_one();
            worker.join();
        }
        template<class F> std::future<R> issue(F& fn) {
            Task task(fn);
            auto result=task.get_future();
            {
                std::lock_guard<std::mutex> guard(mutex);
                if (pending.valid()) throw std::logic_error("busy steady lane");
                pending.swap(task);
            }
            changed.notify_one();
            return result;
        }
    };
    Lane<void> b;
    Lane<int> c;
};

// Unlike std::async, destroying a packaged_task future does not join it.
// Drain even a partial launch before discard or unwinding the decode frame.
template<class B,class C,class A>
int run_steady(SteadyLanes* lanes,B& b,C& c,A a) {
    auto second=lanes ? lanes->b.issue(b) : std::async(std::launch::async,b);
    std::future<int> third;
    try {
        third=lanes ? lanes->c.issue(c) : std::async(std::launch::async,c);
        a();
        second.get();
        return third.get();
    } catch (...) {
        if (second.valid()) second.wait();
        if (third.valid()) third.wait();
        throw;
    }
}
} // namespace nemo
