#pragma once
#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace nemo::engram {
// Single producer at a time; the next lookup may be issued after the
// previous table read finishes, while the GPU still uses its other slot.
// Keep tokenizer thread-local state across decode cycles.
class Lane {
    using Task = std::packaged_task<const unsigned char*()>;
    std::mutex mutex;
    std::condition_variable changed;
    bool stop=false;
    Task pending;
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
            task(); // packaged_task transports errors to the waiting owner
        }
    }
public:
    Lane():worker([this]{loop();}) {}
    ~Lane() {
        { std::lock_guard<std::mutex> guard(mutex); stop=true; }
        changed.notify_one();
        worker.join();
    }
    struct Ticket {
        std::future<const unsigned char*> result;
        // Also drain on a stage launch failure before releasing captured
        // restart synchronization or handing the table back to prefill.
        ~Ticket() { if (result.valid()) result.wait(); }
    };
    template<class F> void issue(Ticket& ticket,F&& fn) {
        Task task(std::forward<F>(fn));
        {
            std::lock_guard<std::mutex> guard(mutex);
            if (pending.valid() || ticket.result.valid()) throw std::logic_error("busy Engram lane");
            ticket.result=task.get_future();
            pending.swap(task);
        }
        changed.notify_one();
    }
};
} // namespace nemo::engram
