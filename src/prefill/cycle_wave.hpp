#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace strata::prefill::detail {

// One portable slab per chunk, transferred in place. A visit must drain its
// upload and download before returning. Only owner zero admits chunks; on a
// soft stop every owner finishes the same (possibly empty) prefix.
template<class Stop, class Visit>
int cycle_wave(int width, Stop stop, Visit visit, std::string& err) {
    if (width < 1 || width > 4) {
        err = "prefill: invalid cycle wave width";
        return -1;
    }
    if (width == 1) {
        if (stop(0)) return 0;
        for (int v = 0; v < 16; ++v)
            if (!visit(v, 0, err)) return -1;
        return 1;
    }

    std::mutex mu;
    std::condition_variable changed;
    int ready[4] = {}; // next visit owning each chunk's rows
    int count = width;
    bool failed = false;
    std::exception_ptr thrown;
    auto fail = [&](std::string message, std::exception_ptr exception) {
        std::lock_guard<std::mutex> lock(mu);
        if (!failed) {
            failed = true;
            err = std::move(message);
            thrown = exception;
            changed.notify_all();
        }
    };
    auto worker = [&](int owner) {
        try {
            std::string error;
            // Exactly one thread touches each owner's streams, session and
            // scratch. The pass-major order also serializes each layer's KV,
            // recurrent state and DFlash sink tap in increasing token order.
            for (int v = owner; v < 16; v += 4) {
                for (int c = 0; c < width; ++c) {
                    std::unique_lock<std::mutex> lock(mu);
                    changed.wait(lock, [&] { return failed || c >= count || ready[c] == v; });
                    if (failed) return;
                    if (c >= count) break;
                    lock.unlock();
                    if (v == 0 && stop(c)) {
                        lock.lock();
                        count = c;
                        changed.notify_all();
                        break;
                    }
                    if (!visit(v, c, error)) {
                        fail(std::move(error), nullptr);
                        return;
                    }
                    lock.lock();
                    ++ready[c];
                    changed.notify_all();
                }
            }
        } catch (...) { fail({}, std::current_exception()); }
    };
    std::thread workers[3];
    try {
        for (int d = 1; d < 4; ++d) workers[d-1] = std::thread(worker, d);
        worker(0);
    } catch (...) { fail({}, std::current_exception()); }
    for (auto& t : workers) if (t.joinable()) t.join();
    if (thrown) std::rethrow_exception(thrown);
    return failed ? -1 : count;
}

template<class Boundary, class Stop, class Visit>
bool cycle_chunks(int64_t n, int64_t pos0, int64_t chunk, Boundary boundary, Stop stop,
                  Visit visit, int64_t& stopped_at, std::string& err) {
    for (int64_t offset = 0; offset < n;) {
        // Earlier visits can be ahead of the callback's chunk. End a wave
        // at the first state capture so ALL visits agree at that boundary.
        int width = 1;
        while (width < 4 && offset + width*chunk < n && !boundary(pos0 + offset + width*chunk)) ++width;
        auto yield = [&](int c) { return (offset || c) && stop(); };
        auto run = [&](int v, int c, std::string& error) {
            const int64_t start = offset + c*chunk;
            return visit(v, c, start, std::min(chunk, n-start), error);
        };
        const int done = cycle_wave(width, yield, run, err);
        if (done < 0) return false;
        offset += done*chunk;
        if (done < width) { stopped_at = offset; break; }
    }
    return true;
}

} // namespace strata::prefill::detail
