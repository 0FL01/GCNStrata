#include "cycle_wave.hpp"
#include "strata/core/swift_cycle.hpp"

#undef NDEBUG
#include <barrier>
#include <cassert>
#include <chrono>
#include <stdexcept>

using strata::prefill::detail::cycle_chunks;
using strata::prefill::detail::cycle_wave;
namespace cycle = strata::core::cycle;

// Model the real callback contract: a part captures all ten local layers,
// including those in earlier passes, not just this visit's layers.
static void replay(int yield_after) {
    constexpr int64_t base = 125, n = 113, chunk = 10;
    int64_t state[40] = {}, slab[4] = {}, checkpoint = base + 47, delivered = 0;
    int64_t stopped = -1;
    int checked = 0, parts = 0;
    std::string err;
    auto due = [&](int64_t done) { return done >= checkpoint; };
    auto stop = [&] { return ++checked == yield_after; };
    auto visit = [&](int v, int c, int64_t start, int64_t rows, std::string&) {
        const int d = v%4, pass = v/4;
        assert(rows == std::min(chunk, n-start));
        if (v == 0) slab[c] = start*40;
        for (int l = cycle::begin(d, pass); l < cycle::end(d, pass); ++l) {
            assert(slab[c] == start*40+l && state[l] == start);
            ++slab[c];
            state[l] += rows;
        }
        if (pass + 1 == cycle::passes && due(base + start + rows)) {
            for (int i = 0; i < 10; ++i) assert(state[cycle::layer(d, i)] == start + rows);
            assert(parts == d);
            if (++parts == 4) {
                parts = 0;
                checkpoint = base + start + rows + 47;
            }
        }
        if (v == cycle::visits-1) {
            assert(delivered == start);
            delivered += rows;
        }
        return true;
    };
    const bool ok = cycle_chunks(n, base, chunk, due, stop, visit, stopped, err);
    assert(ok && err.empty() && parts == 0);
    assert(stopped == (yield_after ? yield_after*chunk : -1));
    assert(delivered == (yield_after ? stopped : n));
    for (auto x : state) assert(x == delivered);
}

// Race an owner-zero STOP against a still-running successor. Its error or
// exception must not be discarded. Cleanup must see joined workers and
// attempt every owner even when the first drain fails.
static void cleanup(int width, int fault, bool unsafe) {
    using strata::prefill::detail::CycleResult;
    using strata::prefill::detail::owned_cycle;
    std::barrier meet(2);
    std::string err;
    int64_t stopped = -1;
    int checks = 0, drains = 0;
    bool finished = false;
    auto run = [&](auto guarded) {
        return cycle_chunks(width, 0, 1, [](int64_t) { return false; }, [] { return false; }, guarded, stopped, err);
    };
    auto cancel = [&](int d) {
        if (d != 0 || ++checks != 2) return false;
        if (width > 1) meet.arrive_and_wait();
        return true;
    };
    auto visit = [&](int v, int, int64_t, int64_t, std::string& e) {
        if (v != 1) return true;
        if (width > 1) meet.arrive_and_wait();
        finished = true;
        if (fault == 2) throw std::runtime_error("checkpoint");
        if (fault == 1) { e = "cancelled"; return false; } // not should_stop!
        return true;
    };
    auto drain = [&](int d) {
        assert(finished && d == drains++);
        return !unsafe || d != 0;
    };
    const auto result = owned_cycle(run, cancel, visit, drain, err);
    assert(drains == 4 && stopped == -1);
    assert(result == (unsafe ? CycleResult::unsafe : fault ? CycleResult::failed : CycleResult::cancelled));
    assert((err == "cancelled") == (!fault && !unsafe));
}

int main() {
    for (int width = 1; width <= 4; ++width)
        for (int fault = 0; fault <= 2; ++fault)
            for (bool unsafe : {false, true}) cleanup(width, fault, unsafe);
    for (int i = 0; i < 12; ++i) replay(i);
    std::string err;
    auto go = [](int) { return false; };
    // Force four distinct workers to meet on the leading diagonal.
    std::mutex mu;
    std::condition_variable cv;
    int active = 0;
    auto overlap = [&](int v, int c, std::string&) {
        if (v+c == 3) {
            std::unique_lock<std::mutex> lock(mu);
            ++active;
            cv.notify_all();
            assert(cv.wait_for(lock, std::chrono::seconds(5), [&] { return active == 4; }));
        }
        return true;
    };
    const int completed = cycle_wave(4, go, overlap, err);
    assert(completed == 4 && active == 4);
    for (int fail = 0; fail < cycle::visits; ++fail) {
        auto visit = [&](int v, int c, std::string& e) {
            if (v != fail || c != 1) return true;
            if (v%2) throw std::runtime_error("visit");
            e = "cancelled";
            return false;
        };
        err.clear();
        try {
            const int count = cycle_wave(3, go, visit, err);
            assert(fail%2 == 0 && count == -1 && err == "cancelled");
        } catch (const std::runtime_error&) { assert(fail%2 == 1); }
    }
}
