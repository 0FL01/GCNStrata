#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::core::swift {
// No alternate producer on reference T1 or an already validated rejection tape.
enum class Admission { off, on, invalid };
inline Admission admit(const char* flag, bool t1, bool tape, bool pp4, bool record, bool pending_hc) {
    if (!flag || !std::strcmp(flag, "0")) return Admission::off;
    if (std::strcmp(flag, "1")) return Admission::invalid;
    if (t1 || tape) return Admission::off;
    return pp4 && !record && !pending_hc ? Admission::on : Admission::invalid;
}

template<class Sampling>
bool neutral(const Sampling& s, bool history, bool speculative) {
    return s.greedy && s.temperature <= 0.0f && !history && !speculative && !s.logit_bias &&
           !s.penalty_last_n && s.penalty_repeat == 1.0f && s.penalty_freq == 0.0f && s.penalty_present == 0.0f;
}

// Normalize the native all-invalid sentinel for comparison only. Never embed
// either pick if one row has no winner, a nonfinite value or a bad flag.
template<class Pick>
bool normalize(Pick& pick, int vocab) {
    const bool valid = pick.id >= 0 && pick.id < vocab && !pick.bad && std::isfinite(pick.value);
    if (pick.id == vocab) pick.id = 0;
    return valid;
}

enum class Recovery { off, reuse, audit, invalid };
inline Recovery recovery(const char* v) {
    if (!v || !std::strcmp(v,"0")) return Recovery::off;
    if (!std::strcmp(v,"1")) return Recovery::reuse;
    if (!std::strcmp(v,"audit")) return Recovery::audit;
    return Recovery::invalid;
}

template<class Result>
bool valid_payload(const Result& r, int vocab) {
    if (r.steps!=7) return false;
    for (auto v:r.tokens) if (v<0 || v>=vocab) return false;
    for (auto v:r.top_ids) if (v<0 || v>=vocab) return false;
    for (auto v:r.unary) if (!std::isfinite(v)) return false;
    for (auto v:r.prob) if (v!=1.f) return false;
    return true;
}

struct Lease {
    int64_t position = -1;
    int rows = 0, correction = -1;
    uint32_t epoch = 0;
    bool submitted = false, approved = false;

    void invalidate() { submitted = approved = false; }
    void begin(int64_t p) {
        invalidate();
        position = p;
        if (!++epoch) ++epoch;
    }
    bool offer(const int* next, const int* picks) {
        rows = picks[0] != next[0] ? 1 : picks[1] != next[1] ? 2 : 0;
        if (!rows) return false;
        correction = picks[rows-1];
        submitted = true;
        return true;
    }
    bool finish(int rejected, bool on_time, bool drained, uint32_t done, bool bad, Recovery mode) {
        const bool ready = submitted && drained && done == epoch && !bad &&
                           (on_time || mode == Recovery::reuse || mode == Recovery::audit);
        approved = ready && rows == rejected;
        submitted = false;
        return ready;
    }
    bool take(int64_t p, int kept, int accepted, int anchor, int width, int64_t hi,
              uint32_t done, bool bad, bool stopped) {
        const bool ok = approved && !stopped && !bad && done == epoch && width == 8 &&
                        p == position && kept == rows && accepted == rows-1 && hi == p+rows && anchor == correction;
        invalidate(); // a failed attempt is not transferable to a later ask
        return ok;
    }
};

// Always attempt both joins. A later successful query cannot undo a failed
// sync: the mapping and any referenced allocations must survive until exit.
struct Drain {
    bool lost = false;
    bool record(bool ok) { lost |= !ok; return ok; }
    template<class A, class B> bool close(A reader, B writer) {
        record(reader());
        record(writer());
        return !lost;
    }
};
} // namespace strata::core::swift
