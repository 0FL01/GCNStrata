#pragma once
// Private, trace-build-only host diagnostic. Never supply drafts or target outputs.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::spec {
class PhaseWidths {
    // Per-request ordinal is the file name; window ordinal is the record index.
    using Row = std::array<int64_t, 5>; // position, pending token, B, actual ask steps, T
    static constexpr size_t limit = 8192;
    std::vector<Row> reference_, actual_;
    Row next_{};
    unsigned carry1_ = 0, carry2_ = 0;
    std::string output_;
    bool match_ = false, prefer_ = false, pending_ = false;
public:
    bool begin(const char* mode, bool greedy, bool adaptive, unsigned request,
               const char* input = "/q4-width-in", const char* output = "/q4-width-out") {
        if (!mode) return true;
        prefer_ = std::strcmp(mode, "prefer") == 0;
        match_ = prefer_ || std::strcmp(mode, "match") == 0;
        if ((!match_ && std::strcmp(mode, "record")) || !greedy || !adaptive) return false;
        const std::string file = "/" + std::to_string(request) + ".private.bin";
        output_ = output + file;
        actual_.reserve(limit);
        if (!match_) return true;
        auto* f = std::fopen((input + file).c_str(), "rb");
        if (!f) return false;
        reference_.resize(limit);
        const size_t bytes = std::fread(reference_.data(), 1, limit*sizeof(Row), f);
        const bool ok = bytes && bytes % sizeof(Row) == 0 && std::fgetc(f) == EOF && !std::ferror(f);
        const int rc = std::fclose(f);
        reference_.resize(bytes / sizeof(Row));
        return ok && !rc;
    }
    bool choose(int64_t pos, int32_t anchor, int B, int steps, int& k, bool reused = false) {
        if (output_.empty()) return true;
        if (pending_ || actual_.empty() || actual_.size() >= limit || B < 2 || B > 8 ||
            steps < 1 || steps >= B || k < 0 || k > steps) return false;
        next_ = {pos, anchor, B, steps, k+1};
        // A different drafter may advance by a different accepted prefix. Finish
        // that probe with real choices; the caller discards the entire probe and
        // records a fresh run. Never soften anchor, availability or replay checks.
        if (prefer_ && match_ && (actual_.size() >= reference_.size() ||
                                  reference_[actual_.size()][0] != pos)) match_ = false;
        if (match_) {
            if (actual_.size() >= reference_.size()) return false;
            const auto& want = reference_[actual_.size()];
            if (want[0] != pos || want[1] != anchor || want[2] != B || want[3] != steps ||
                want[4] < 1 || want[4] > steps+1) return false;
            next_[4] = want[4];
            k = int(want[4])-1; // only the prefix length, after the real ask and selector
        }
        // Reuse is a real ask, never a skipped window. Count only the validated
        // residual after any retry, and bind it to a paired rejection in this request.
        if (reused) {
            const auto& prev = actual_.back();
            const auto delta = pos - prev[0];
            if (B != 8 || steps != 7 || (prev[4] != 4 && prev[4] != 6 && prev[4] != 8) ||
                (delta != 1 && delta != 2)) return false;
            if (delta == 1) ++carry1_; else ++carry2_;
        }
        pending_ = true;
        return true;
    }
    bool verify(int64_t pos, int32_t anchor, int T) {
        if (output_.empty()) return true;
        const Row row{pos,anchor,next_[2],next_[3],T};
        if (actual_.empty() ? (T != 1 || pending_) : (!pending_ || next_ != row)) return false;
        if (match_ && (actual_.size() >= reference_.size() || reference_[actual_.size()] != row)) return false;
        actual_.push_back(row);
        pending_ = false;
        return true;
    }
    bool finish() const {
        if (output_.empty()) return true;
        if (pending_ || actual_.empty()) return false;
        if (match_ && actual_ != reference_ && !prefer_) return false;
        if (prefer_ && actual_ != reference_) std::fprintf(stderr, "Q4_WIDTH_DIVERGED\n");
        auto* f = std::fopen(output_.c_str(), "wbx");
        if (!f) return false;
        const auto written = std::fwrite(actual_.data(), sizeof(Row), actual_.size(), f);
        if (std::fclose(f) != 0 || written != actual_.size()) return false;
        std::fprintf(stderr, "Q4_WIDTH_CARRY row1=%u row2=%u\n", carry1_, carry2_);
        return true;
    }
};
} // namespace strata::spec
