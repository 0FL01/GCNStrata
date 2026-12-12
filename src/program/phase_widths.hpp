#pragma once
// Private, research-build-only host diagnostic. Never supply drafts or target outputs.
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
    std::string output_;
    bool match_ = false, pending_ = false;
public:
    bool begin(const char* mode, bool greedy, bool adaptive, unsigned request,
               const char* input = "/q4-width-in", const char* output = "/q4-width-out") {
        if (!mode) return true;
        match_ = std::strcmp(mode, "match") == 0;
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
    bool choose(int64_t pos, int32_t anchor, int B, int steps, int& k) {
        if (output_.empty()) return true;
        if (pending_ || actual_.empty() || actual_.size() >= limit || B < 2 || B > 8 ||
            steps < 1 || steps >= B || k < 0 || k > steps) return false;
        next_ = {pos, anchor, B, steps, k+1};
        if (match_) {
            if (actual_.size() >= reference_.size()) return false;
            const auto& want = reference_[actual_.size()];
            if (want[0] != pos || want[1] != anchor || want[2] != B || want[3] != steps ||
                want[4] < 1 || want[4] > steps+1) return false;
            next_[4] = want[4];
            k = int(want[4])-1; // only the prefix length, after the real ask and selector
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
        if (pending_ || actual_.empty() || (match_ && actual_ != reference_)) return false;
        auto* f = std::fopen(output_.c_str(), "wbx");
        if (!f) return false;
        const auto written = std::fwrite(actual_.data(), sizeof(Row), actual_.size(), f);
        return std::fclose(f) == 0 && written == actual_.size();
    }
};
} // namespace strata::spec
