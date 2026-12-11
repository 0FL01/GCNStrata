#pragma once

#include "strata/core/qwen4_token_tree.hpp"
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace strata::core {

// Diagnostic proposal fixture, independent of the target oracle. The harness
// pins this file's SHA256 before execution. Records contain only a pending
// anchor and candidate topology: every verdict still comes from the live target.
// Fixed little-endian x86-64 ABI, explicitly versioned and strictly bounded.
class Qwen4TreeFixture {
    std::FILE* file_ = nullptr;
    bool replay_ = false;
    void transfer(void* data, size_t size) {
        const auto n = replay_ ? std::fread(data, size, 1, file_) : std::fwrite(data, size, 1, file_);
        if (n != 1) throw std::runtime_error("Qwen4 tree fixture: truncated record or I/O failure");
    }
public:
    Qwen4TreeFixture(const char* record, const char* replay) {
        if (!!record == !!replay || (record && !*record) || (replay && !*replay))
            throw std::invalid_argument("Qwen4 tree fixture: select one nonempty record/replay path");
        replay_ = replay != nullptr;
        file_ = std::fopen(replay_ ? replay : record, replay_ ? "rb" : "wbx");
        if (!file_) throw std::runtime_error("Qwen4 tree fixture: open failed");
        try {
            char magic[8] = {'Q','4','T','R','E','E','F','1'};
            transfer(magic, sizeof magic);
            if (std::memcmp(magic, "Q4TREEF1", sizeof magic) != 0)
                throw std::invalid_argument("Qwen4 tree fixture: format mismatch");
        } catch (...) { std::fclose(file_); file_ = nullptr; throw; }
    }
    ~Qwen4TreeFixture() { if (file_) std::fclose(file_); }
    Qwen4TreeFixture(const Qwen4TreeFixture&) = delete;
    Qwen4TreeFixture& operator=(const Qwen4TreeFixture&) = delete;
    bool replay() const { return replay_; }
    Qwen4TokenTree proposal(int64_t position, int32_t anchor, int width,
                            const Qwen4TokenTree* candidate = nullptr) {
        if (position < 0 || width < 2 || width > 8 || anchor < 0 || anchor >= 248320 ||
            (!replay_ && (!candidate || candidate->n != width || candidate->token[0] != anchor)))
            throw std::invalid_argument("Qwen4 tree fixture: invalid request");
        int64_t key[3] = {position, anchor, width};
        int32_t parents[8] = {}, tokens[8] = {};
        if (!replay_) {
            std::copy_n(candidate->parent, width, parents);
            std::copy_n(candidate->token, width, tokens);
        }
        transfer(key, sizeof key); transfer(parents, sizeof parents); transfer(tokens, sizeof tokens);
        if (key[0] != position || key[1] != anchor || key[2] != width || tokens[0] != anchor)
            throw std::invalid_argument("Qwen4 tree fixture: trajectory key mismatch");
        const auto result = qwen4_token_tree(parents, tokens, width);
        if (!replay_ && std::fflush(file_) != 0) throw std::runtime_error("Qwen4 tree fixture: flush failed");
        return result;
    }
};

} // namespace strata::core
