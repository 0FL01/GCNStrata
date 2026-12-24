#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace nemo::engram {

// Value-initialize to reset. Copy with the accepted prefix, never speculative bytes.
struct Suffix {
    uint8_t win[256]{};
    uint8_t pend[4]{};
    uint16_t len{}, pending{};
};
static_assert(sizeof(Suffix) == 264 && std::is_trivially_copyable_v<Suffix>);

extern "C" {
struct NemoEngramDonor;
NemoEngramDonor* nemo_engram_open(const char* root, size_t length);
void nemo_engram_close(NemoEngramDonor* donor);
bool nemo_engram_step(const NemoEngramDonor* donor, Suffix* state, const char* data,
                      size_t length, uint32_t* rows);
}

struct Bridge {
    explicit Bridge(const std::string& root) : donor(nemo_engram_open(root.data(), root.size())) {
        if (!donor) throw std::runtime_error("engram: cannot load pinned donor tokenizer or lookup in " + root);
    }
    ~Bridge() { nemo_engram_close(donor); }
    Bridge(const Bridge&) = delete;
    Bridge& operator=(const Bridge&) = delete;

    // Only normal Tekken bytes. Output is 24 global rows or all UINT32_MAX.
    void feed(Suffix& state, std::string_view bytes, uint32_t* row_ids) const {
        if (!row_ids || !nemo_engram_step(donor, &state, bytes.data(), bytes.size(), row_ids))
            throw std::runtime_error("engram: donor tokenization failed");
    }
    void advance(Suffix& state, std::string_view bytes) const {
        if (!nemo_engram_step(donor, &state, bytes.data(), bytes.size(), nullptr))
            throw std::runtime_error("engram: suffix replay failed");
    }

private:
    NemoEngramDonor* donor;
};

} // namespace nemo::engram
