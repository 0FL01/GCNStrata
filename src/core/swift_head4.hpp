#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace strata::core::swift {
constexpr int shortlist_size = 98304;

// Headerless little-endian i32 on the supported x86_64 host. Strict order
// preserves the global ID tie break through both levels of top-k.
inline std::vector<int> load_shortlist(const char* path, int vocab) {
    static_assert(sizeof(int) == 4);
    std::vector<int> ids(shortlist_size);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(int)) ||
        in.peek() != std::char_traits<char>::eof() || in.bad())
        throw std::runtime_error("invalid HEAD4 shortlist length");
    int prev = -1;
    for (int id : ids) {
        if (id <= prev || id >= vocab) throw std::runtime_error("invalid HEAD4 shortlist ID/order");
        prev = id;
    }
    return ids;
}

struct HeadPolicy {
    int64_t miss = -1, last = -1;
    uint64_t compact = 0, full = 0, misses = 0;
    bool sparse = false;

    // Only the pending anchor is observed. A drained early retry at the
    // same position is one logical ask. Distance counts committed rows.
    void choose(bool member, int64_t pos) {
        if (pos == last) return;
        last = pos;
        if (!member) { miss = pos; ++misses; }
        sparse = miss < 0 || pos - miss >= 32;
        if (sparse) ++compact;
        else ++full;
    }
};
}  // namespace strata::core::swift
