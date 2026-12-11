// Bounded, immutable copies of committed Qwen4 DFlash context taps.
// Tokens and target state belong to the existing conversation checkpoint. These
// optional features only improve proposals; they never authorize target reuse.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace strata::core {

struct DflashTapSnapshot {
    static constexpr int kTaps = 5, kMaxRows = 2048, kMaxWidth = 2048;
    int64_t first = 0, end = 0;  // [first,end), end is the processed input prefix
    int width = 0;
    std::vector<float> values;  // [end-first][5][width], ordinary pageable RAM

    bool valid(int64_t expected_end, int expected_width) const noexcept {
        return expected_width > 0 && expected_width <= kMaxWidth && width == expected_width &&
               first >= 0 && end == expected_end && end >= first && end - first <= kMaxRows &&
               values.size() == size_t(end - first) * kTaps * size_t(width);
    }
    int64_t rows() const noexcept { return end - first; }
    size_t bytes() const noexcept { return values.capacity() * sizeof(float); }
};

inline int64_t dflash_tap_complete_from(const int64_t* tags, int ring_rows, int64_t first, int64_t end) {
    if (!tags || ring_rows <= 0 || first < 0 || end < first) return end;
    int64_t at = end;
    first = std::max(first, end - std::min<int64_t>(end, ring_rows));
    while (at > first) {
        const int64_t q = at - 1;
        bool complete = true;
        for (int k = 0; k < DflashTapSnapshot::kTaps && complete; ++k)
            complete = tags[size_t(q % ring_rows) * DflashTapSnapshot::kTaps + k] == q;
        if (!complete) break;
        at = q;
    }
    return at;
}

// The caller has stopped every producer of these rows. Pending speculative rows
// have no complete tag and cannot enter the snapshot. A gap keeps only the last
// contiguous complete suffix; no holes or stale modulo-ring slots are accepted.
inline std::shared_ptr<const DflashTapSnapshot> dflash_tap_snapshot(
        const float* ring, const int64_t* tags, int ring_rows, int width, int64_t end, int64_t minimum = 0) {
    if (!ring || !tags || ring_rows <= 0 || width <= 0 || width > DflashTapSnapshot::kMaxWidth || end <= 0)
        return {};
    const int64_t first = std::max({int64_t(0), minimum, end - std::min(ring_rows, DflashTapSnapshot::kMaxRows)});
    if (first >= end) return {};
    const int64_t from = dflash_tap_complete_from(tags, ring_rows, first, end);
    if (from == end) return {};
    auto out = std::make_shared<DflashTapSnapshot>();
    out->first = from; out->end = end; out->width = width;
    const size_t stride = size_t(DflashTapSnapshot::kTaps) * width;
    out->values.resize(size_t(end - from) * stride);
    for (int64_t q = from; q < end;) {
        const int64_t count = std::min<int64_t>(end - q, ring_rows - q % ring_rows);
        std::memcpy(out->values.data() + size_t(q - from) * stride,
                    ring + size_t(q % ring_rows) * stride, size_t(count) * stride * sizeof(float));
        q += count;
    }
    return out;
}

// Call after clearing the destination tags for the new request. `expected_end`
// must come from the target's actual selected checkpoint/live processed prefix.
// Everything at and beyond that point remains invalid, including the last
// emitted but not yet processed token, rejected proposals and an edited suffix.
inline int64_t dflash_tap_restore(float* ring, int64_t* tags, int ring_rows, int width,
                                 const DflashTapSnapshot& snapshot, int64_t expected_end, int64_t minimum = 0) {
    if (!ring || !tags || ring_rows <= 0 || !snapshot.valid(expected_end, width)) return 0;
    const int64_t first = std::max({snapshot.first, minimum, expected_end - std::min<int64_t>(expected_end, ring_rows)});
    if (first >= expected_end) return 0;
    const size_t stride = size_t(DflashTapSnapshot::kTaps) * width;
    for (int64_t q = first; q < expected_end;) {
        const int64_t count = std::min<int64_t>(expected_end - q, ring_rows - q % ring_rows);
        std::memcpy(ring + size_t(q % ring_rows) * stride,
                    snapshot.values.data() + size_t(q - snapshot.first) * stride,
                    size_t(count) * stride * sizeof(float));
        for (int64_t r = q; r < q + count; ++r)
            for (int k = 0; k < DflashTapSnapshot::kTaps; ++k)
                tags[size_t(r % ring_rows) * DflashTapSnapshot::kTaps + k] = r;
        q += count;
    }
    return expected_end - first;
}

}  // namespace strata::core
