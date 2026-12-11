#include "strata/core/conversation_cache.hpp"
#include "strata/core/dflash_tap_cache.hpp"
#include "strata/core/serve_stop_bound.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {
using namespace strata::core;
int failures = 0;
void check(bool ok, const char* text) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", text); ++failures; }
}
struct Ring {
    int rows, width;
    std::vector<float> data;
    std::vector<int64_t> tags;
    Ring(int r, int n) : rows(r), width(n), data(size_t(r) * 5 * n, -1), tags(size_t(r) * 5, -1) {}
    void put(int64_t q, bool committed = true) {
        for (int k = 0; k < 5; ++k) {
            tags[size_t(q % rows) * 5 + k] = committed ? q : -1;
            for (int i = 0; i < width; ++i)
                data[(size_t(q % rows) * 5 + k) * width + i] = float(q * 100 + k * 10 + i);
        }
    }
    auto capture(int64_t end, int64_t minimum = 0) {
        return dflash_tap_snapshot(data.data(), tags.data(), rows, width, end, minimum);
    }
    int64_t restore(const DflashTapSnapshot& s, int64_t end, int64_t minimum = 0) {
        std::fill(tags.begin(), tags.end(), -1);  // the runtime's sink_begin
        return dflash_tap_restore(data.data(), tags.data(), rows, width, s, end, minimum);
    }
    bool contains(int64_t q) const {
        for (int k = 0; k < 5; ++k)
            if (tags[size_t(q % rows) * 5 + k] != q) return false;
        return true;
    }
    bool correct(int64_t q) const {
        if (!contains(q)) return false;
        for (int k = 0; k < 5; ++k)
            for (int i = 0; i < width; ++i)
                if (data[(size_t(q % rows) * 5 + k) * width + i] != float(q * 100 + k * 10 + i)) return false;
        return true;
    }
};
}

int main() {
    using namespace strata::core;
    Ring source(12, 2), restored(12, 2);
    for (int64_t q = 0; q < 10; ++q) source.put(q);
    auto checkpoint = source.capture(6);
    check(checkpoint && checkpoint->first == 0 && checkpoint->end == 6, "checkpoint ends at its processed input prefix");
    // A longer live branch has used the same ring since this checkpoint was saved.
    for (int64_t q = 10; q < 22; ++q) source.put(q);
    check(checkpoint && restored.restore(*checkpoint, 6) == 6, "edited suffix can restore an older immutable checkpoint");
    for (int64_t q = 0; q < 6; ++q) check(restored.correct(q), "restored checkpoint features retain exact values");
    check(!restored.contains(6) && !restored.contains(7), "pending output and edited suffix are not restored");
    check(restored.restore(*checkpoint, 7) == 0 && !restored.contains(0), "snapshot from another processed boundary is refused");
    check(restored.restore(*checkpoint, 6, 4) == 2 && !restored.contains(3) && restored.correct(4), "only the new request's needed tail is restored");
    restored.put(6); restored.put(7);
    auto live = restored.capture(8);
    check(live && live->first == 4 && live->end == 8, "fresh suffix appends to restored context without a hole");

    Ring wrap(12, 2);
    for (int64_t q = 350000 - 12; q < 350000; ++q) wrap.put(q);
    auto long_tail = wrap.capture(350000);
    check(long_tail && long_tail->rows() == 12 && restored.restore(*long_tail, 350000) == 12, "350K position ring wrap preserves the absolute boundary");
    for (int64_t q = 350000 - 12; q < 350000; ++q) check(restored.correct(q), "wrapped restore copies both ring segments");
    wrap.tags[size_t(349995 % wrap.rows) * 5 + 2] = -1;
    auto partial = wrap.capture(350000);
    check(partial && partial->first == 349996 && partial->rows() == 4, "one missing owner tap excludes the incomplete row and older prefix");
    wrap.tags[size_t(349999 % wrap.rows) * 5] = 349999 - wrap.rows;
    check(!wrap.capture(350000), "an old modulo-ring tag is not a committed current row");

    Ring stop(16, 2);
    for (int64_t q = 0; q < 4; ++q) stop.put(q);
    // The verifier computed six rows, but EOS/length allows only two input rows
    // to commit. Rejected scratch and the last emitted output are not context.
    const int32_t output[] = {7, 99, 8, 9, 10, 11};
    const int keep = serve_stop_bound(6, 20, output, [](int32_t token) { return token == 99; });
    check(keep == 2, "real stop bound clamps the accepted input prefix");
    for (int i = 0; i < 6; ++i) stop.put(4 + i, i < keep);
    auto stopped = stop.capture(4 + keep);
    check(stopped && stopped->end == 6 && stopped->rows() == 6, "STOP snapshot contains only committed rows");
    check(!stop.capture(10), "uncommitted future rows cannot be snapshotted as live context");
    check(restored.restore(*stopped, 6) == 6 && !restored.contains(6), "STOP continuation begins before pending EOS input");

    Ring bounded(2560, 1);
    for (int64_t q = 0; q < 2560; ++q) bounded.put(q);
    auto tail = bounded.capture(2560);
    check(tail && tail->rows() == 2048 && tail->first == 512, "each snapshot has at most 2048 rows");
    check(tail && tail->bytes() <= size_t(2048) * 5 * 2048 * sizeof(float), "Qwen4 snapshot payload is bounded by 80 MiB");
    check(!dflash_tap_snapshot(bounded.data.data(), bounded.tags.data(), 2560, 2049, 2560), "unexpected tensor width is rejected before allocation");
    DflashTapSnapshot malformed = *checkpoint;
    malformed.values.pop_back();
    check(restored.restore(malformed, 6) == 0, "truncated snapshot cannot publish valid tags");
    check(!restored.contains(5), "invalid snapshot leaves the destination empty");

    ConversationCheckpoint owner;
    owner.ids = {1, 2, 3, 4, 5, 6}; owner.dflash_taps = checkpoint;
    const std::vector<int64_t> matching_prompt = {1, 2, 3, 4, 5, 6, 9};
    const std::vector<int64_t> edited_prompt = {1, 2, 3, 4, 77, 6, 9};
    check(conversation_prefix(owner, matching_prompt, {}) == 6, "feature owner uses the actual target prefix selection");
    check(conversation_prefix(owner, edited_prompt, {}) == 0, "same-length checkpoint on an edited branch cannot authorize feature reuse");
    const size_t charged = owner.bytes();
    check(charged >= checkpoint->bytes(), "existing checkpoint accounting includes optional feature payload");
    std::weak_ptr<const DflashTapSnapshot> lifetime = checkpoint;
    ConversationCheckpoint copy = owner;
    checkpoint.reset(); owner = {};
    check(!lifetime.expired() && copy.dflash_taps->end == 6, "checkpoint copy retains immutable feature ownership");
    copy = {};
    check(lifetime.expired(), "eviction releases feature payload after its last owner");
    check(!dflash_tap_snapshot(nullptr, nullptr, 2560, 2048, 10), "a checkpoint without captured taps safely falls back");
    if (failures) return 1;
    std::puts("PASS dflash_tap_cache committed prefixes, checkpoint fallback, STOP, wrap, bounds and lifetime");
    return 0;
}
