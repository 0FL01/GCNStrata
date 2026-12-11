#include "strata/core/qwen4_native_composition.hpp"
#include <cassert>
#include <cstdio>

namespace body = strata::core::qwen4_native_composition;
int main() {
    const body::Controls good{"1", "g16-g32pp", "2", "1", "1", "1", nullptr};
    const auto on = body::parse(good);
    assert(on.requested && !on.error);
    assert(body::resolved_ok(on, {true, true, true, true, true, true}));
    assert(!body::resolved_ok(on, {true, false, true, true, true, true}));
    assert(!body::resolved_ok(on, {true, true, true, false, true, true}));
    assert(!body::resolved_ok(on, {true, true, true, true, false, true}));
    assert(!body::resolved_ok(on, {true, true, true, true, true, false}));
    const body::Config off{};
    for (int mask = 0; mask < 16; ++mask) {
        const body::Resolved r{bool(mask & 1), true, bool(mask & 2), true,
                               bool(mask & 4), bool(mask & 8)};
        const int n = int(r.experts) + int(r.hc) + int(r.dense) + int(r.router);
        assert(body::resolved_ok(off, r) == (n <= 1));
        assert(body::resolved_ok(on, r) == (n == 4));
    }
    for (const char* value : {static_cast<const char*>(nullptr), "", "0"}) {
        auto c = good; c.composition = value;
        assert(!body::parse(c).requested && !body::parse(c).error);
    }
    for (const char* value : {"true", "2", "01", " 1"}) {
        auto c = good; c.composition = value; assert(body::parse(c).error);
    }
    for (int field = 0; field < 5; ++field) {
        for (const char* value : {static_cast<const char*>(nullptr), "", "0", "true", "invalid"}) {
            auto c = good;
            const char** slots[] = {&c.experts, &c.hc, &c.dense, &c.router, &c.hc_hpa};
            *slots[field] = value; assert(body::parse(c).error);
        }
    }
    for (const char* value : {"1", "g16"}) {
        auto c = good; c.experts = value; assert(body::parse(c).error);
    }
    { auto c = good; c.hc = "1"; assert(body::parse(c).error); }
    { auto c = good; c.legacy_affine = "dot8"; assert(body::parse(c).error); }
    { auto c = good; c.legacy_affine = "0"; assert(!body::parse(c).error); }
    uint64_t total = 0;
    for (int owner = 0; owner < 4; ++owner) {
        uint64_t bytes = 0;
        for (int layer = owner * 10; layer < owner * 10 + 10; ++layer) {
            // Expert replacement increase, direct dense W4 per32 storage, and
            // two HC halves with down/up/inject FP16 decode sidecars.
            if (layer >= 8 && layer < 32) bytes += uint64_t(256) * (2359296 - 1900544);
            const uint64_t weights = layer % 4 == 3
                ? uint64_t(2048) * (8192 + 512 + 512) + uint64_t(4096) * 2048
                : uint64_t(2048) * (8192 + 4096) + uint64_t(4096) * 2048;
            bytes += weights / 32 * 22;
            bytes += uint64_t(2) * (8192 * 256 + 256 * 8192 + 8192 * 4) * 2;
        }
        assert(body::kExtraBytesPerOwner[owner] == bytes); total += bytes;
    }
    assert(total == body::kExtraBytes);
    std::puts("PASS_NATIVE_COMPOSITION_POLICY: exact controls, partial-profile rejection, four owner extents");
}
