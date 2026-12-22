// H5W64 v1 packing: every wave class, the raw fallback and the device layout.
#include "../src/nemo/w64_pack.hpp"
#include <cassert>
#include <cstdio>
#include <random>

namespace {
using namespace nemo::w64_format;

unsigned bit(const u8* p, unsigned i) { return (p[i >> 3] >> (i & 7)) & 1; }

// The v1 reference decoder, with its own literals rather than the packer's.
unsigned reference(const u8* p, unsigned len, unsigned base, unsigned w, unsigned lane) {
    if (len == 98304) return p[64*w + lane];
    const u8* t = p + 320*(w >> 5) + 2*(w & 31);
    const unsigned v = t[0] | unsigned(t[1]) << 8, mode = v >> 14;
    const unsigned b = bit(p + 320*(w >> 5) + 64 + 8*(w & 31), lane);
    if (v == (64 | 64 << 7)) return base + b;
    const u8* tail = p + 15360;
    if (mode >= 2) {
        tail += 8*(v & 16383);
        if (mode == 3) return tail[lane];
        return base - 12 + ((tail[lane >> 1] >> ((lane & 1)*4)) & 15);
    }
    const bool rare = mode ? bit(tail + 8*(v & 16383), lane) : (lane == (v & 127) || lane == (v >> 7));
    return base - 1 + ((1 + b) ^ (unsigned(rare) << 1));
}

// Same addressing and byte selection as w64::Scales on the device.
unsigned device(const Image& im, int matrices, unsigned base, int m, int w, int lane) {
    const u8* h = im.bytes.data() + size_t(m)*head;
    std::uint32_t start;
    std::memcpy(&start, im.bytes.data() + starts_at(matrices) + 4*size_t(m), 4);
    const unsigned t = tag(h, w), mode = t >> 14, b = bit(h + mask_at(w), lane);
    unsigned code = 0;
    if (mode) {
        const size_t at = tails_at(matrices) + size_t(8)*(start + (t & 16383)) + (lane >> (3 >> (mode - 1)));
        assert(at < im.bytes.size());
        code = im.bytes[at];
    }
    if (mode < 2) {
        const bool rare = mode ? (code >> (lane & 7)) & 1 : unsigned(lane) == (t & 127) || unsigned(lane) == (t >> 7);
        return base - 1 + ((1 + b) ^ (unsigned(rare) << 1));
    }
    return mode == 2 ? base - 12 + ((code >> (4*(lane & 1))) & 15) : code;
}

void fill(int kind, u8* s, unsigned base, std::mt19937& rng) {
    auto put = [&](int i, unsigned e) { s[stride*i] = u8(e); };
    for (int i = 0; i < 64; ++i) put(i, base + (rng() & 1));
    auto exception = [&] { return rng() & 1 ? base + 2 : base - 1; };
    if (kind == Pair) { // one or two, including lanes 0 and 63
        put(rng() % 3 ? int(rng() % 64) : 0, exception());
        if (rng() & 1) put(rng() % 3 ? int(rng() % 64) : 63, exception());
    }
    if (kind == Bits) for (int i = 0; i < 64; i += 1 + int(rng() % 20)) put(i, exception());
    if (kind == Bits) for (int i : {5, 6, 7}) put(i, exception());
    if (kind == Nibbles) {
        for (int i = 0; i < 64; ++i) put(i, base - 12 + rng() % 16);
        put(1, base - 12);
        put(62, base + 3);
    }
    if (kind == Bytes) {
        for (int i = 0; i < 64; ++i) put(i, rng() % 256);
        put(0, 0);
        put(63, 255);
    }
}

void check(unsigned base) {
    std::mt19937 rng(base);
    constexpr int matrices = 8; // 0..4 uniform class, 5 mixed, 6 rare tails, 7 mixed until overflow
    std::vector<u8> src(size_t(matrices)*blocks*stride);
    for (auto& b : src) b = u8(rng());
    for (int m = 0; m < matrices; ++m) for (int w = 0; w < waves; ++w) {
        const unsigned r = rng() % 100;
        const int kind = m < 5 ? m : m == 5 ? int(r % 5) : m == 6 ? (r < 90 ? Plain : int(r - 90) / 2)
                                 : (r < 5 ? Nibbles : Bytes);
        fill(kind, src.data() + size_t(stride)*(size_t(m)*blocks + 64*w), base, rng);
    }
    const auto im = image(src.data(), matrices, base, 3);
    size_t v1 = 0, total = 0;
    std::vector<u8> out(blocks);
    for (int m = 0; m < matrices; ++m) {
        const u8* s = src.data() + size_t(m)*blocks*stride;
        const int size = pack(s, base, out.data());
        assert(size >= head && size <= blocks && size % 64 == 0);
        v1 += size;
        for (int w = 0; w < waves; ++w) for (int lane = 0; lane < 64; ++lane) {
            const unsigned e = s[stride*(64*w + lane)];
            assert(reference(out.data(), size, base, w, lane) == e);
            assert(device(im, matrices, base, m, w, lane) == e);
        }
        const auto one = image(s, 1, base, 1);
        if (m < 5) assert(one.count[m == Bytes ? int(Raw) : m] == size_t(waves));
        if (m == Plain) assert(one.fast == size_t(waves/4) && size == head);
        if (m == 7) assert(size == blocks);
    }
    assert(im.v1 == v1);
    for (auto n : im.count) total += n;
    assert(total == size_t(matrices)*waves);
}
} // namespace

int main() {
    check(120);
    check(121);
    std::puts("H5W64 v1: all classes, raw fallback and device layout decode exactly");
}
