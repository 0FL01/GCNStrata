#pragma once
// H5W64 v1 exponent packing. Host only, no HIP: also built by tests/nemo_w64.
//
// One matrix is one Down expert: 98304 MX blocks = 1536 waves of 64 lanes.
// v1 is 15360 fixed bytes (per 32 waves: 32 u16 tags, then 32 u64 low-bit
// masks), then variable tails, zero-padded to 64 bytes. A matrix that does not
// compress stays raw at 98304 bytes.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace nemo::w64_format {
using u8 = std::uint8_t;
using u64 = std::uint64_t;
constexpr int blocks = 98304, waves = blocks/64, head = waves*10;
constexpr int stride = 17; // GGUF MXFP4: one E8M0 byte, then 16 code bytes
constexpr unsigned plain = 64 | (64 << 7);
constexpr int tag_at(int w) { return 320*(w >> 5) + 2*(w & 31); }
constexpr int mask_at(int w) { return 320*(w >> 5) + 64 + 8*(w & 31); }
constexpr int tail_size(unsigned mode) { return mode == 1 ? 8 : mode == 2 ? 32 : 64; }
inline unsigned tag(const u8* p, int w) { return p[tag_at(w)] | unsigned(p[tag_at(w)+1]) << 8; }
inline void set_tag(u8* p, int w, unsigned v) { p[tag_at(w)] = u8(v); p[tag_at(w)+1] = u8(v >> 8); }

// out has room for `blocks` bytes. Returns the v1 length; `blocks` means raw.
inline int pack(const u8* src, unsigned base, u8* out) {
    int end = head;
    for (int w = 0; w < waves; ++w) {
        const u8* s = src + stride*64*w;
        u64 low = 0, rare = 0;
        unsigned lo = 255, hi = 0;
        for (int i = 0; i < 64; ++i) {
            const unsigned e = s[stride*i];
            lo = std::min(lo, e);
            hi = std::max(hi, e);
            low |= u64((e - base) & 1) << i;
            rare |= u64(e - base > 1) << i;
        }
        unsigned t = plain;
        if (rare) {
            const bool narrow = lo >= base-1 && hi <= base+2;
            if (narrow && __builtin_popcountll(rare) <= 2) {
                t = unsigned(__builtin_ctzll(rare)) | unsigned(63 - __builtin_clzll(rare)) << 7;
            } else {
                const unsigned mode = narrow ? 1 : lo >= base-12 && hi <= base+3 ? 2 : 3;
                if (end + tail_size(mode) > blocks - 64) {
                    for (int i = 0; i < blocks; ++i) out[i] = src[stride*i];
                    return blocks;
                }
                t = mode << 14 | unsigned(end - head)/8;
                if (mode == 1) std::memcpy(out + end, &rare, 8);
                if (mode == 2) for (int i = 0; i < 64; i += 2)
                    out[end + i/2] = u8((s[stride*i] + 12 - base) | (s[stride*(i+1)] + 12 - base) << 4);
                if (mode == 3) for (int i = 0; i < 64; ++i) out[end + i] = s[stride*i];
                end += tail_size(mode);
                if (mode >= 2) low = 0;
            }
        }
        set_tag(out, w, t);
        std::memcpy(out + mask_at(w), &low, 8);
    }
    const int size = (end + 63) & ~63;
    std::memset(out + end, 0, size - end);
    return size;
}

enum Class { Plain, Pair, Bits, Nibbles, Bytes, Raw, Classes };

// Device image of a bank. The v1 bytes are unchanged, only placed so that
// tags and masks need no directory:
//   heads   matrices * 15360
//   starts  matrices * u32, tail start in 8-byte units
//   tails   v1 tails with their padding, 64-byte aligned
// A raw matrix becomes mode-3 tags over its 98304 bytes, so the device has no
// separate raw case. Its head is the only overhead beyond v1 and the starts.
struct Image {
    std::vector<u8> bytes;
    std::size_t v1 = 0;                       // sum of v1 matrix lengths
    std::array<std::size_t, Classes> count{}; // waves per class
    std::size_t fast = 0;                     // aligned groups of four plain waves
};
constexpr std::size_t starts_at(int matrices) { return std::size_t(matrices)*head; }
constexpr std::size_t tails_at(int matrices) { return (starts_at(matrices) + 4*std::size_t(matrices) + 63) & ~std::size_t(63); }

inline Image image(const u8* src, int matrices, unsigned base, int threads = 8) {
    std::vector<u8> packed(std::size_t(matrices)*blocks);
    std::vector<int> size(matrices);
    std::atomic<int> next{0};
    auto work = [&] {
        for (int m; (m = next++) < matrices;)
            size[m] = pack(src + std::size_t(m)*stride*blocks, base, packed.data() + std::size_t(m)*blocks);
    };
    std::vector<std::thread> pool;
    try {
        for (int i = 1; i < std::min(threads, matrices); ++i) pool.emplace_back(work);
    } catch (...) {
        for (auto& t : pool) t.join();
        throw;
    }
    work();
    for (auto& t : pool) t.join();

    Image im;
    std::size_t end = tails_at(matrices);
    for (int m = 0; m < matrices; ++m) {
        im.v1 += size[m];
        end += size[m] == blocks ? blocks : size[m] - head;
    }
    im.bytes.resize(end);
    std::size_t at = tails_at(matrices);
    for (int m = 0; m < matrices; ++m) {
        const u8* p = packed.data() + std::size_t(m)*blocks;
        u8* h = im.bytes.data() + std::size_t(m)*head;
        const std::uint32_t start = std::uint32_t((at - tails_at(matrices))/8);
        std::memcpy(im.bytes.data() + starts_at(matrices) + 4*std::size_t(m), &start, 4);
        if (size[m] == blocks) {
            for (int w = 0; w < waves; ++w) set_tag(h, w, 3u << 14 | unsigned(8*w));
            std::memcpy(im.bytes.data() + at, p, blocks);
            at += blocks;
            im.count[Raw] += waves;
            continue;
        }
        std::memcpy(h, p, head);
        std::memcpy(im.bytes.data() + at, p + head, size[m] - head);
        at += size[m] - head;
        for (int w = 0; w < waves; w += 4) {
            int simple = 0;
            for (int i = w; i < w+4; ++i) {
                const unsigned t = tag(h, i);
                simple += t == plain;
                ++im.count[t == plain ? int(Plain) : int(Pair) + int(t >> 14)];
            }
            im.fast += simple == 4;
        }
    }
    return im;
}
} // namespace nemo::w64_format
