#include "strata/kernels/qwen4_rank_partition.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace strata::kernels;
using P = Qwen4GdnPartition;
static std::uint64_t checks = 0;
static void require(bool value, const char* message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}
static float add(float a, float b) { volatile float c = a + b; return c; }
static std::uint32_t bits(float x) { std::uint32_t u; std::memcpy(&u, &x, sizeof u); return u; }

template<int W> static float original(std::array<float, W> lane) {
    for (int delta = W / 2; delta; delta /= 2) {
        const auto old = lane;
        for (int i = 0; i < W; ++i) lane[i] = add(old[i], old[i ^ delta]);
    }
    return lane[0];
}
template<int W> static float distributed(std::array<float, W> lane) {
    // The high XOR bits never change lane % 4.  Retain every original lane
    // accumulator, execute those original pairings, then rank XOR2 and XOR1.
    for (int delta = W / 2; delta >= 4; delta /= 2) {
        const auto old = lane;
        for (int r = 0; r < 4; ++r)
            for (int i = r; i < W; i += 4) lane[i] = add(old[i], old[i ^ delta]);
    }
    return add(add(lane[0], lane[2]), add(lane[1], lane[3]));
}

int main() {
    try {
        require(P::epsilon_matches(1e-6), "default double epsilon has the native float value");
        require(P::epsilon_matches(static_cast<double>(1e-6f)), "GGUF F32-expanded epsilon is admitted exactly");
        require(static_cast<double>(1e-6f) != 1e-6, "GGUF F32 reproduces failed double guard");
        require(!P::epsilon_matches(1e-5), "a different native epsilon is rejected");
        require(!P::epsilon_matches(std::nextafter(1e-6f, 0.0f)), "adjacent native float epsilon is rejected");
        std::vector<int> qkv(8192), state(P::full_state), value(4096), blocks(128);
        for (int rank = 0; rank < 4; ++rank) {
            for (int h = 0; h < P::hv; ++h)
                require(P::value_head(rank, h) % 16 == rank * 4 + h % 4, "GDN qh correspondence");
            for (int i = 0; i < P::channels; ++i) {
                const int global = P::qkv_row(rank, i);
                require(global >= 0 && global < 8192, "QKV row extent"); ++qkv[global];
            }
            for (int i = 0; i < P::values; ++i) {
                const int global = P::value_row(rank, i);
                require(global >= 0 && global < 4096, "value row extent"); ++value[global];
            }
            for (std::size_t i = 0; i < P::state; ++i) {
                const auto global = P::state_word(rank, i);
                require(global < P::full_state, "state word extent"); ++state[global];
            }
            for (int i = 0; i < P::values / 32; ++i) {
                const int block = P::q8_block(rank, i); ++blocks[block];
                for (int lane = 0; lane < 32; ++lane)
                    require(P::value_row(rank, i * 32 + lane) == block * 32 + lane,
                            "Q8_1 whole-block producer and lane order");
            }
        }
        for (const auto& map : {qkv, state, value, blocks})
            for (int n : map) require(n == 1, "partition must cover each canonical element exactly once");
        for (auto layout : {Qwen4LaneLayout::Q8Chunk8, Qwen4LaneLayout::KQuantPairs4,
                            Qwen4LaneLayout::Iq4XsBlock32}) {
            std::array<int, 4> count{};
            for (int k = 0; k < 8192; ++k) ++count[qwen4_lane_owner(layout, k)];
            for (int n : count) require(n == 2048, "format-aware balanced lane mapping");
        }
        std::uint32_t rng = 0x4a36f8d1;
        for (int trial = 0; trial < 100000; ++trial) {
            std::array<float, 64> a{};
            for (auto& x : a) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                const int exponent = int(rng % 61) - 30;
                x = std::ldexp(float(int((rng >> 8) % 2049) - 1024), exponent);
            }
            std::array<float, 32> b{};
            for (int i = 0; i < 32; ++i) b[i] = a[i];
            require(bits(original<64>(a)) == bits(distributed<64>(a)), "wave64 exact final tree");
            require(bits(original<32>(b)) == bits(distributed<32>(b)), "warp32 exact final tree");
        }
        // A regrouped contiguous-rank reduction is not the native XOR tree.
        std::array<float, 32> a{}; a[0] = 1e20f; a[1] = -1e20f; a[16] = 3.0f; a[17] = 4.0f;
        float regrouped = 0;
        for (int r = 0; r < 4; ++r) {
            float local = 0;
            for (int i = 8 * r; i < 8 * r + 8; ++i) local = add(local, a[i]);
            regrouped = add(regrouped, local);
        }
        require(bits(original<32>(a)) != bits(regrouped), "adversarial regrouping discriminator");
        std::printf("PASS %llu checks: GDN ownership, canonical state bijection, Q8 block order, exact native lane tree\n",
                    static_cast<unsigned long long>(checks));
    } catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
}
