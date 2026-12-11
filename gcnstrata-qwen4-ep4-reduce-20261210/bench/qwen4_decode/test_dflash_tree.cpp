#include "strata/core/qwen4_dflash_tree.hpp"
#include <array>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

using namespace strata::core;
static void need(bool x, const char* why) { if (!x) throw std::runtime_error(why); }
template<class T> static void read(std::ifstream& f, T* out, size_t n) {
    need(bool(f.read(reinterpret_cast<char*>(out), n * sizeof(T))), "truncated proposal fixture");
}

int main(int argc, char** argv) try {
    std::array<int32_t, 7 * 16> ids;
    std::array<float, 7 * 16 * 16> edge;
    for (int i = 0; i < 7 * 16; ++i) ids[i] = 1000 + i;
    edge.fill(-1000.0f);
    for (int d = 0; d < 7; ++d) for (int p = 0; p < 16; ++p) edge[(d * 16 + p) * 16] = 0;
    for (int budget = 2; budget <= 8; ++budget) {
        const auto t = qwen4_dflash_tree(17, ids.data(), edge.data(), 7, budget);
        for (int i = 1; i < budget; ++i) need(t.parent[i] == i - 1 && t.token[i] == ids[(i - 1) * 16], "dominant chain");
    }
    edge.fill(0.0f);
    const auto tie = qwen4_dflash_tree(17, ids.data(), edge.data(), 7, 8);
    for (int i = 1; i < 8; ++i) need(tie.parent[i] == 0 && tie.token[i] == ids[i - 1], "stable equal-score ordering");
    edge[0] = std::numeric_limits<float>::quiet_NaN();
    bool rejected = false;
    try { (void) qwen4_dflash_tree(17, ids.data(), edge.data(), 7, 8); }
    catch (const std::invalid_argument&) { rejected = true; }
    need(rejected, "nonfinite selector refusal");
    uint64_t cases = 0, nodes = 0;
    if (argc == 2) {
        std::ifstream f(argv[1], std::ios::binary); need(bool(f), "open proposal fixture");
        std::array<char, 8> magic; read(f, magic.data(), magic.size());
        need(std::string(magic.data(), magic.size()) == "Q4TREEP1", "proposal fixture magic");
        uint32_t n; read(f, &n, 1); need(n == 64, "bounded actual64 fixture");
        for (uint32_t a = 0; a < n; ++a) {
            int32_t anchor; read(f, &anchor, 1); read(f, ids.data(), ids.size()); read(f, edge.data(), edge.size());
            for (int budget = 2; budget <= 8; ++budget) {
                std::array<int32_t, 16> expected{}; read(f, expected.data(), 2 * budget);
                const auto t = qwen4_dflash_tree(anchor, ids.data(), edge.data(), 7, budget);
                for (int i = 0; i < budget; ++i)
                    need(t.parent[i] == expected[2 * i] && t.token[i] == expected[2 * i + 1], "actual candidate-only Python/C++ topology differs");
                ++cases; nodes += budget;
            }
        }
        need(f.peek() == std::ifstream::traits_type::eof(), "trailing proposal fixture bytes");
    } else need(argc == 1, "usage: test_dflash_tree [candidate-only-fixture]");
    std::printf("PASS candidate-only DFlash tree: stable ties, finite admission, dominant chain; actual topologies=%llu nodes=%llu\n",
                (unsigned long long) cases, (unsigned long long) nodes);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1;
}
