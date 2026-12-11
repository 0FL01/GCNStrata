#include "strata/kernels/qwen4_ep_plan.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace K = strata::kernels;
void need(bool x, const char* why) { if (!x) throw std::runtime_error(why); }
size_t cases = 0, words = 0;
void check(const std::vector<int32_t>& ids, const std::array<unsigned long long,256>& ptrs) {
    const int cap = int(ids.size());
    std::vector<int> seen(cap, 0);
    std::vector<float> partial(cap * 19), original(partial.size()), gathered(partial.size(), -3.0f);
    for (int i = 0; i < cap; ++i) for (int c = 0; c < 19; ++c)
        original[i * 19 + c] = float(((i + 1) * (ids[i] + 1) * 131 + c * 71) % 4001 - 2000) * 0.0009765625f;
    for (int parity = 0; parity < 2; ++parity) {
        K::Qwen4EpPlan plan{};
        K::qwen4_ep_plan_fill(ids.data(), cap, parity, parity != 0, ptrs.data(), plan);
        need(plan.counts[2] == 0, "unexpected plan error");
        std::set<int> unique;
        int rows = 0;
        for (int e : ids) if ((e & 1) == parity) { unique.insert(e); ++rows; }
        need(plan.counts[0] == int(unique.size()) && plan.counts[1] == rows, "plan size");
        need(plan.start[0] == 0 && plan.start[plan.counts[0]] == rows, "start endpoints");
        int last_first = -1;
        for (int g = 0; g < plan.counts[0]; ++g) {
            need(plan.start[g] < plan.start[g + 1], "empty expert group");
            const int first = plan.row[plan.start[g]], expert = ids[first];
            need(first > last_first, "first-seen expert order"); last_first = first;
            need(plan.ptr[g] == ptrs[expert], "wrong expert bytes");
            int previous = -1;
            for (int i = plan.start[g]; i < plan.start[g + 1]; ++i) {
                const int row = plan.row[i];
                need(row >= 0 && row < cap && row > previous && ids[row] == expert, "group row order"); previous = row;
                need(plan.tok[i] == row / 8 && plan.dst[i] == (parity ? i : row), "slot or activation token");
                ++seen[row];
                for (int c = 0; c < 19; ++c) partial[plan.dst[i] * 19 + c] = original[row * 19 + c];
            }
        }
        for (int i = 0; i < rows; ++i) for (int c = 0; c < 19; ++c)
            gathered[plan.row[i] * 19 + c] = partial[plan.dst[i] * 19 + c];
    }
    for (int n : seen) need(n == 1, "missing or duplicate original slot");
    need(std::memcmp(original.data(), gathered.data(), original.size() * sizeof(float)) == 0, "canonical contribution bits");
    for (int token = 0; token < cap / 8; ++token) for (int c = 0; c < 19; ++c) {
        float a = original[(token * 8) * 19 + c] * 0.03f;
        float b = gathered[(token * 8) * 19 + c] * 0.03f;
        for (int j = 1; j < 8; ++j) {
            a = std::fma(original[(token * 8 + j) * 19 + c], float(j + 1) * 0.03f, a);
            b = std::fma(gathered[(token * 8 + j) * 19 + c], float(j + 1) * 0.03f, b);
        }
        need(std::memcmp(&a, &b, sizeof a) == 0, "canonical reduction bits");
        ++words;
    }
    ++cases;
}
int main(int argc, char** argv) {
    try {
        std::array<unsigned long long,256> ptrs{};
        for (int i = 0; i < 256; ++i) ptrs[i] = 0x100000000ull + 1234567ull * (i + 1);
        std::mt19937 rng(91731);
        for (int T : {1, 2, 4, 8}) for (int c = 0; c < 2000; ++c) {
            std::vector<int32_t> ids(T * 8);
            for (int t = 0; t < T; ++t) {
                std::set<int> chosen;
                for (int j = 0; j < 8; ++j) {
                    int e;
                    do { e = c % 5 == 0 ? int(rng() % 16) : int(rng() % 256); if (c % 5 == 1) e &= ~1; if (c % 5 == 2) e |= 1; } while (!chosen.insert(e).second);
                    ids[t * 8 + j] = e;
                }
            }
            check(ids, ptrs);
        }
        if (argc == 2) {
            std::ifstream input(argv[1], std::ios::binary);
            need(bool(input), "actual route fixture open");
            std::vector<int32_t> route;
            int32_t v;
            while (input.read(reinterpret_cast<char*>(&v), sizeof v)) route.push_back(v);
            need(input.eof() && input.gcount() == 0 && route.size() % 8 == 0, "actual route fixture extent");
            for (int T : {1, 2, 4, 8}) for (size_t start = 0; start + T * 8 <= route.size(); start += T * 8)
                check(std::vector<int32_t>(route.begin() + start, route.begin() + start + T * 8), ptrs);
        }
        std::array<int32_t,64> invalid{};
        for (int bad : {-1, 256, 1000000000}) {
            invalid[17] = bad;
            for (int parity : {0, 1}) {
                K::Qwen4EpPlan p{};
                K::qwen4_ep_plan_fill(invalid.data(), 64, parity, true, ptrs.data(), p);
                need(p.counts[2] == 1, "invalid expert not marked");
            }
        }
        std::puts("Qwen4 EP plan: PASS (empty rank, all-one-rank skew, reuse, exact slots, canonical reduction, invalid routes)");
        std::printf("cases=%zu output_words=%zu\n", cases, words);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
