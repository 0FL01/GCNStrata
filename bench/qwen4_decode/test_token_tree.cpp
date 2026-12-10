#include "strata/core/qwen4_token_tree.hpp"
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <vector>

using namespace strata::core;
static void need(bool x) { if (!x) throw std::runtime_error("tree host proof failed"); }

int main() {
    uint64_t trees = 0, nodes = 0, acceptances = 0, dfs_nodes = 0, checkpoints = 0;
    int32_t parent[8] = {-1}, token[8] = {};
    for (int i = 0; i < 8; ++i) token[i] = 100 + i;
    for (int n = 1; n <= 8; ++n) {
        std::function<void(int)> enumerate = [&](int i) {
            if (i < n) {
                for (int p = 0; p < i; ++p) { parent[i] = p; enumerate(i + 1); }
                return;
            }
            const auto t = qwen4_token_tree(parent, token, n);
            ++trees;
            uint32_t visited = 0, retained = 0, expected_mask = 0;
            int children[8] = {};
            uint64_t expected[8], saved[8] = {}, recurrent = 88172645463325252ull;
            auto advance = [&](uint64_t state, int row) { return state * 1099511628211ull ^ uint64_t(token[row]); };
            for (int row = 1; row < n; ++row) ++children[parent[row]];
            for (int row = 0; row < n; ++row) {
                expected[row] = advance(row ? expected[parent[row]] : recurrent, row);
                if (children[row] > 1) expected_mask |= 1u << row;
            }
            need(t.gdn_checkpoint_mask == expected_mask);
            int count = 0;
            for (int row = 0; row < n; ++row) count += (expected_mask >> row) & 1;
            need(count <= (n - 1) / 2);
            for (int ordinal = 0; ordinal < n; ++ordinal) {
                const int row = t.gdn_order[ordinal];
                need(row >= 0 && row < n && !(visited & (1u << row)));
                const int p = parent[row];
                need(ordinal ? (p >= 0 && (visited & (1u << p))) : (row == 0 && p == -1));
                if (ordinal && p != t.gdn_order[ordinal - 1]) {
                    need(retained & (1u << p));
                    recurrent = saved[p];
                }
                recurrent = advance(recurrent, row);
                need(recurrent == expected[row]);
                if (t.gdn_checkpoint_mask & (1u << row)) {
                    saved[row] = recurrent; retained |= 1u << row; ++checkpoints;
                }
                visited |= 1u << row; ++dfs_nodes;
            }
            need(visited == (1u << n) - 1);
            for (int row = 0; row < n; ++row) {
                std::vector<int> path;
                for (int p = row; p >= 0; p = parent[p]) path.insert(path.begin(), p);
                uint32_t mask = 0;
                for (int p : path) mask |= 1u << p;
                need(t.depth[row] == (int) path.size() - 1 && t.ancestors[row] == mask);
                for (int d = 0; d < (int) path.size(); ++d) need(t.at_depth[row][d] == path[d]);
                std::vector<int> previous{-3, -2, -1};
                previous.insert(previous.end(), path.begin(), path.end() - 1);
                for (int c = 0; c < 3; ++c)
                    need(t.conv_source[row][c] == previous[previous.size() - 3 + c]);
                const auto prev = qwen4_tree_ple_prev(t, row, {51, 52});
                std::vector<int> input_tokens{51, 52};
                for (auto it = path.begin(); it != path.end() - 1; ++it) input_tokens.push_back(token[*it]);
                need(prev[0] == input_tokens[input_tokens.size() - 2] && prev[1] == input_tokens.back());
                ++nodes;
            }
            // Every leaf/path plus all intermediate early-rejection boundaries.
            for (int leaf = 0; leaf < n; ++leaf) {
                int32_t pred[8];
                std::fill(std::begin(pred), std::end(pred), 999);
                std::vector<int> path;
                for (int p = leaf; p >= 0; p = parent[p]) path.insert(path.begin(), p);
                for (size_t k = 1; k < path.size(); ++k) pred[path[k - 1]] = token[path[k]];
                for (int cap = 1; cap <= n; ++cap) {
                    const auto a = qwen4_tree_accept(t, pred, cap);
                    const int keep = std::min<int>(cap, path.size());
                    need(a.n_keep == keep && a.bonus == pred[path[keep - 1]]);
                    for (int k = 0; k < keep; ++k)
                        need(a.rows[k] == path[k] && a.emitted[k] == pred[path[k]]);
                    ++acceptances;
                }
            }
        };
        enumerate(1);
    }
    auto rejected = [&](std::vector<int32_t> p, std::vector<int32_t> x) {
        bool yes = false;
        try { (void) qwen4_token_tree(p.data(), x.data(), (int) p.size()); }
        catch (const std::invalid_argument&) { yes = true; }
        need(yes);
    };
    rejected({0}, {1}); rejected({-1, 1}, {1, 2}); rejected({-1, -1}, {1, 2});
    rejected({-1, 0, 0}, {1, 2, 2}); rejected({-1}, {-1}); rejected({-1}, {248320});
    std::printf("PASS token-tree plan: %llu trees, %llu node paths/conv/PLE masks, %llu canonical acceptance cases, %llu DFS nodes, %llu fork checkpoints\n",
                (unsigned long long) trees, (unsigned long long) nodes, (unsigned long long) acceptances,
                (unsigned long long) dfs_nodes, (unsigned long long) checkpoints);
}
