#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace strata::core {

// A target window contains its pending anchor at node zero.  All other nodes
// consume one proposed token after their parent.  Row order is topological;
// absolute position is base_position + depth, never base_position + row.
// This descriptor is trivially copied to fixed device staging before capture.
struct Qwen4TokenTree {
    static constexpr int kMax = 8;
    int32_t n = 0;
    int32_t parent[kMax] = {};
    int32_t token[kMax] = {};
    int32_t depth[kMax] = {};
    uint32_t ancestors[kMax] = {}; // includes the node itself
    int32_t at_depth[kMax][kMax] = {};
    // Three inputs before this node, oldest first.  A nonnegative index names
    // a qkv row. -3/-2/-1 name committed conv history slots 0/1/2.
    int32_t conv_source[kMax][3] = {};
    // GDN alone may visit the nodes depth-first, while all tensors and target
    // predictions keep their original row IDs. Only branching parents then
    // need a saved recurrent state; chains stay in registers until a fork.
    int32_t gdn_order[kMax] = {};
    uint32_t gdn_checkpoint_mask = 0;
};

inline Qwen4TokenTree qwen4_token_tree(const int32_t* parents, const int32_t* tokens,
                                      int n, int vocab = 248320) {
    if (!parents || !tokens || n < 1 || n > Qwen4TokenTree::kMax || vocab < 1)
        throw std::invalid_argument("Qwen4 token tree: invalid extent");
    Qwen4TokenTree t;
    t.n = n;
    for (int i = 0; i < Qwen4TokenTree::kMax; ++i)
        std::fill(std::begin(t.at_depth[i]), std::end(t.at_depth[i]), -1);
    for (int i = 0; i < n; ++i) {
        const int p = parents[i];
        if ((i == 0 && p != -1) || (i > 0 && (p < 0 || p >= i)) ||
            tokens[i] < 0 || tokens[i] >= vocab)
            throw std::invalid_argument("Qwen4 token tree: invalid node");
        for (int j = 1; j < i; ++j)
            if (parents[j] == p && tokens[j] == tokens[i])
                throw std::invalid_argument("Qwen4 token tree: duplicate child token");
        t.parent[i] = p;
        t.token[i] = tokens[i];
        t.depth[i] = p < 0 ? 0 : t.depth[p] + 1;
        t.ancestors[i] = (p < 0 ? 0u : t.ancestors[p]) | (1u << i);
        if (p >= 0) std::copy(std::begin(t.at_depth[p]), std::end(t.at_depth[p]),
                              std::begin(t.at_depth[i]));
        t.at_depth[i][t.depth[i]] = i;
        for (int j = 0; j < 3; ++j) {
            const int d = t.depth[i] - 3 + j;
            t.conv_source[i][j] = d < 0 ? d : t.at_depth[i][d];
        }
    }
    int children[Qwen4TokenTree::kMax] = {};
    for (int i = 1; i < n; ++i) ++children[t.parent[i]];
    for (int i = 0; i < n; ++i)
        if (children[i] > 1) t.gdn_checkpoint_mask |= 1u << i;
    uint32_t visited = 0;
    int node = 0;
    for (int i = 0; i < n; ++i) {
        t.gdn_order[i] = node;
        visited |= 1u << node;
        int next = -1;
        for (int p = node; p >= 0 && next < 0; p = t.parent[p])
            for (int j = p + 1; j < n; ++j)
                if (t.parent[j] == p && !(visited & (1u << j))) { next = j; break; }
        node = next;
    }
    return t;
}

struct Qwen4TreeAcceptance {
    int n_keep = 0;
    int32_t rows[Qwen4TokenTree::kMax] = {};
    int32_t emitted[Qwen4TokenTree::kMax] = {};
    int32_t bonus = -1;
};

// Follow target argmax only after every tree row has been computed.  The rows
// identify the single canonical input path to commit.  Output comprises each
// selected child's token and then the last row's target prediction (the next
// pending anchor); output count and committed-input count are equal.
inline Qwen4TreeAcceptance qwen4_tree_accept(const Qwen4TokenTree& t,
                                             const int32_t* target_argmax,
                                             int max_keep = Qwen4TokenTree::kMax) {
    if (!target_argmax || t.n < 1 || t.n > Qwen4TokenTree::kMax || max_keep < 1)
        throw std::invalid_argument("Qwen4 token tree: invalid acceptance extent");
    Qwen4TreeAcceptance a;
    int row = 0;
    while (a.n_keep < std::min(max_keep, t.n)) {
        a.rows[a.n_keep] = row;
        const int32_t next = target_argmax[row];
        if (next < 0) throw std::invalid_argument("Qwen4 token tree: invalid target prediction");
        a.emitted[a.n_keep++] = next;
        a.bonus = next;
        int child = -1;
        for (int j = row + 1; j < t.n; ++j)
            if (t.parent[j] == row && t.token[j] == next) { child = j; break; }
        if (child < 0) break;
        row = child;
    }
    return a;
}

// PLE hashes the previous two INPUT tokens; branches must not inherit the
// adjacent storage row.  The caller's committed predecessor pair is oldest first.
inline std::array<int32_t, 2> qwen4_tree_ple_prev(const Qwen4TokenTree& t, int row,
                                                std::array<int32_t, 2> committed) {
    if (row < 0 || row >= t.n) throw std::invalid_argument("Qwen4 token tree: PLE row");
    const int p = t.parent[row];
    if (p < 0) return committed;
    const int pp = t.parent[p];
    return {pp < 0 ? committed[1] : t.token[pp], t.token[p]};
}

} // namespace strata::core
