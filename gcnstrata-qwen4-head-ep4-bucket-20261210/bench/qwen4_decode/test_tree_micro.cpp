#ifdef NDEBUG
#undef NDEBUG
#endif
#include "strata/core/qwen4_tree_micro.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace strata::core;
static uint64_t cases = 0, parent_reads = 0;
static int maximum_slot = -1;

static uint64_t update(uint64_t parent, int row) {
    return (parent ^ uint64_t(row + 1)) * 1099511628211ULL;
}
static void check(const int32_t* parents, int n) {
    int32_t tokens[8]; for (int i = 0; i < 8; ++i) tokens[i] = 100 + i;
    const auto tree = qwen4_token_tree(parents, tokens, n);
    for (int cap : {2, 4}) {
        const auto plan = qwen4_tree_micro_plan(tree, cap);
        assert(plan.n == n && plan.groups == qwen4_micro_pipeline_groups(n, cap));
        uint64_t expected[8][8] = {}, scratch[8][4];
        for (int layer = 0; layer < 8; ++layer) {
            for (int slot = 0; slot < 4; ++slot) scratch[layer][slot] = 0xbad00000 + slot;
            for (int row = 0; row < n; ++row)
                expected[layer][row] = update(row ? expected[layer][parents[row]] : 23 + layer, row);
        }
        for (int group = 0; group < plan.groups; ++group) {
            const int first = plan.begin[group], last = plan.begin[group + 1];
            assert(first < last && first >= 0 && last <= n);
            for (int layer = 0; layer < 8; ++layer) {
                uint64_t state = 0;
                for (int row = first; row < last; ++row) {
                    const int parent = parents[row];
                    if (row == first || parent != row - 1) {
                        if (parent < 0) state = 23 + layer;
                        else {
                            const int slot = plan.slot[parent];
                            assert(slot >= 0 && slot < 4);
                            state = scratch[layer][slot]; ++parent_reads;
                        }
                    }
                    state = update(state, row);
                    assert(state == expected[layer][row]);
                    if (plan.save_mask & (1u << row)) {
                        const int slot = plan.slot[row];
                        assert(slot >= 0 && slot < 4);
                        maximum_slot = std::max(maximum_slot, slot);
                        scratch[layer][slot] = state;
                    } else assert(plan.slot[row] == -1);
                }
            }
        }
        ++cases;
    }
}
static void enumerate(int32_t* parents, int row, int n) {
    if (row == n) { check(parents, n); return; }
    for (int p = 0; p < row; ++p) { parents[row] = p; enumerate(parents, row + 1, n); }
}
int main() {
    unsetenv("STRATA_QWEN4_TREE_MICRO");
    assert(qwen4_tree_execution() == Qwen4TreeExecution::Serial);
    for (const char* value : {"", "-1", "2", "01", "true", "1 "}) {
        setenv("STRATA_QWEN4_TREE_MICRO",value,1);
        assert(qwen4_tree_execution() == Qwen4TreeExecution::Invalid && qwen4_tree_micro_requested());
    }
    setenv("STRATA_QWEN4_TREE_MICRO","0",1);
    assert(qwen4_tree_execution() == Qwen4TreeExecution::Serial && !qwen4_tree_micro_requested());
    setenv("STRATA_QWEN4_TREE_MICRO","1",1);
    assert(qwen4_tree_execution() == Qwen4TreeExecution::MicroPipeline);
    unsetenv("STRATA_QWEN4_TREE_MICRO");
    unsetenv("STRATA_DFLASH2_T");
    assert(qwen4_tree_micro_fixed_budget() == -1);
    for (const char* value : {"", "0", "1", "9", "02", "2 ", "8x"}) {
        setenv("STRATA_DFLASH2_T",value,1);
        assert(qwen4_tree_micro_fixed_budget() == -1);
    }
    for (int n=2;n<=8;++n) {
        const char value[2]={char('0'+n),0};setenv("STRATA_DFLASH2_T",value,1);
        assert(qwen4_tree_micro_fixed_budget()==n);
    }
    unsetenv("STRATA_DFLASH2_T");
    int32_t parents[8] = {-1};
    for (int n = 1; n <= 8; ++n) enumerate(parents, 1, n);
    assert(cases == 11828 && maximum_slot == 3 && parent_reads > 0);
    const auto t = qwen4_token_tree(parents, std::array<int32_t, 8>{1,2,3,4,5,6,7,8}.data(), 8);
    for (int invalid : {-1, 0, 1, 3, 5}) {
        bool rejected = false; try { (void) qwen4_tree_micro_plan(t, invalid); } catch (...) { rejected = true; }
        assert(rejected);
    }
    std::printf("PASS tree micro: %llu topologies/group caps; %llu per-layer parent reads; four slots maximum\n",
                (unsigned long long) cases, (unsigned long long) parent_reads);
}
