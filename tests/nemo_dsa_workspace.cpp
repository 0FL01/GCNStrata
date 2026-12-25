// c++ -std=c++17 -O2 -UNDEBUG tests/nemo_dsa_workspace.cpp -o nemo_dsa_workspace && ./nemo_dsa_workspace
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace nemo::dsa_detail {
#include "../src/nemo/dsa_plan.hpp"
} // namespace nemo::dsa_detail

using namespace nemo::dsa_detail;

namespace {
constexpr size_t kScratchWords = size_t(25) << 20; // Must match memory.hpp::scratch_words (100 MiB)
constexpr int kTileRows = 256;

// Verify every consumer of Layer::workspace() fits within scratch_words.
void test_all_workspace_users() {
    // 1. mx_planes::load_planes (MXFP4 startup staging): ~99.003 MiB
    constexpr size_t experts = 512, hidden = 4096, latent = 768;
    constexpr size_t bank_blocks = experts * hidden * (latent / 32); // 50,331,648
    constexpr size_t chunk = bank_blocks / 16;                       // 3,145,728
    constexpr size_t mx_used = bank_blocks + 17 * chunk;             // 103,809,024 bytes
    constexpr size_t down_waves = bank_blocks / 256;
    constexpr size_t pages = down_waves / 256;                       // 768
    constexpr size_t mx_planes_words = mx_used / 4 + 4 + pages;      // 25,953,028
    static_assert(mx_used % 4 == 0);
    static_assert(mx_planes_words == 25953028);
    static_assert(mx_planes_words <= kScratchWords);

    // 2. moe::BatchScratch: ~70.053 MiB
    constexpr size_t picks = 10;
    constexpr size_t packed_bytes = (8 + 8 + 1) * sizeof(uint32_t); // 68 bytes
    constexpr size_t batch_scratch_bytes =
        size_t(kTileRows) * experts * 4 +
        size_t(kTileRows) * picks * 4 +
        size_t(kTileRows) * picks * 4 +
        size_t(kTileRows) * latent * 4 +
        size_t(kTileRows) * picks * hidden * 4 +
        size_t(kTileRows) * picks * latent * 4 +
        (size_t(kTileRows) * picks + experts) * 4 +
        (size_t(kTileRows) * picks + experts) * 4 +
        size_t(kTileRows) * picks * 4 +
        (size_t(kTileRows) * picks * hidden / 32) * packed_bytes;
    static_assert(batch_scratch_bytes % 4 == 0);
    static_assert(batch_scratch_bytes / 4 == 18363904);
    static_assert(batch_scratch_bytes <= kScratchWords * sizeof(float));

    // 3. moe::load_bank (stock MXFP4 staging): 60.75 MiB
    constexpr size_t stock_chunk = bank_blocks / 64;
    constexpr size_t load_bank_words = (bank_blocks + 17 * stock_chunk) / 4;
    static_assert(load_bank_words == 15925248);
    static_assert(load_bank_words <= kScratchWords);

    // 4. gdp::GDP: ~34.594 MiB
    constexpr size_t gdp_heads = 24, gdp_steps = 3, gdp_dk = 128, gdp_dv = 64;
    constexpr size_t gdp_nq = gdp_heads * gdp_dk, gdp_nk = gdp_steps * gdp_nq, gdp_nv = gdp_heads * gdp_dv;
    constexpr size_t gdp_channels = gdp_nq + gdp_nk + gdp_steps * gdp_nv;
    constexpr size_t gdp_words = size_t(kTileRows) * (2 * gdp_channels + gdp_heads + gdp_steps * gdp_heads + gdp_nv);
    static_assert(gdp_words == 9068544);
    static_assert(gdp_words <= kScratchWords);

    // 5. moe::Dense: 12.0 MiB
    constexpr size_t dense_words = size_t(kTileRows) * 12288;
    static_assert(dense_words == 3145728);
    static_assert(dense_words <= kScratchWords);

    // 6. mtp::MTP: 9.0 MiB
    constexpr size_t mtp_words = size_t(kTileRows) * 3 * 3072;
    static_assert(mtp_words == 2359296);
    static_assert(mtp_words <= kScratchWords);

    // 7. BasicDSA: uses work_slots == scratch_words
    assert(kScratchWords * 4 == 100ull * 1024 * 1024);
}

void test_expected_group_counts() {
    struct Case { int n, last, exp_sel, exp_att; };
    const Case cases[] = {
        // Full 256-row prefill tiles across 4K..500K at 100 MiB scratch:
        // attention always runs in 3 balanced groups (86+85+85); selection matches
        // or beats D15 (122 MiB) across all standard context checkpoints.
        {256,   4096, 1, 3},
        {256,   8192, 1, 3},
        {256,  16384, 1, 3},
        {256,  32768, 1, 3},
        {256,  49152, 1, 3},
        {256,  65535, 2, 3},
        {256,  65536, 1, 3},
        {256,  81920, 1, 3},
        {256, 100000, 2, 3},
        {256, 131072, 2, 3},
        {256, 163840, 2, 3},
        {256, 200000, 3, 3},
        {256, 262144, 3, 3},
        {256, 350000, 4, 3},
        {256, 400000, 5, 3},
        {256, 500000, 6, 3},
        // 128-row and 64-row micro-batches:
        {128,  65535, 1, 2},
        {128,  65536, 1, 2},
        {128, 163840, 1, 2},
        {128, 350000, 2, 2},
        {128, 500000, 3, 2},
        { 64,  65535, 1, 1},
        { 64,  65536, 1, 1},
        { 64, 350000, 1, 1},
        { 64, 500000, 2, 1},
    };
    for (const auto& c : cases) {
        const int pos = c.last - c.n;
        const auto L = BatchLayout::make(pos, c.n, kScratchWords);
        assert(L.dense == 0 && L.sparse == c.n);
        const int sg = plan_select_groups(pos + 1, L.sparse, L.sel_avail);
        const int ag = plan_attend_groups(pos + 1, L.sparse, true, L.attn_avail);
        if (sg != c.exp_sel || ag != c.exp_att) {
            std::fprintf(stderr, "mismatch n=%d last=%d got sel=%d att=%d expected %d/%d\n",
                         c.n, c.last, sg, ag, c.exp_sel, c.exp_att);
            assert(false);
        }
    }
}

void verify_layout_and_plan(int pos, int n, size_t work_slots, bool expect_no_singleton_if_multi) {
    const auto L = BatchLayout::make(pos, n, work_slots);
    assert(L.dense >= 0 && L.sparse >= 0 && L.dense + L.sparse == n);

    // Alignment: every q8_batch / float4 / H4 / uint4 buffer starts on a 16-byte (4-word) boundary.
    assert(L.bk % 4 == 0 && L.bv % 4 == 0 && L.bik % 4 == 0);
    assert(L.ids % 4 == 0 && L.biq % 4 == 0 && L.biw % 4 == 0 && L.sel % 4 == 0);
    assert(L.bq % 4 == 0 && L.bo % 4 == 0 && L.parts % 4 == 0);

    // Phase 0 bounds & disjointness
    assert(L.bk < L.bv && L.bv < L.bik && L.bik < L.phase0_end && L.phase0_end <= work_slots);

    // Phase 1 bounds & balanced selection groups
    if (L.sparse > 0) {
        assert(L.ids == 0);
        assert(L.biq == size_t(L.sparse) * top);
        assert(L.biw == L.biq + size_t(L.sparse) * ih * idim);
        assert(L.sel == L.biw + size_t(L.sparse) * ih);
        assert(L.sel + size_t(L.sparse) * 3072 <= work_slots);
        assert(L.sel + L.sel_avail == work_slots);

        const int first = pos + L.dense + 1;
        const int groups = plan_select_groups(first, L.sparse, L.sel_avail);
        assert(groups >= 1 && groups <= L.sparse);
        const int base = L.sparse / groups, extra = L.sparse % groups;
        int off = 0, min_r = L.sparse, max_r = 0;
        for (int g = 0; g < groups; ++g) {
            const int rows = base + (g < extra ? 1 : 0);
            min_r = std::min(min_r, rows);
            max_r = std::max(max_r, rows);
            const int glast = first + off + rows - 1;
            const int gpitch = score_pitch(glast);
            const size_t gbins = hist_words_per_row(rows, glast);
            assert(gpitch % 32 == 0 && gpitch >= glast);
            assert(gbins >= 512 && gbins % 256 == 0);
            const size_t need = size_t(rows) * (size_t(gpitch) + gbins + 2);
            assert(need == select_group_words(rows, glast));
            assert(L.sel + need <= work_slots);
            // Alignment of bins_out and state_out
            assert((L.sel + size_t(rows) * gpitch) % 4 == 0);
            assert((L.sel + size_t(rows) * (gpitch + gbins)) % 4 == 0);
            if (expect_no_singleton_if_multi && L.sparse >= 2) assert(rows >= 2);
            off += rows;
        }
        assert(off == L.sparse);
        assert(max_r - min_r <= 1);
    }

    // Phase 2 bounds & disjointness with ids[0 .. sparse*top)
    assert(L.bq == size_t(L.sparse) * top);
    assert(L.bo == L.bq + size_t(n) * heads * dim);
    assert(L.parts == L.bo + size_t(n) * heads * dim);
    assert(L.parts + L.attn_avail == work_slots);

    if (L.dense > 0) {
        const int ag = plan_attend_groups(pos + 1, L.dense, false, L.attn_avail);
        const int base = L.dense / ag, extra = L.dense % ag;
        int r = 0;
        for (int g = 0; g < ag; ++g) {
            const int sz = base + (g < extra ? 1 : 0);
            const int tiles = (pos + 1 + r + sz - 1 + tile - 1) / tile;
            assert(L.parts + size_t(sz) * heads * tiles * stride <= work_slots);
            r += sz;
        }
        assert(r == L.dense);
    }
    if (L.sparse > 0) {
        const int ag = plan_attend_groups(pos + L.dense + 1, L.sparse, true, L.attn_avail);
        const int base = L.sparse / ag, extra = L.sparse % ag;
        int r = 0;
        for (int g = 0; g < ag; ++g) {
            const int sz = base + (g < extra ? 1 : 0);
            assert(L.parts + size_t(sz) * heads * (top / tile) * stride <= work_slots);
            r += sz;
        }
        assert(r == L.sparse);
    }
}

void test_edge_sweep() {
    // Exhaustive n in [2..256] across all critical context boundaries up to 500K.
    for (int n = 2; n <= kTileRows; ++n) {
        const int positions[] = {
            0, 1, 31, 32, 2046, 2047, 2048, 2049,
            16384 - n, 16385 - n,
            65535 - n, 65536 - n, 65537 - n,
            131072 - n, 262144 - n, 350000 - n, 500000 - n
        };
        for (int pos : positions) {
            if (pos < 0 || pos + n > 500000) continue;
            verify_layout_and_plan(pos, n, kScratchWords, true);
        }
    }
    // Dense/sparse crossing neighborhood around 2048 and histogram cliff around 65536.
    for (int n : {2, 3, 4, 5, 7, 15, 16, 31, 32, 63, 64, 89, 90, 91, 127, 128, 187, 188, 255, 256}) {
        for (int pos = std::max(0, 2048 - n - 2); pos <= 2052; ++pos)
            verify_layout_and_plan(pos, n, kScratchWords, true);
        for (int pos = 65536 - n - 4; pos <= 65540; ++pos)
            verify_layout_and_plan(pos, n, kScratchWords, true);
    }

    // Adversarial tight budgets around 65536:
    // 1) Global last >= 65536, but splitting forces prefix group < 65536 (blocks 64 -> 256).
    {
        // first = 65300, sparse = 256 -> last = 65555 >= 65536.
        // G=1 needs 256*(65568+16384+2) = 20,979,712.
        // G=2: group 0 has rows=128, last=65427 < 65536 -> blocks=256, needs 16,765,184!
        // With sel_avail = 16,000,000, G=2 MUST be rejected and G=3 chosen (86*130946 = 11.26M).
        const int g = plan_select_groups(65300, 256, 16000000);
        assert(g == 3);
        const int g2 = plan_select_groups(65300, 256, 17000000);
        assert(g2 == 2);
    }
    // 2) Non-monotonicity around 65536 with forced singleton >= 65536:
    // first = 65534, sparse = 3 -> last = 65536.
    // G=1: 3 * (65536 + 16384 + 2) = 245,766.
    // G=2: group 0 (rows=2, last=65535 < 65536) needs 2 * 131,074 = 262,148!
    // G=3: each singleton needs 131,074 (including group 2 with rows=1, last=65536 -> blocks=256!).
    {
        assert(plan_select_groups(65534, 3, 250000) == 1);
        assert(plan_select_groups(65534, 3, 170000) == 3);
        assert(hist_blocks(1, 65536) == 256);
        assert(hist_blocks(2, 65536) == 64);
        assert(hist_blocks(2, 65535) == 256);
        bool threw = false;
        try {
            (void)plan_select_groups(65534, 3, 131073);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
    }
}

// Bit-exact monotone float->uint encoding matching dsa.hpp::score / score_tiled.
uint32_t encode_score(float s) {
    uint32_t u;
    std::memcpy(&u, &s, sizeof(u));
    if ((u << 1) == 0) u = 0; // tie -0.0f and +0.0f
    return u ^ ((u >> 31) ? ~0u : 0x80000000u);
}

// Host simulation of select_rows (non-decode path) operating directly on a
// shared flat uint32_t work buffer, verifying exact memory bounds, causality,
// 4-byte radix histogram/choose with hist_blocks(rows, last), compact/prefix
// reuse of hist as 512-word offsets, and bit-exact IDs + cutoff tie-breaking.
void sim_select_rows(const std::vector<std::vector<uint32_t>>& true_scores,
                     int row_base, uint32_t* scores, uint32_t* hist, uint32_t* state,
                     int* selected, int first, int rows,
                     uint32_t* work_begin, uint32_t* work_end) {
    const int last = first + rows - 1;
    const int pitch = score_pitch(last);
    const int blocks = hist_blocks(rows, last);
    const size_t bins = size_t(blocks) * 256;

    assert(scores >= work_begin && scores + size_t(rows) * pitch <= hist);
    assert(hist + size_t(rows) * bins <= state);
    assert(state + size_t(rows) * 2 <= work_end);

    // Poison scores/hist/state before running, just like reused scratch memory.
    std::fill_n(scores, size_t(rows) * pitch, 0xdeadbeefu);
    std::fill_n(hist, size_t(rows) * bins, 0xbaadf00du);
    std::fill_n(state, size_t(rows) * 2, 0xcafebabeu);

    // Causal score write: only [0, first + r) is written; [first + r, pitch) stays untouched.
    for (int r = 0; r < rows; ++r) {
        const int n = first + r;
        for (int i = 0; i < n; ++i)
            scores[size_t(r) * pitch + i] = true_scores[row_base + r][i];
    }

    if (rows == 1 && last <= 16384) {
        // Simulates resident<4/8/16>: does not touch hist/state.
        const int n = first;
        uint32_t prefix = 0, rank = top;
        for (int shift = 24; shift >= 0; shift -= 8) {
            uint32_t cnt[256] = {};
            const uint32_t mask = 0xffffff00u << shift;
            for (int i = 0; i < n; ++i)
                if ((scores[i] & mask) == prefix) ++cnt[(scores[i] >> shift) & 255];
            uint32_t acc = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t end = acc + cnt[b];
                if (acc < rank && rank <= end) {
                    prefix |= uint32_t(b) << shift;
                    rank -= acc;
                    break;
                }
                acc = end;
            }
        }
        int a = 0, e = top - int(rank);
        for (int i = 0; i < n; ++i) {
            if (scores[i] > prefix) selected[a++] = i;
            else if (scores[i] == prefix && e < top) selected[e++] = i;
        }
        assert(a == top - int(rank) && e == top);
        return;
    }

    // 4 radix passes: histogram (blocks x 256 per row) -> choose
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t mask = 0xffffff00u << shift;
        for (int r = 0; r < rows; ++r) {
            const int n = first + r;
            const uint32_t prefix = shift == 24 ? 0u : state[r * 2];
            uint32_t* h = hist + size_t(r) * bins;
            std::fill_n(h, bins, 0u);
            for (int b = 0; b < blocks; ++b) {
                for (int i = b * 256; i < n; i += blocks * 256) {
                    for (int t = 0; t < 256 && i + t < n; ++t) {
                        const uint32_t k = scores[size_t(r) * pitch + i + t];
                        if ((k & mask) == prefix) ++h[b * 256 + ((k >> shift) & 255)];
                    }
                }
            }
            const uint32_t rank = shift == 24 ? uint32_t(top) : state[r * 2 + 1];
            uint32_t acc = 0;
            bool found = false;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t total = 0;
                for (int b = 0; b < blocks; ++b) total += h[b * 256 + bin];
                const uint32_t end = acc + total;
                if (acc < rank && rank <= end) {
                    state[r * 2] = (shift == 24 ? 0u : state[r * 2]) | (uint32_t(bin) << shift);
                    state[r * 2 + 1] = rank - acc;
                    found = true;
                    break;
                }
                acc = end;
            }
            assert(found);
        }
    }

    // Compact + prefix reusing hist as 512-word offsets per row.
    assert(bins >= 512);
    for (int r = 0; r < rows; ++r) {
        const int n = first + r;
        const int chunk = (n + 255) / 256;
        const uint32_t cut = state[r * 2];
        const uint32_t ties_needed = state[r * 2 + 1];
        uint32_t* off = hist + size_t(r) * 512;
        // compact<false>
        for (int b = 0; b < 256; ++b) {
            uint32_t a = 0, e = 0;
            for (int i = b * chunk; i < (b + 1) * chunk && i < n; ++i) {
                const uint32_t k = scores[size_t(r) * pitch + i];
                if (k > cut) ++a;
                else if (k == cut) ++e;
            }
            off[b] = a;
            off[256 + b] = e;
        }
        // prefix
        uint32_t sa = 0, se = uint32_t(top) - ties_needed;
        for (int b = 0; b < 256; ++b) {
            uint32_t ca = off[b], ce = off[256 + b];
            off[b] = sa; sa += ca;
            off[256 + b] = se; se += ce;
        }
        assert(sa == uint32_t(top) - ties_needed);
        // compact<true>
        int* dst = selected + size_t(r) * top;
        for (int b = 0; b < 256; ++b) {
            uint32_t a = off[b], e = off[256 + b];
            for (int i = b * chunk; i < (b + 1) * chunk && i < n; ++i) {
                const uint32_t k = scores[size_t(r) * pitch + i];
                if (k > cut) {
                    assert(a < uint32_t(top));
                    dst[a++] = i;
                } else if (k == cut) {
                    if (e < uint32_t(top)) dst[e] = i;
                    ++e;
                }
            }
        }
    }

    // Verify masked causal tail was never overwritten.
    for (int r = 0; r < rows; ++r)
        for (int i = first + r; i < pitch; ++i)
            assert(scores[size_t(r) * pitch + i] == 0xdeadbeefu);
}

std::vector<int> reference_topk(const std::vector<uint32_t>& row, int n) {
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](int a, int b) {
        return row[a] == row[b] ? a < b : row[a] > row[b];
    });
    order.resize(top);
    const uint32_t cut = row[order.back()];
    auto ties = std::find_if(order.begin(), order.end(), [&](int i) { return row[i] == cut; });
    std::sort(order.begin(), ties);
    return order;
}

void simulate_batch_case(int pos, int n, size_t work_slots, int expected_sel_groups = -1) {
    const auto L = BatchLayout::make(pos, n, work_slots);
    std::vector<uint32_t> work(work_slots, 0x55555555u);

    // Phase 0: write bk/bv/bik and check bounds.
    std::fill_n(work.data() + L.bk, size_t(n) * dim, 0x10101010u);
    std::fill_n(work.data() + L.bv, size_t(n) * dim, 0x20202020u);
    std::fill_n(work.data() + L.bik, size_t(n) * idim, 0x30303030u);

    // Prepare deterministic synthetic scores with signed zeros, negative/positive values,
    // all-tied rows, heavy cutoff ties, and future keys outranking past keys.
    std::mt19937 rng(uint32_t(pos * 131 + n * 17 + 906));
    std::vector<std::vector<uint32_t>> true_scores(L.sparse);
    const int first = pos + L.dense + 1;
    for (int r = 0; r < L.sparse; ++r) {
        const int len = first + r;
        // Include extra future entries to verify causal masking ignores them.
        true_scores[r].resize(len + 4);
        for (int i = 0; i < len + 4; ++i) {
            float s = 0.f;
            if (r % 4 == 0) {
                s = (i % 2 == 0) ? 0.0f : -0.0f; // all-tied signed zeros
            } else if (r % 4 == 1) {
                s = float(int(rng() % 7) - 3);   // heavy cutoff ties
            } else if (r % 4 == 2) {
                s = (i >= len) ? 1e9f : float(int(rng() % 1024) - 512) * 0.25f;
            } else {
                s = (i % 13 == 0) ? 2.f : float(i % 2);
            }
            true_scores[r][i] = encode_score(s);
        }
    }

    // Phase 1: norm_query -> bin at sel, wiq -> biq, wiw -> biw, then all balanced select_rows -> ids
    int* ids = reinterpret_cast<int*>(work.data() + L.ids);
    if (L.sparse > 0) {
        std::fill_n(ids, size_t(L.sparse) * top, -1);
        std::fill_n(work.data() + L.sel, size_t(L.sparse) * 3072, 0x40404040u); // bin
        for (size_t i = 0; i < size_t(L.sparse) * ih * idim; ++i)
            work[L.biq + i] = uint32_t(0x60000000u + i);
        for (size_t i = 0; i < size_t(L.sparse) * ih; ++i)
            work[L.biw + i] = uint32_t(0x70000000u + i);

        const int groups = plan_select_groups(first, L.sparse, L.sel_avail);
        if (expected_sel_groups > 0) assert(groups == expected_sel_groups);
        const int base = L.sparse / groups, extra = L.sparse % groups;
        for (int g = 0, r = 0; g < groups; ++g) {
            const int rows = base + (g < extra ? 1 : 0);
            const int gfirst = first + r;
            const int glast = gfirst + rows - 1;
            uint32_t* scores = work.data() + L.sel;
            uint32_t* bins_out = scores + size_t(rows) * score_pitch(glast);
            uint32_t* state_out = bins_out + size_t(rows) * hist_words_per_row(rows, glast);
            sim_select_rows(true_scores, r, scores, bins_out, state_out,
                            ids + size_t(r) * top, gfirst, rows,
                            work.data() + L.sel, work.data() + work_slots);
            // Verify biq & biw survived intact across selection groups.
            for (size_t i = 0; i < size_t(L.sparse) * ih * idim; ++i)
                assert(work[L.biq + i] == uint32_t(0x60000000u + i));
            for (size_t i = 0; i < size_t(L.sparse) * ih; ++i)
                assert(work[L.biw + i] == uint32_t(0x70000000u + i));
            r += rows;
        }
    }

    // Snapshot ids before Phase 2, then simulate Phase 2 writes to bq, bo, parts.
    std::vector<int> saved_ids(ids, ids + size_t(L.sparse) * top);
    std::fill_n(work.data() + L.bq, size_t(n) * heads * dim, 0x80808080u);
    std::fill_n(work.data() + L.bo, size_t(n) * heads * dim, 0x90909090u);
    std::fill_n(work.data() + L.parts, L.attn_avail, 0xa0a0a0a0u);

    // Verify Phase 2 did not touch a single byte of ids, and every row matches reference_topk!
    for (int r = 0; r < L.sparse; ++r) {
        const auto ref = reference_topk(true_scores[r], first + r);
        for (int i = 0; i < top; ++i) {
            assert(ids[size_t(r) * top + i] == saved_ids[size_t(r) * top + i]);
            assert(ids[size_t(r) * top + i] == ref[i]);
        }
    }
}

void test_end_to_end_simulations() {
    // Pure dense
    simulate_batch_case(0, 16, kScratchWords);
    // Crossing 2048: sparse=1 (hits resident path) and sparse=2 (hits radix path)
    simulate_batch_case(2047, 2, kScratchWords, 1);
    simulate_batch_case(2046, 4, kScratchWords, 1);
    // Crossing 16384
    simulate_batch_case(16382, 5, kScratchWords, 1);
    // Around 65536 under full 100 MiB workspace
    simulate_batch_case(65533, 2, kScratchWords, 1); // last=65535 -> blocks=256
    simulate_batch_case(65534, 2, kScratchWords, 1); // last=65536 -> blocks=64
    simulate_batch_case(65533, 5, kScratchWords, 1); // crosses 65536 -> last=65537 -> blocks=64
    // Tight-budget forced splits around 65536 (non-monotonicity + singleton >= 65536!)
    // first=65534, sparse=3, last=65536:
    //   sel_base = 3 * 2564 = 7692; bin = 3 * 3072 = 9216;
    //   phase2 = 3*2048 + 2*3*4096 = 30720; parts needs >= 264192 -> work_slots >= 294912.
    //   For G=3 forced (sel_avail=170000): work_slots = 7692 + 170000? Wait, phase2 needs 294912,
    //   so use sparse=5, first=65532, last=65536 with work_slots = 5*2564 + 350000 = 362820!
    //   Wait: check phase2 for n=5: bq+bo+ids = 5*2048 + 10*4096 = 51200, attn_avail = 311620 >= 264192!
    //   And sel_avail = 350000:
    //     G=1: 5 * (65536 + 16384 + 2) = 409,610 > 350,000
    //     G=2: grp0 (rows=3, last=65534 < 65536) = 3 * 131,074 = 393,222 > 350,000
    //     G=3: grp0 (rows=2, last=65533 < 65536) = 2 * 131,074 = 262,148 <= 350,000
    //          grp1 (rows=2, last=65535 < 65536) = 2 * 131,074 = 262,148 <= 350,000
    //          grp2 (rows=1, last=65536 >= 65536 -> singleton blocks=256!) = 131,074 <= 350,000!
    simulate_batch_case(65531, 5, 5 * (top + ih * idim + ih) + 350000, 3);
    // Forced 2-group split with both groups >= 65536 (multi-row blocks=64)
    simulate_batch_case(65535, 6, 6 * (top + ih * idim + ih) + 360000, 2);
}
} // namespace

int main() {
    test_all_workspace_users();
    test_expected_group_counts();
    test_edge_sweep();
    test_end_to_end_simulations();
    std::puts("D16 two-phase DSA workspace planner, bounds, aliasing and radix ties exact");
    return 0;
}
