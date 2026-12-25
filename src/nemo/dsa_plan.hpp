#pragma once
// Included inside nemo::dsa_detail (and directly in host tests).
// Pure C++ DSA geometry and two-phase workspace planner (no HIP dependencies).

constexpr int dim = 256, heads = 16, idim = 128, ih = 4, top = 2048;
constexpr int tile = 32, stride = dim + 2;

constexpr int score_pitch(int last) { return (last + 31) / 32 * 32; }

// Exact histogram CTA count launched by select_rows (non-decode path):
// multi-row >= 65536 stripes across 64 CTAs (16384 words/row); singleton
// >= 65536 uses 256 CTAs (65536 words/row); < 65536 uses ceil(last/256) CTAs.
constexpr int hist_blocks(int rows, int last) {
    return (rows > 1 && last >= 65536) ? 64
         : (last >= 65536 ? 256 : (last + 255) / 256);
}

constexpr size_t hist_words_per_row(int rows, int last) {
    return size_t(hist_blocks(rows, last)) * 256;
}

static_assert(((top + 1 + 255) / 256) * 256 >= 512, "histogram buffer must cover 512-word compact offsets");

constexpr size_t select_group_words(int rows, int last) {
    return size_t(rows) * (size_t(score_pitch(last)) + hist_words_per_row(rows, last) + 2);
}

// Minimum balanced group count G in [1..sparse] such that every group g in
// [0..G) fits in sel_avail under its own (rows_g, last_g). Checking every
// group handles non-monotonic jumps around 65536 (64 -> up to 256 blocks)
// and singleton groups (rows == 1 -> 256 blocks).
inline int plan_select_groups(int first, int sparse, size_t sel_avail) {
    if (sparse <= 0) return 0;
    for (int g = 1; g <= sparse; ++g) {
        const int base = sparse / g, extra = sparse % g;
        int off = 0;
        bool ok = true;
        for (int i = 0; i < g; ++i) {
            const int rows = base + (i < extra ? 1 : 0);
            const int glast = first + off + rows - 1;
            if (select_group_words(rows, glast) > sel_avail) {
                ok = false;
                break;
            }
            off += rows;
        }
        if (ok) return g;
    }
    throw std::runtime_error("insufficient DSA workspace");
}

inline int plan_attend_groups(int first, int rows, bool sparse, size_t avail) {
    if (rows <= 0) return 0;
    const int longest = sparse ? top : first + rows - 1;
    const size_t per_row = size_t(heads) * size_t((longest + tile - 1) / tile) * size_t(stride);
    const size_t cap = avail / per_row;
    if (cap < 1) throw std::runtime_error("insufficient DSA workspace");
    return int((size_t(rows) + cap - 1) / cap);
}

// Two-phase lifetime-aliased workspace layout (offsets in 4-byte float words):
//   Phase 0 (KV/index write):  [bk | bv | bik] -> dead after store
//   Phase 1 (sparse select):   [ids | biq | biw | sel:(bin -> scores|hist|state)]
//                              biq/biw/bin/scores/hist/state die before Phase 2;
//                              only ids[0 .. sparse*top) survives into Phase 2.
//   Phase 2 (Q + attend + Wo): [ids | bq | bo | parts]
struct BatchLayout {
    int dense, sparse;
    size_t bk, bv, bik, phase0_end;
    size_t ids, biq, biw, sel, sel_avail;
    size_t bq, bo, parts, attn_avail;

    static BatchLayout make(int pos, int n, size_t work_slots) {
        BatchLayout L{};
        L.dense = pos >= top ? 0 : (pos + n <= top ? n : top - pos);
        L.sparse = n - L.dense;

        L.bk = 0;
        L.bv = L.bk + size_t(n) * dim;
        L.bik = L.bv + size_t(n) * dim;
        L.phase0_end = L.bik + size_t(n) * idim;
        if (L.phase0_end > work_slots) throw std::runtime_error("insufficient DSA workspace");

        L.ids = 0;
        L.biq = L.ids + size_t(L.sparse) * top;
        L.biw = L.biq + size_t(L.sparse) * ih * idim;
        L.sel = L.biw + size_t(L.sparse) * ih;
        if (L.sparse > 0) {
            if (L.sel + size_t(L.sparse) * 3072 > work_slots)
                throw std::runtime_error("insufficient DSA workspace");
            L.sel_avail = work_slots - L.sel;
        } else {
            L.sel_avail = 0;
        }

        L.bq = size_t(L.sparse) * top;
        L.bo = L.bq + size_t(n) * heads * dim;
        L.parts = L.bo + size_t(n) * heads * dim;
        if (L.parts >= work_slots) throw std::runtime_error("insufficient DSA workspace");
        L.attn_avail = work_slots - L.parts;
        return L;
    }
};
