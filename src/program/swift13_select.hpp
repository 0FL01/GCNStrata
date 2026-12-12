#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace swift13 {
// Frozen synthetic experiment. Row-major little-endian float32, exported by swift13_select.py.
struct Selector {
    float w[28][16]{}, b[16]{}, v[16]{};
    bool active = false, rank = false;

    Selector() {
        const char* mode = std::getenv("STRATA_DFLASH2_SELECT");
        if (!mode) return;
        active = true;
        if (!std::strcmp(mode, "viterbi")) return;
        if (std::strcmp(mode, "rank")) throw std::runtime_error("unknown DFlash selector");
        const char* path = std::getenv("STRATA_DFLASH2_RANK_WEIGHTS");
        auto* f = path ? std::fopen(path, "rb") : nullptr;
        if (!f) throw std::runtime_error("missing DFlash rank weights");
        const bool ok = std::fread(w, sizeof w, 1, f) && std::fread(b, sizeof b, 1, f) &&
                        std::fread(v, sizeof v, 1, f) && std::fgetc(f) == EOF && !std::ferror(f);
        std::fclose(f);
        if (!ok) throw std::runtime_error("invalid DFlash rank weights");
        rank = true;
    }

    static int best(const float* x) { return int(std::max_element(x, x+16)-x); }
    static float partition(const float* x, float mx) {
        float sum = 0;
        for (int j = 0; j < 16; ++j) sum += std::exp(x[j]-mx);
        return std::log(sum);
    }

    // Vectorize across independent hidden units without approximating tanh or exp.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2")))
#endif
    float residual(const float* x) const {
        float a[16];
        std::copy_n(b, 16, a);
        for (int i = 0; i < 28; ++i) {
            float z = std::clamp(x[i], -10.f, 10.f);
            for (int j = 0; j < 16; ++j) a[j] += z*w[i][j];
        }
        float y = 0;
        for (int j = 0; j < 16; ++j) y += std::tanh(a[j])*v[j];
        return y;
    }

    // h ends at the pending anchor + our own earlier proposals, never rejected scratch.
    void rerank(const int32_t* ids, const float* u, const float* e, const float* suffix,
                const int32_t* h, int32_t anchor, int t, float* scores) const {
        const int win = best(e);
        float other = -INFINITY, mean = 0, vm = -INFINITY;
        for (int i = 0; i < 16; ++i) {
            if (i != win) other = std::max(other, u[i]);
            mean += (e[i]-u[i])/16;
            vm = std::max(vm, e[i]+suffix[i]);
        }
        const float um = u[best(u)], em = e[win], sm = suffix[best(suffix)], margin = u[win]-other;
        const float ue = partition(u, um), ee = partition(e, em);
        for (int i = 0; i < 16; ++i) {
            const int tok = ids[i];
            int count = 0, pair = 0, last = -1;
            bool triple = false;
            for (int k = 0; k < 128; ++k) if (tok == h[k]) {
                ++count;
                last = k;
                if (k && h[k-1] == h[127]) {
                    ++pair;
                    if (k >= 2 && h[k-2] == h[126]) triple = true;
                }
            }
            const float bonus = e[i]-u[i], value = e[i]+suffix[i];
            const float x[28] = {u[i]-um, e[i]-em, value-vm, suffix[i]-sm, bonus, bonus-mean,
                std::exp(e[i]-em-ee), std::exp(u[i]-um-ue), float(u[i]==um), float(e[i]==em),
                float(value==vm), margin, float(margin<0), t/6.f, float(t==0), float(t==1),
                std::log1p(float(count)), float(last==127), float(last>=120), std::log1p(float(pair)),
                float(triple), float(tok==anchor), float(tok<94), float(tok>=15 && tok<=24),
                float(tok>=94 && tok<256), float(tok<1024), float(tok>=16384), float(tok>=248000)};
            scores[i] = e[i]+residual(x);
        }
    }

    void choose(const int32_t* ids, const float* u, const float* edges, const int32_t* committed,
                size_t n, int32_t anchor, int32_t* out, float* scores) const {
        float suffix[7][16]{};
        // First row has just one predecessor. All later rows are full 16x16 transitions.
        for (int t = 5; t >= 0; --t) for (int i = 0; i < 16; ++i) {
            const float* row = edges+16+256*t+16*i;
            const float mx = row[best(row)], z = partition(row, mx);
            float value = -INFINITY;
            for (int j = 0; j < 16; ++j)
                value = std::max(value, (row[j]-mx-z)+suffix[t+1][j]);
            suffix[t][i] = value;
        }
        int32_t h[135];
        const size_t m = std::min<size_t>(n, 127);
        std::fill_n(h, 127-m, -1);
        if (m) std::copy_n(committed+n-m, m, h+127-m);
        h[127] = anchor;
        int prev = 0;
        for (int t = 0; t < 7; ++t) {
            const float* e = t ? edges+16+256*(t-1)+16*prev : edges;
            float* s = scores+16*t;
            if (rank) rerank(ids+16*t, u+16*t, e, suffix[t], h+t, anchor, t, s);
            else for (int j = 0; j < 16; ++j) s[j] = e[j]+suffix[t][j];
            prev = best(s);
            if (!std::isfinite(s[prev])) throw std::runtime_error("invalid DFlash scores");
            h[128+t] = out[t] = ids[16*t+prev];
        }
    }
};
} // namespace swift13
