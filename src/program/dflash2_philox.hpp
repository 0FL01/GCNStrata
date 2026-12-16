#pragma once

#include "strata/kernels/sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace strata::draft61 {

// Same counter, rounds and 24-bit extraction as sampler.cu::philox_uniform.
inline float uniform(uint64_t seed, uint64_t position) {
    uint32_t x = uint32_t(position), y = uint32_t(position >> 32);
    uint32_t z = uint32_t(seed), w = uint32_t(seed >> 32);
    for (uint32_t j = 0; j < 10; ++j) {
        const uint64_t a = 0x9E3779B9ull * x, b = 0xBB67AE85ull * z;
        x = uint32_t(b >> 32) ^ y ^ j;
        y = uint32_t(b);
        z = uint32_t(a >> 32) ^ w;
        w = uint32_t(a);
    }
    return float(x >> 8) * (1.f / 16777216.f);
}

constexpr int width = 16, samples = 32;
using Scores = std::array<float, width>;

// The target sorts BEFORE the draw. A small logit error can move a token
// across the entire CDF. Integrate over uncertain rankings, not uniforms:
// the same known draw is used in every hypothetical verifier row. Odd DCT
// columns give antithetic, zero-mean, unit-variance, uncorrelated errors.
inline const auto& errors() {
    static const auto table = [] {
        std::array<Scores, samples> t{};
        for (int i = 0; i < samples; ++i)
            for (int j = 0; j < width; ++j)
                t[i][j] = float(std::sqrt(2.) * std::cos(3.141592653589793 * (i + .5) * (2*j + 1) / samples));
        return t;
    }();
    return table;
}

// Mirror sampled_tail_warp on the *available* conditional support (16,
// not the target's 20). Return the slot, since it indexes the next edge.
inline int pick(const Scores& score, const int32_t* ids, const kernels::SamplerParams& p, float u) {
    int order[width];
    for (int i = 0; i < width; ++i) {
        int j = i;
        while (j > 0) {
            const int a = order[j - 1];
            if (score[a] > score[i] || (score[a] == score[i] && ids[a] < ids[i])) break;
            order[j--] = a;
        }
        order[j] = i;
    }
    double weights[width];
    int n = width;
    const auto normalize = [&](float scale) {
        double sum = 0;
        const double mx = score[order[0]] * scale;
        for (int j = 0; j < n; ++j) {
            weights[j] = std::exp(double(score[order[j]] * scale) - mx);
            sum += weights[j];
        }
        return sum;
    };
    if (p.top_p < 1.f) {
        const double total = normalize(1.f);
        double cum = 0;
        for (int j = 0; j < n; ++j) {
            cum += weights[j] / total;
            if (cum >= p.top_p) {
                n = std::min(n, std::max(j + 1, p.min_keep));
                break;
            }
        }
    }
    if (p.min_p > 0) {
        const float cutoff = score[order[0]] + std::log(p.min_p);
        while (n > 1 && score[order[n - 1]] < cutoff) --n;
    }
    const double total = normalize(1.f / p.temperature);
    double cum = 0;
    for (int j = 0; j < n; ++j) {
        cum += weights[j] / total;
        if (u < cum) return order[j];
    }
    return order[n - 1];
}

// No rejection sampler: propose a point prediction of the verifier's token.
// A direct inverse-CDF arm isolates the effect of rank uncertainty. Never
// read the old greedy suffix after deviating from its predecessor.
template<class Result>
int walk(Result& r, const float* lattice, const kernels::SamplerParams& p, uint64_t pos,
         const int32_t* consumed, int64_t count, int32_t anchor, int hist, bool direct) {
    static_assert(std::tuple_size<decltype(r.top_ids)>::value == std::tuple_size<decltype(r.tokens)>::value * width);
    auto proposed = r.tokens;
    int prev = 0, changed = 0;
    for (int s = 0; s < r.steps; ++s) {
        const float* edge = lattice + (s * width + prev) * width;
        const int32_t* ids = r.top_ids.data() + s * width;
        Scores center;
        int first = 0;
        for (int b = 0; b < width; ++b) {
            float v = edge[b];
            int hits = 0;
            for (int64_t j = std::max<int64_t>(0, count + s + 1 - hist); j <= count + s; ++j) {
                const int32_t id = j < count ? consumed[j] : j == count ? anchor : proposed[j - count - 1];
                hits += id == ids[b];
            }
            if (hits) {
                v = v <= 0 ? v * p.penalty_repeat : v / p.penalty_repeat;
                v -= float(hits) * p.penalty_freq + p.penalty_present;
            }
            if (!std::isfinite(v)) return 0; // keep the entire original walk
            center[b] = v;
            if (v > center[first]) first = b;
        }
        const float u = uniform(p.seed, pos + s);
        if (direct) {
            prev = pick(center, ids, p, u);
        } else {
            // Later edges lack true intermediate taps. Use a wider error
            // model there. These are untrained hypotheses, not fit scales.
            const float sigma = s == 0 ? .75f : 1.1f;
            int votes[width]{};
            for (const auto& error : errors()) {
                Scores score;
                for (int b = 0; b < width; ++b) score[b] = center[b] + sigma * error[b];
                ++votes[pick(score, ids, p, u)];
            }
            prev = first;
            // Retain the mode of the logits on an inconclusive vote.
            for (int b = 0; b < width; ++b)
                if (votes[b] > votes[prev] + (prev == first ? 2 : 0)) prev = b;
        }
        proposed[s] = ids[prev];
        changed += proposed[s] != r.tokens[s];
    }
    r.tokens = proposed;
    return changed;
}

} // namespace strata::draft61
