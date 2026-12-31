#pragma once

#ifdef STRATA_NEMO_MEMORY23
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace nemo::memory23 {
namespace detail {
#include STRATA_NEMO_MEMORY23

inline bool unit(const float* hidden, double* x) {
    if (!hidden) return false;
    double sum=0;
    for (int i=0;i<3072;++i) sum+=double(hidden[i])*hidden[i];
    if (!std::isfinite(sum) || sum<=0) return false;
    const double norm=std::sqrt(sum);
    for (int i=0;i<3072;++i) x[i]=hidden[i]/norm;
    return true;
}

template<std::size_t N>
inline void residual(const double* x, const int (&ids)[N], const float (&weights)[3072*N], float* scores) {
    double delta[N]={};
    for (int i=0;i<3072;++i)
        for (std::size_t j=0;j<N;++j) delta[j]+=x[i]*weights[i*N+j];
    for (std::size_t j=0;j<N;++j) {
        float& score=scores[ids[j]];
        if (!std::isfinite(score) || !std::isfinite(delta[j]) || std::abs(delta[j])<=.001) continue;
        // Reproduce trial.py's .7g wire representation and S23's fp32 parse.
        char text[32];
        const int n=std::snprintf(text,sizeof(text),"%.7g",std::clamp(delta[j],-48.,48.));
        if (n>0 && n<int(sizeof(text))) score+=std::strtof(text,nullptr);
    }
}
} // namespace detail

inline int route(const float* hidden, int size, bool notes, bool linked) {
    double x[3072];
    if (size<=0 || !detail::unit(hidden,x)) return 0;
    // Saturate on the final trained pressure axis, not a bypass above it.
    size=std::min(size,429999);
    const auto* w=detail::router;
    double score[3]={};
    for (int i=0;i<3072;++i)
        for (int j=0;j<3;++j) score[j]+=x[i]*w[i*3+j];
    w+=3072*3;
    for (int j=0;j<3;++j) {
        score[j]+=w[j];
        score[j]+=(3.*size/430000)*w[3+j];
    }
    // First argmax with both metadata bits suppressed, then observed recall vs base.
    if (score[1]>score[0] && score[1]>=score[2]) return 1;
    for (int j=0;j<3;++j) {
        if (notes) score[j]+=w[6+j];
        if (linked) score[j]+=w[9+j];
    }
    return score[2]>score[0] ? 2 : 0;
}

inline bool approve(const float* hidden, bool revision) {
    double x[3072];
    if (!detail::unit(hidden,x)) return false;
    double margin=0;
    for (int i=0;i<3072;++i) margin+=(x[i]-detail::center[i])*detail::direction[i];
    if (!std::isfinite(margin)) return false;
    if (margin>0 || !revision) return margin>0;
    double extra=0;
    for (int i=0;i<3072;++i) extra+=(x[i]-detail::revision_center[i])*detail::revision_direction[i];
    return std::isfinite(extra) && extra>.2;
}

inline void apply(const float* hidden, int head, float* scores) {
    double x[3072];
    if (!scores || (head!=1 && head!=2) || !detail::unit(hidden,x)) return;
    if (head==1) detail::residual(x,detail::write_ids,detail::write_weights,scores);
    else detail::residual(x,detail::recall_ids,detail::recall_weights,scores);
}
} // namespace nemo::memory23
#else
namespace nemo::memory23 {
inline int route(const float*, int, bool, bool) { return 0; }
inline bool approve(const float*, bool) { return false; }
inline void apply(const float*, int, float*) {}
} // namespace nemo::memory23
#endif
