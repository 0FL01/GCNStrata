// Diagnostic host timeline for the ordinary layer-split prompt pipeline.
// This records existing waits; it adds no device operations or synchronizations.
#pragma once
#include "strata/prefill/moe_mmq.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

namespace strata::prefill::detail {
inline bool pp_trace_enabled() {
    static const bool on = [] { const char* p = std::getenv("STRATA_PREFILL_PIPE_TRACE"); return p && std::atoi(p) != 0; }();
    return on;
}
inline int64_t pp_trace_now() {
    if (!pp_trace_enabled()) return 0;
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline uint64_t pp_trace_next_request() {
    static std::atomic<uint64_t> next{0};
    return pp_trace_enabled() ? next.fetch_add(1, std::memory_order_relaxed) + 1 : 0;
}
struct PpTrace {
    struct MmqCount {
        int type, i, j, threads;
        int64_t w_rows, w_cols;
        bool compact;
        uint64_t shared_bytes, launches = 0, full_groups = 0, tail_groups = 0,
                 experts = 0, ctas = 0, rectangular_ctas = 0, useful_ctas = 0;
    };
    uint64_t request;
    int device;
    bool emit_chunk;
    int64_t lb, le, pos, rows, begin, work_end = 0;
    mmq::LaunchReceipt launch_receipt;
    std::vector<MmqCount> mmq_counts; // allocation/updates only with the trace enabled
    PpTrace(uint64_t request_, int device_, int64_t lb_, int64_t le_, int64_t pos_, int64_t rows_, bool emit_chunk_ = true)
        : request(request_), device(device_), emit_chunk(emit_chunk_), lb(lb_), le(le_), pos(pos_), rows(rows_), begin(pp_trace_now()) {}
    void span(const char* name, int64_t from, int64_t layer = -1) const {
        if (!begin) return;
        std::fprintf(stderr, "PFTRACE span request=%llu device=%d lb=%lld le=%lld pos=%lld rows=%lld layer=%lld name=%s start_us=%lld end_us=%lld\n",
            (unsigned long long)request,device,(long long)lb,(long long)le,(long long)pos,(long long)rows,
            (long long)layer,name,(long long)from,(long long)pp_trace_now());
    }
    void ready() { if (begin) work_end = pp_trace_now(); }
    void mmq_launch(const mmq::Product& p) {
        if (!begin || !p.launch_receipt || !p.launch_receipt->j) return;
        const auto& r = *p.launch_receipt;
        auto it = std::find_if(mmq_counts.begin(),mmq_counts.end(),[&](const MmqCount& c) {
            return c.type == p.type && c.w_rows == p.w_rows && c.w_cols == p.w_cols &&
                   c.i == r.i && c.j == r.j && c.compact == r.compact;
        });
        if (it == mmq_counts.end()) {
            mmq_counts.push_back({p.type,r.i,r.j,r.threads,p.w_rows,p.w_cols,r.compact,r.shared_bytes});
            it = mmq_counts.end()-1;
        }
        ++it->launches;
        it->full_groups += p.n == mmq::kGatherGroupMax;
        it->tail_groups += p.n < mmq::kGatherGroupMax;
        it->experts += p.n; it->ctas += r.ctas;
        it->rectangular_ctas += r.rectangular_ctas; it->useful_ctas += r.useful_ctas;
    }
    void routing(int64_t layer, bool mmq, int gt, int dt, const std::vector<int32_t>& counts,
                 const std::vector<int32_t>& order, int group, int sort_mode = 0,
                 bool sort_applied = false, size_t sort_span = 0) const {
        if (!begin) return;
        int64_t total = 0, actual_max = 0, sum_max = 0, padded8 = 0, padded32 = 0;
        std::vector<int32_t> sorted;
        sorted.reserve(order.size());
        for (int32_t e : order) { total += counts[(size_t)e]; actual_max = std::max<int64_t>(actual_max,counts[(size_t)e]); sorted.push_back(counts[(size_t)e]); }
        auto grid = [group](const std::vector<int32_t>& v, int tile) {
            int64_t padded = 0;
            for (size_t j = 0; j < v.size(); j += (size_t)group) {
                const size_t end = std::min(v.size(), j + (size_t)group);
                int32_t mx = 0;
                for (size_t k=j; k<end; ++k) mx=std::max(mx,v[k]);
                padded += (int64_t)(end-j) * ((mx + tile-1)/tile) * tile;
            }
            return padded;
        };
        sum_max=grid(sorted,1); padded8=grid(sorted,8); padded32=grid(sorted,32);
        std::sort(sorted.begin(),sorted.end());
        const int64_t sorted8=grid(sorted,8), sorted32=grid(sorted,32);
        const int p50=sorted.empty()?0:sorted[sorted.size()/2];
        const int p90=sorted.empty()?0:sorted[(sorted.size()*9)/10];
        std::fprintf(stderr, "PFTRACE route request=%llu device=%d lb=%lld le=%lld pos=%lld rows=%lld layer=%lld mmq=%d gu_type=%d down_type=%d experts=%zu routes=%lld p50=%d p90=%d max=%lld group_max_rows=%lld padded8=%lld padded32=%lld sorted8=%lld sorted32=%lld sort_mode=%d sort_applied=%d sort_span=%zu full_groups=%zu tail_experts=%zu sort_tail_kept=%zu\n",
            (unsigned long long)request,device,(long long)lb,(long long)le,(long long)pos,(long long)rows,(long long)layer,
            (int)mmq,gt,dt,order.size(),(long long)total,p50,p90,(long long)actual_max,(long long)sum_max,
            (long long)padded8,(long long)padded32,(long long)sorted8,(long long)sorted32,
            sort_mode,(int)sort_applied,sort_span,order.size()/(size_t)group,order.size()%(size_t)group,
            sort_applied && sort_mode == 1 ? order.size()-sort_span : (size_t)0);
    }
    ~PpTrace() {
        if (!begin || !emit_chunk) return;
        std::fprintf(stderr, "PFTRACE chunk request=%llu device=%d lb=%lld le=%lld pos=%lld rows=%lld start_us=%lld work_end_us=%lld end_us=%lld\n",
            (unsigned long long)request,device,(long long)lb,(long long)le,(long long)pos,(long long)rows,
            (long long)begin,(long long)work_end,(long long)pp_trace_now());
        for (const auto& c : mmq_counts)
            std::fprintf(stderr, "PFTRACE mmq request=%llu device=%d lb=%lld le=%lld pos=%lld rows=%lld backend=qwen4_resident type=%d w_rows=%lld w_cols=%lld I=%d J=%d threads=%d shared_bytes=%llu compact=%d launches=%llu full_groups=%llu tail_groups=%llu experts=%llu ctas=%llu rectangular_ctas=%llu useful_ctas=%llu\n",
                (unsigned long long)request,device,(long long)lb,(long long)le,(long long)pos,(long long)rows,
                c.type,(long long)c.w_rows,(long long)c.w_cols,c.i,c.j,c.threads,(unsigned long long)c.shared_bytes,(int)c.compact,
                (unsigned long long)c.launches,(unsigned long long)c.full_groups,(unsigned long long)c.tail_groups,
                (unsigned long long)c.experts,(unsigned long long)c.ctas,(unsigned long long)c.rectangular_ctas,
                (unsigned long long)c.useful_ctas);
    }
};
} // namespace strata::prefill::detail
