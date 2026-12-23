#pragma once
// Included inside nemo, after Session. Disposable D13 lab probe: do not merge
// into a release branch. Counts where the exact sparse selections of one
// forced row land; no token IDs or selected positions leave the process.
namespace selection {
constexpr int top=dsa_detail::top, layers=architecture::graph.kv_pairs;
using Counts=std::array<std::array<int,3>,layers>;

// Teacher-force one row and split each target DSA's top 2048 of [0,tip) into
// [0,a), [a,b), [b,tip). Target DSAs come in block order.
inline Counts force(Session& s,int id,int a,int b) {
    auto each=[&](auto fn) {
        for(auto& stage:s.stages) {
            stage->select();
            for(auto& block:stage->blocks) if(block->dsa) fn(*stage,block->dsa->selected);
        }
    };
    if(int(s.tokens.size())<top) throw std::runtime_error("selection probe needs a sparse row");
    // Only single-row launches write these buffers. Batched prefill selects in
    // shared scratch, so after P they still describe some older row, or a
    // rejected draft on stages 0..2. Poison them in stream order before the row.
    s.discard();
    each([](Stage& stage,int* ids) {
        HIP_OK(hipMemsetAsync(ids,0xff,top*sizeof(int),stage.stream));
    });
    // Never decode(): that would let a draft overwrite the verified selection.
    // Every stage synchronizes its stream before forward returns.
    s.forward(&id,1);
    const int tip=int(s.tokens.size());
    Counts counts{};
    int n=0;
    Tokens rows(top);
    each([&](Stage&,const int* ids) {
        HIP_OK(hipMemcpy(rows.data(),ids,top*sizeof(int),hipMemcpyDeviceToHost));
        std::sort(rows.begin(),rows.end());
        // A surviving poison is -1. Distinct in-range rows prove a full rewrite.
        if(n>=layers || rows.front()<0 || rows.back()>=tip ||
           std::adjacent_find(rows.begin(),rows.end())!=rows.end())
            throw std::runtime_error("stale or invalid DSA selection");
        const int old=int(std::lower_bound(rows.begin(),rows.end(),a)-rows.begin());
        const int mid=int(std::lower_bound(rows.begin(),rows.end(),b)-rows.begin());
        counts[n++]={old,mid-old,top-mid};
    });
    if(n!=layers) throw std::runtime_error("missing DSA selection");
    return counts;
}
} // namespace selection
