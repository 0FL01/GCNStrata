#pragma once

#include "strata/kernels/fused_gr.hpp"
#include <cstddef>

namespace strata::kernels {

// Complete BF16 rows with the original full-K dot order. An up shard owns
// 512 features in EACH of the four HC streams, not one whole HC stream.
struct Qwen4HcRankLayout {
    static constexpr int ranks=4, streams=4, features=2048, width=8192, low_rank=256;
    static constexpr int down_rows=64, feature_rows=512, up_rows=streams*feature_rows;
    static constexpr size_t norm_bytes=width*sizeof(float);
    static constexpr size_t down_bytes=size_t(down_rows)*width*sizeof(uint16_t);
    static constexpr size_t up_bytes=size_t(up_rows)*low_rank*sizeof(uint16_t);
    static constexpr size_t inject_bytes=size_t(streams)*width*sizeof(uint16_t);
    static constexpr size_t bank_bytes=norm_bytes+down_bytes+up_bytes+inject_bytes;
    static constexpr int down_source_row(int rank,int row) { return rank*down_rows+row; }
    static constexpr int up_source_row(int rank,int row) {
        return (row/feature_rows)*features+rank*feature_rows+row%feature_rows;
    }
};

// a[t] uses full-stride R[8192], rs[4], lo[256], inject[4], mixed[2048].
// Its weights are packed down[64,8192], up[4,512,256], full norm[8192]
// and full inject[4,8192] (or null). All weight pointers/eps agree across T.
// begin materializes the ENTIRE pending R update exactly once on this rank,
// computes native full-N RMS, writes own 64 lo columns and duplicate inject.
// R_out must equal R when apply is true; xn is T*8192 floats.
// Caller gathers lo[256] before finish. finish writes own 512 mixed columns,
// never updates R, and never applies pending again. Caller gathers mixed next.
// Strict gfx906 / Qwen4 / BF16 / T1..8 / rank0..3, no QFUSE or scaled HC.
// False is a prelaunch admission refusal, never a partial/fallback execution.
// All buffers remain caller-owned through graph replay; no allocation or sync.
bool qwen4_hc_rank_begin(const FusedGrArgs* a,int T,int rank,float* xn,void* stream);
bool qwen4_hc_rank_finish(const FusedGrArgs* a,int T,int rank,void* stream);

} // namespace strata::kernels
