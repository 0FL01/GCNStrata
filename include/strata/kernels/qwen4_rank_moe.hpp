#pragma once

#include "strata/kernels/qwen4_moe_tp.hpp"
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// Native Q8_0 shared expert rows, packed independently on every rank.
// Original gate/up are [512,2048], down [2048,512]; rank owns 128/512 rows.
// gate_inp is the complete original BF16[2048] scalar gate on every rank.
struct Qwen4RankSharedWeights {
    const void* gate=nullptr;
    const void* up=nullptr;
    const void* down=nullptr;
    const uint16_t* gate_inp=nullptr;
};
struct Qwen4RankSharedLayout {
    static constexpr int gu_rows=128, down_rows=512;
    static constexpr size_t gu_row_bytes=(2048/32)*34;
    static constexpr size_t down_row_bytes=(512/32)*34;
    static constexpr size_t gate_bytes=gu_rows*gu_row_bytes;
    static constexpr size_t up_bytes=gate_bytes;
    static constexpr size_t down_bytes=down_rows*down_row_bytes;
    static constexpr size_t gate_inp_bytes=2048*sizeof(uint16_t);
    static constexpr size_t bank_bytes=gate_bytes+up_bytes+down_bytes+gate_inp_bytes;
};

// Input IDs are original [T,8] router order. First-seen expert grouping matches
// qwen4_moe_tp_plan_fill; plan dst/row retain original entry=token*8+slot.
// pointers[256] starts at packed bank (foreign) or gate-quarter (original).
// error_word is persistent, caller-zeroed, and ORed on malformed routing.
bool qwen4_rank_moe_plan(const int32_t* ids,const unsigned long long* pointers,
    Qwen4EpPlan* plan,int T,uint32_t* error_word,void* stream);

// Routed GU/down use native_qwen4_moe_tp_gu/down from qwen4_moe_tp.hpp.
// GU hq is [T*8,4] whole Q8_1 blocks in GROUPED entry order, 36 bytes/block.
// Gather rank r's four blocks to full_hq[grouped_entry,16] at block 4*r.
// GU does not scatter by dst: only down restores the original top8 order.
// Down parts are [T*8,512], original top8 slot order, no expert reduction yet.

// Shared GU input is full [T,2048] Q8_1, scratch gate/up each T*128 floats.
// hq is [T,4] whole Q8_1 blocks. Gather rank r at blocks [4*r,4*r+4)
// in full_hq[T,16] before shared down. Full original-shape Q8 dispatch is used.
bool qwen4_rank_shared_gu(const Qwen4RankSharedWeights& w,const void* input_q8,
    float* gate,float* up,void* hq,int T,void* stream);
// x is full cached mixed[T,2048]; g is T floats; out is compact[T,512].
// With gate_deferred=false, compute the original BF16 scalar gate and scale.
// With true, leave out unscaled; caller supplies its original raw gate below.
bool qwen4_rank_shared_down(const Qwen4RankSharedWeights& w,const float* x,
    const void* full_hq,float* g,float* out,int T,bool gate_deferred,void* stream);

// Original top8 weighted sum in slot order, then shared expert, without any
// partial-dot all-reduce. shared is compact[T,512], null when absent.
// raw_shared_gate=null means shared is already scaled; nonnull gives [T] raw
// logits and preserves native multiply-round-then-add shared gate behavior.
// Writes only full-stride bo[token*2048+rank*512 : +512].
bool qwen4_rank_moe_combine(const float* parts,const float* weights,
    const float* shared,const float* raw_shared_gate,float* bo,int T,int rank,void* stream);

} // namespace strata::kernels
