#pragma once
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/qwen4_ep_plan.hpp"

namespace strata::kernels {
// Every rank owns contiguous complete output rows, never partial K dots.
// Foreign blobs pack [128 gate rows, 128 up rows, 512 down rows].
// Local original blobs are borrowed, beginning at their gate-quarter offset.
struct Qwen4MoeTpLayout {
    NativeExpertLayout gu{}, down{};
    size_t source[3]{}, packed[3]{}, extent[3]{}, bytes=0;
    bool valid=false;
};
inline Qwen4MoeTpLayout qwen4_moe_tp_layout(const NativeExpertLayout& original, int rank, bool compact) {
    Qwen4MoeTpLayout x;
    if (rank<0 || rank>3 || original.n_embd!=2048 || original.n_ff!=512 || original.tail_off ||
        (original.gu_type!=12 && original.gu_type!=13 && original.gu_type!=23) ||
        (original.d_type!=13 && original.d_type!=14)) return x;
    x.extent[0]=x.extent[1]=128*original.gu_row; x.extent[2]=512*original.d_row;
    x.source[0]=rank*x.extent[0]; x.source[1]=original.up_off+rank*x.extent[1];
    x.source[2]=original.down_off+rank*x.extent[2];
    x.packed[0]=0; x.packed[1]=x.extent[0]; x.packed[2]=x.extent[0]+x.extent[1];
    x.bytes=x.packed[2]+x.extent[2];
    x.gu=original; x.gu.n_ff=128;
    x.gu.up_off=compact?x.packed[1]:original.up_off;
    x.down=original; x.down.n_embd=512;
    x.down.down_off=compact?x.packed[2]:x.source[2]-x.source[0];
    x.valid=x.bytes*4==original.bytes;
    return x;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_MOETP_HD __host__ __device__
#else
#define STRATA_MOETP_HD
#endif
// Same first-seen grouping on every rank; dst keeps the original top-k slot.
STRATA_MOETP_HD inline void qwen4_moe_tp_plan_fill(const int32_t* ids, int entries,
    const unsigned long long* pointers, Qwen4EpPlan& plan) {
    plan.counts[0]=plan.counts[1]=plan.counts[2]=plan.counts[3]=0;plan.start[0]=0;
    if(entries<1 || entries>64 || entries%8) {plan.counts[2]=1;return;}
    int groups=0,rows=0;
    for(int i=0;i<entries;++i) {
        const int e=ids[i];if(e<0 || e>=256) {plan.counts[2]=1;continue;}
        bool first=true;for(int j=0;j<i;++j) if(ids[j]==e) first=false;
        if(!first) continue;
        if(!pointers[e]) {plan.counts[2]=1;continue;}
        plan.ptr[groups]=pointers[e];plan.start[groups]=rows;
        for(int j=i;j<entries;++j) if(ids[j]==e) {
            plan.dst[rows]=plan.row[rows]=j;plan.tok[rows]=j/8;++rows;
        }
        ++groups;
    }
    plan.start[groups]=rows;plan.counts[0]=groups;plan.counts[1]=rows;
}
#undef STRATA_MOETP_HD

// scratch: 3*entries*128 floats. hq: entries*4 original Q8_1 blocks.
bool native_qwen4_moe_tp_gu(const NativeExpertLayout& original, int rank, bool compact,
    const Qwen4EpPlan* plan, int entries, const void* input, void* scratch, void* hq, void* stream);
// hq: entries*16 all-gathered original Q8_1 blocks; parts: entries*512 floats.
bool native_qwen4_moe_tp_down(const NativeExpertLayout& original, int rank, bool compact,
    const Qwen4EpPlan* plan, int entries, const void* hq, float* parts, void* stream);
}
