// Included inside strata::kernels after the retained native grouped kernels.
// Reuse their exact arithmetic with smaller output extents and full K.
bool native_qwen4_moe_tp_gu(const NativeExpertLayout& original,int rank,bool compact,
    const Qwen4EpPlan* p,int entries,const void* input,void* scratch,void* output,void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
    const auto shard=qwen4_moe_tp_layout(original,rank,compact);
    if(!shard.valid || entries<8 || entries>64 || entries%8 || !p || !input || !scratch || !output || !stream) return false;
    const auto s=static_cast<cudaStream_t>(stream);
    auto* gate=static_cast<float*>(scratch);auto* up=gate+entries*128;auto* h=up+entries*128;
    const auto* x=static_cast<const block_q8_1*>(input);
    const dim3 grid(32,unsigned(entries));
    if(original.gu_type==23) {
        // The real trunk uses IQ4_XS in layers0..7. Preserve its selected
        // mode7 LDS arithmetic; plain launch_gu<23> is a different dispatch.
        if(exp_mode()!=7 || g_old_kernels || g_grouped_v1) return false;
        const dim3 lds_grid(unsigned((2*shard.gu.n_ff+LDS_RB-1)/LDS_RB),unsigned(entries));
        const size_t bytes=size_t(LDS_NT)*size_t(shard.gu.n_embd/32)*sizeof(block_q8_1);
        native_gu_lds_kernel<23,1,true><<<lds_grid,256,bytes,s>>>(
            p->ptr,p->start,p->counts,p->tok,x,shard.gu,gate,up);
    }
    else if(original.gu_type==12) launch_gu<12>(grid,s,p->ptr,p->start,p->counts,p->tok,x,shard.gu,gate,up);
    else launch_gu<13>(grid,s,p->ptr,p->start,p->counts,p->tok,x,shard.gu,gate,up);
    const int n=entries*128;
    swiglu_entries_kernel<<<unsigned((n+255)/256),256,0,s>>>(gate,up,h,n);
    quantize_q8_1_kernel<<<unsigned((n+255)/256),256,0,s>>>(h,static_cast<block_q8_1*>(output),n);
    check("Qwen4 MoE TP gate/up rows");return true;
#else
    (void)original;(void)rank;(void)compact;(void)p;(void)entries;(void)input;(void)scratch;(void)output;(void)stream;
    return false;
#endif
}
bool native_qwen4_moe_tp_down(const NativeExpertLayout& original,int rank,bool compact,
    const Qwen4EpPlan* p,int entries,const void* input,float* parts,void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
    const auto shard=qwen4_moe_tp_layout(original,rank,compact);
    if(!shard.valid || entries<8 || entries>64 || entries%8 || !p || !input || !parts || !stream) return false;
    const auto s=static_cast<cudaStream_t>(stream);const auto* x=static_cast<const block_q8_1*>(input);
    const dim3 grid(64,unsigned(entries));
    if(original.d_type==13) launch_down<13>(grid,s,p->ptr,p->start,p->counts,p->dst,x,shard.down,parts);
    else launch_down<14>(grid,s,p->ptr,p->start,p->counts,p->dst,x,shard.down,parts);
    check("Qwen4 MoE TP down rows");return true;
#else
    (void)original;(void)rank;(void)compact;(void)p;(void)entries;(void)input;(void)parts;(void)stream;
    return false;
#endif
}


#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
namespace {
__global__ void q4_rank_moe_plan_kernel(const int32_t* ids,const unsigned long long* pointers,
    Qwen4EpPlan* plan,int entries,uint32_t* error_word) {
    if(threadIdx.x) return;
    qwen4_moe_tp_plan_fill(ids,entries,pointers,*plan);
    if(plan->counts[2] || plan->counts[1]!=entries) atomicOr(error_word,2u);
}
}
#endif
bool qwen4_rank_moe_plan(const int32_t* ids,const unsigned long long* pointers,
    Qwen4EpPlan* plan,int T,uint32_t* error_word,void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    if(!ids || !pointers || !plan || !error_word || !stream || T<1 || T>8) return false;
    q4_rank_moe_plan_kernel<<<1,64,0,static_cast<cudaStream_t>(stream)>>>(ids,pointers,plan,T*8,error_word);
    check("Qwen4 rank MoE canonical plan");return true;
#else
    (void)ids;(void)pointers;(void)plan;(void)T;(void)error_word;(void)stream;return false;
#endif
}
