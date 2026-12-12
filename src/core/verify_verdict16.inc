// Included next to verify_target_head.inc. One private mailbox per PP4 chain.
// Cache lines: PP3 ready, PP0 done, PP0 picks, then the two Q8_1 inputs.
// Never queue a waiting kernel. Both graphs drain on the normal TP4 streams.
namespace {
constexpr size_t v16Input = 2*kTopInput;
constexpr size_t v16Box = 192 + v16Input;
constexpr size_t v16Rows = 4*kTopRows;
constexpr size_t v16Bank = 4*kTopBytes;
constexpr size_t v16Sync = strata::kernels::kFusedGrSyncWords;
constexpr size_t v16Logits = 2*v16Rows*sizeof(float);
constexpr size_t v16Scratch0 = 256 + v16Input + v16Logits;
// Match the canonical width's HC dispatch (not just the T2 kernel). Only the
// first pair is real; duplicate those read-only inputs for other lanes.
constexpr size_t v16Scratch3 = 256 + 4*v16Sync + v16Input + 8*sizeof(float)*(4*2048+2048+256+4);
constexpr size_t v16ScalarOffset = (v16Scratch3 + 255) & ~size_t(255);
static_assert(sizeof(strata::kernels::HeadPick)*2 <= 32);
}

bool Verifier::verdict_setup(std::string& err) {
    using namespace strata::kernels;
    auto& v = verdict_;
    const char* mode = std::getenv("STRATA_VERDICT16");
    if (!mode) return true;
    v.head = !std::strcmp(mode,"head");
    if ((!v.head && std::strcmp(mode,"sham")) || qwen4_micro_pipeline_setting()!=4 ||
        g_->n_embd!=2048 || g_->hc!=4 || g_->hc_lr!=256) {
        err="VERDICT16 requires sham/head and Qwen4 MICRO4"; return false;
    }
    auto fail = [&](const char* stage) {
        err=std::string("VERDICT16: ")+stage; return false;
    };
    const size_t scratch3 = v16ScalarOffset + gr_workspace_bytes({g_->n_embd,g_->hc,g_->hc_lr});
    if (cudaHostAlloc((void**)&v.host,v16Box,cudaHostAllocMapped|cudaHostAllocPortable)!=cudaSuccess ||
        cudaHostGetDevicePointer((void**)&v.producer,v.host,0)!=cudaSuccess ||
        cudaMalloc((void**)&v.scratch3,scratch3)!=cudaSuccess ||
        cudaMemsetAsync(v.scratch3,0,scratch3,cs_)!=cudaSuccess ||
        cudaStreamSynchronize(cs_)!=cudaSuccess) return fail("PP3 allocation");
    std::memset(v.host,0,v16Box);
    const size_t bytes = v16Scratch0 + argmax_rows_scratch_bytes(2);
    auto stream = hs_[0].s;
    {
        const OnDevice on(0);
        int device=-1;
        if (cudaGetDevice(&device)!=cudaSuccess || device!=0 ||
            cudaHostGetDevicePointer((void**)&v.reader,v.host,0)!=cudaSuccess ||
            cudaMalloc(&v.bank,v16Bank)!=cudaSuccess || cudaMalloc((void**)&v.scratch0,bytes)!=cudaSuccess ||
            cudaMemsetAsync(v.scratch0,0,bytes,stream)!=cudaSuccess ||
            cudaStreamSynchronize(stream)!=cudaSuccess) return fail("PP0 allocation");
    }
    // Same allocation and weight copy in sham, including the shard also held by TP4.
    std::vector<uint8_t> stage(4<<20);
    for (size_t off=0; off<v16Bank; off+=stage.size()) {
        const size_t n=std::min(stage.size(),v16Bank-off);
        if (cudaMemcpyAsync(stage.data(),static_cast<const uint8_t*>(head_->weights())+off,n,
                            cudaMemcpyDeviceToHost,cs_)!=cudaSuccess || cudaStreamSynchronize(cs_)!=cudaSuccess)
            return fail("PP3 bank read");
        const OnDevice on(0);
        if (cudaMemcpyAsync(static_cast<uint8_t*>(v.bank)+off,stage.data(),n,cudaMemcpyHostToDevice,stream)!=cudaSuccess ||
            cudaStreamSynchronize(stream)!=cudaSuccess) return fail("PP0 bank write");
    }
    const OnDevice on(0);
    if (cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)!=cudaSuccess) return fail("capture begin");
    bool ok=true;
    try {
        auto* xq=v.scratch0+64;
        auto* logits=reinterpret_cast<float*>(xq+v16Input/4);
        auto* scratch=logits+2*v16Rows;
        auto* result=reinterpret_cast<HeadPick*>(v.scratch0+32);
        head_split_peer_in(v.reader+48,v.reader,xq,v16Input,v.scratch0,stream);
        if (v.head) {
            const auto policy=qwen4_q8_policy(2048,v16Rows,2);
            ok=native_qwen4_q8_rows_variant(v.bank,xq,logits,2048,v16Rows,v16Rows,2,
                                            policy.rows_per_wave,policy.activation_lds,stream);
            if (ok) head_pick(logits,2,v16Rows,scratch,result,stream);
        }
        if (ok) head_split_publish(result,32,v.reader+32,v.reader+16,v.scratch0+16,stream);
    } catch (const std::exception&) { ok=false; }
    cudaGraph_t graph=nullptr;
    const auto end=cudaStreamEndCapture(stream,&graph);
    ok=ok && end==cudaSuccess && cudaGraphInstantiate(&v.graph,graph,nullptr,nullptr,0)==cudaSuccess;
    if (graph && cudaGraphDestroy(graph)!=cudaSuccess) return fail("PP0 capture cleanup");
    if (!ok || cudaGraphUpload(v.graph,stream)!=cudaSuccess || cudaStreamSynchronize(stream)!=cudaSuccess)
        return fail("PP0 graph");
    v.enabled=true;
    std::fprintf(stderr,"VERDICT16_READY arm=%s bank=%zu pair_bytes=%zu discard=1\n",mode,v16Bank,v16Input);
    return true;
}

bool Verifier::verdict_launch(std::string& err) {
    auto& v=verdict_;
    ++v.seq;
    unsigned polls=0;
    while (__atomic_load_n(v.host,__ATOMIC_ACQUIRE)!=v.seq) {
        if ((++polls & 4095u)==0 && cudaStreamQuery(cs_)!=cudaErrorNotReady &&
            __atomic_load_n(v.host,__ATOMIC_ACQUIRE)!=v.seq) {
            err="VERDICT16: PP3 pair not published"; return false;
        }
        _mm_pause();
    }
    v.published=trace_now_ns();
    v.ready=0;
    const OnDevice on(0);
    if (cudaStreamSynchronize(top_owner_[0])!=cudaSuccess || cudaGraphLaunch(v.graph,hs_[0].s)!=cudaSuccess) {
        err="VERDICT16: PP0 drain/launch"; return false;
    }
    return true;
}

bool Verifier::verdict_check(int T, const int32_t* tokens, std::string& err) {
    using namespace strata::kernels;
    auto& v=verdict_;
    const auto merged=trace_now_ns();
    if (__atomic_load_n(v.host+16,__ATOMIC_ACQUIRE)!=v.seq) {
        err="VERDICT16: completion epoch mismatch"; return false;
    }
    if (std::memcmp(v.host+48,hs_in_h_,v16Input)) {
        err="VERDICT16: packed input mismatch T="+std::to_string(T); return false;
    }
    if (v.head) {
        HeadPick result[2];
        std::memcpy(result,v.host+32,sizeof result);
        for (int t=0;t<2;++t) {
            const auto ref=merge_head_picks(static_cast<const HeadPick*>(top_results_)+t,kTopRows);
            if (result[t].id==int(v16Rows)) result[t].id=0;
            if (result[t].id!=ref.id || result[t].bad!=ref.bad ||
                std::memcmp(&result[t].value,&ref.value,sizeof(float))) {
                err="VERDICT16: pick id/value/nonfinite mismatch row "+std::to_string(t); return false;
            }
        }
    }
    // Compare both predictions to their NEXT input, including row 2 in the next pair.
    const int rejected=h_out_[0]!=tokens[1] ? 1 : h_out_[1]!=tokens[2] ? 2 : 0;
    if (verdict_body_ && !verdict_body_->finish(rejected)) {
        err="VERDICT16 body drain or depth mismatch"; return false;
    }
    if (!verdict_body_) std::fprintf(stderr,"VERDICT16 seq=%u T=%d checked=%d reject=%d pub_to_tp_us=%lld ready_us=%lld lead_us=%lld merge_us=%lld\n",
                 v.seq,T,v.head?2:0,rejected,(long long)((v.final_input-v.published)/1000),
                 v.ready?(long long)((v.ready-v.published)/1000):-1LL,
                 v.ready?(long long)((v.final_input-v.ready)/1000):-1LL,(long long)((merged-v.final_input)/1000));
    return true;
}
