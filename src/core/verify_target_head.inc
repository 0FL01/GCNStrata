// Included in verify.cpp. Unlike the legacy split, each helper owns exactly one
// shard, reads the published q8_1 input, and writes T mapped HeadPicks. No peer
// access, foreign spin kernels or cross-device floating point reductions.
namespace {
constexpr int kTopRows = 248320 / 4;
constexpr size_t kTopBytes = size_t(kTopRows) * 64 * 34;
constexpr int kTopPicks = 4*strata::kernels::kVerifyMaxT;
constexpr int kTopInput = 64 * 36;

bool target_rows(const void* weights, const void* input, float* logits, int T, cudaStream_t stream) {
    // Select by the ORIGINAL matrix extent, not the shard shape.
    const auto policy = strata::kernels::qwen4_q8_policy(2048, 248320, T);
    return strata::kernels::native_qwen4_q8_rows_variant(weights, input, logits, 2048, kTopRows, kTopRows,
                                                         T, policy.rows_per_wave, policy.activation_lds, stream);
}
} // namespace

bool Verifier::top_eligible() const {
    return top_ready_ && !batch_rec_ && !ar_off_ && head_sampling_ &&
           swift::neutral(sampling_, hist_d_ || hist_len_, spec_q_ != nullptr);
}

bool Verifier::top_active(int T) const {
    return picks_only_ && T >= 2 && T <= 8 && !(T & 1) && top_eligible();
}

bool Verifier::top_capacity(bool pending, std::string& err) const {
    for (int k = 0; k < 4; ++k) {
        const OnDevice on(k);
        int current = -1;
        size_t free = 0, total = 0;
        if (cudaGetDevice(&current) != cudaSuccess || current != k || cudaMemGetInfo(&free, &total) != cudaSuccess) {
            err = "target TP4: capacity query failed on GPU" + std::to_string(k);
            return false;
        }
        size_t extra = !pending ? 0 : k == 3 ? 64 : kTopBytes + 8*kTopInput + 8*kTopRows*sizeof(float) +
            64 + strata::kernels::argmax_rows_scratch_bytes(8);
        if (pending && k == 0 && swift_early_)
            extra += 4*kTopBytes + 2*4*kTopRows*sizeof(float) + 2*kTopInput + 256 +
                     strata::kernels::argmax_rows_scratch_bytes(2);
        std::fprintf(stderr, "target TP4: GPU%d free=%zu floor=%zu pending=%zu\n", k, free, top_floor_[k], extra);
        if (free < top_floor_[k] || free - top_floor_[k] < extra) {
            err = "target TP4: insufficient VRAM reserve on GPU" + std::to_string(k);
            return false;
        }
    }
    return true;
}

bool Verifier::prepare_target_tp4(size_t primary_floor, size_t later_floor, bool check, std::string& err, SwiftEarly* early,
                                  swift::Splice splice) {
    if (splice == swift::Splice::invalid || (!early && splice != swift::Splice::off)) {
        err = "Swift splice: missing exact pair producer or invalid mode"; return false;
    }
    Verifier* owners[4];
    Verifier* stage = this;
    for (int k = 0; k < 4; ++k) {
        if (!stage || stage->top_chain_ || stage->device_ != k || !stage->cs_ || stage->max_t_ != 8 ||
            !stage->ar_on() || !gfx906_wave64_device(k) || stage->lb_ != 10*k || stage->le_ != 10*(k+1) ||
            (k < 3 && !stage->chain_overlap()) || (k == 3 && stage->next_)) {
            err = "target TP4 requires four resident MICRO4 gfx906 owners in order";
            return false;
        }
        owners[k] = stage;
        top_floor_[k] = k ? later_floor : primary_floor;
        stage = stage->next_;
    }
    if (early && (!owners[2]->taps_ || !owners[3]->taps_)) {
        err = "Swift early: missing PP2/PP3 block taps"; return false;
    }
    for (auto* owner : owners) owner->swift_early_ = early;
    if (!top_capacity(true, err)) return false;
    auto& last = *owners[3];
    const OnDevice on(3);
    for (int k = 0; k < 3; ++k) last.top_owner_[k] = owners[k]->cs_;
    last.top_check_ = check;
    last.splice_ = splice;
    // Only the helper graphs are independent of request sampling and PLE.
    // Owner graphs remain lazy, checked as a group before their first launch.
    if (!last.top_setup(err) || (early && !last.verdict_setup(err)) || !top_capacity(false, err)) {
        last.hs_free();
        return false;
    }
    for (auto* owner : owners) owner->top_chain_ = true;
    last.top_ready_ = true;
    if (splice != swift::Splice::off)
        std::fprintf(stderr, "SWIFT_SPLICE mode=%s\n", splice == swift::Splice::audit ? "audit" : "1");
    std::fprintf(stderr, "target TP4: native Q8_0 4x62080 T2/4/6/8 check=%d\n", int(check));
    return true;
}

bool Verifier::top_setup(std::string& err) {
    using namespace strata::kernels;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != 3 || !head_ || !head_->loaded() ||
        head_->device() != 3 || head_->split().n || head_->type() != 8 || head_->weight_bytes() != 4*kTopBytes ||
        n_vocab_ != 248320 || !gfx906_opt_in("STRATA_Q4_Q8_POLICY") || gfx906_opt_in("STRATA_MMVQ_WAVE_LDS") ||
        !native_mmvq_multi_exact() || !argmax_rows_wanted() || !nan_guard_on() || std::getenv("STRATA_DBG_NAN")) {
        err = "target TP4: expected native Q8_0 target, exact Q8 policy, argmax and nonfinite guard";
        return false;
    }
    auto fail = [&](const char* what, int k) {
        err = std::string("target TP4: ") + what + " failed on GPU" + std::to_string(k);
        return false;
    };
    auto mapped = [](void** host, void** dev, size_t bytes) {
        if (cudaHostAlloc(host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;
        std::memset(*host, 0, bytes);
        return cudaHostGetDevicePointer(dev, *host, 0) == cudaSuccess;
    };
    if (!mapped((void**)&hs_in_h_, &hs_in_d_, 8*kTopInput) ||
        !mapped((void**)&hs_seq_h_, (void**)&hs_seq_d_, 64) ||
        !mapped(&top_results_, &top_local_, (splice_ == swift::Splice::audit ? 2 : 1)*kTopPicks*sizeof(HeadPick)) ||
        cudaMalloc((void**)&hs_ctr_, 64) != cudaSuccess ||
        cudaMemsetAsync(hs_ctr_, 0, 64, cs_) != cudaSuccess ||
        cudaMemsetAsync(arg_scratch_, 0, argmax_rows_scratch_bytes(8), cs_) != cudaSuccess ||
        cudaStreamSynchronize(cs_) != cudaSuccess) return fail("owner initialization", 3);
    std::vector<uint8_t> stage(4 << 20);
    for (int k = 0; k < 3; ++k) {
        HeadSplitPeer& p = hs_[k];
        HeadPick* picks = nullptr;
        {
            const OnDevice on(k);
            if (cudaGetDevice(&current) != cudaSuccess || current != k ||
                cudaStreamCreateWithFlags(&p.s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaMalloc(&top_bank_[k], kTopBytes) != cudaSuccess ||
                cudaMalloc((void**)&p.xq, 8*kTopInput) != cudaSuccess ||
                cudaMalloc((void**)&p.y, 8*kTopRows*sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**)&p.words, 64 + argmax_rows_scratch_bytes(8)) != cudaSuccess ||
                cudaMemsetAsync(p.words, 0, 64 + argmax_rows_scratch_bytes(8), p.s) != cudaSuccess ||
                cudaStreamSynchronize(p.s) != cudaSuccess ||
                cudaHostGetDevicePointer(&p.hin_d, hs_in_h_, 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**)&p.hseq_d, hs_seq_h_, 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**)&picks, top_results_, 0) != cudaSuccess) return fail("helper initialization", k);
        }
        // Copy the original native target bytes, not DFlash's private planar weights.
        for (size_t off = 0; off < kTopBytes; off += stage.size()) {
            const size_t n = std::min(stage.size(), kTopBytes - off);
            const auto* src = static_cast<const uint8_t*>(head_->weights()) + (k+1)*kTopBytes + off;
            if (cudaMemcpyAsync(stage.data(), src, n, cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
                cudaStreamSynchronize(cs_) != cudaSuccess) return fail("shard read", 3);
            const OnDevice on(k);
            if (cudaMemcpyAsync(static_cast<uint8_t*>(top_bank_[k])+off, stage.data(), n, cudaMemcpyHostToDevice, p.s) != cudaSuccess ||
                cudaStreamSynchronize(p.s) != cudaSuccess) return fail("shard write", k);
        }
        const OnDevice on(k);
        for (int T : {2,4,6,8}) {
            if (cudaStreamBeginCapture(p.s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return fail("helper capture", k);
            bool ok = false;
            try {
                const int skip = swift::splice_offset(splice_, T);
                auto project = [&](int start, HeadPick* dest) {
                    const auto* src = static_cast<const uint8_t*>(p.hin_d) + start*kTopInput;
                    head_split_peer_in(src, p.hseq_d, p.xq, (T-start)*kTopInput, p.words, p.s);
                    if (!target_rows(top_bank_[k], p.xq, p.y, T-start, p.s)) return false;
                    head_pick(p.y, T-start, kTopRows, p.words+16, dest+(k+1)*kVerifyMaxT+start, p.s);
                    return true;
                };
                ok = project(skip, picks);
                // Independent normal T-wide reduction. Only scratch is shared, in stream order.
                if (ok && skip && splice_ == swift::Splice::audit) ok = project(0, picks+kTopPicks);
            } catch (const std::exception&) { ok = false; }
            cudaGraph_t graph = nullptr;
            const auto ce = cudaStreamEndCapture(p.s, &graph);
            ok = ok && ce == cudaSuccess && cudaGraphInstantiate(&top_peer_[k][T], graph, nullptr, nullptr, 0) == cudaSuccess;
            if (graph) cudaGraphDestroy(graph);
            if (!ok) return fail("helper capture", k);
            const auto uploaded = cudaGraphUpload(top_peer_[k][T], p.s);
            const auto synced = cudaStreamSynchronize(p.s);
            if (uploaded != cudaSuccess || synced != cudaSuccess) return fail("helper upload/sync", k);
        }
    }
    return true;
}

bool Verifier::top_launch(int T, std::string& err) {
    // GPU3 publishes after consuming the last MICRO group. Also drain each
    // upstream stage explicitly: even a failed handoff cannot race a helper.
    const bool early = verdict_.enabled && T >= 4;
    if (early && !verdict_launch(err)) return false;
    bool dispatched = false;
    ++top_seq_;
    unsigned polls = 0;
    while (*(volatile uint32_t*)hs_seq_h_ != top_seq_) {
        if (early && !dispatched && __atomic_load_n(verdict_.host+16,__ATOMIC_ACQUIRE)==verdict_.seq) {
            dispatched = true;
            try {
                swift_early_->launch(verdict_.host+32);
            } catch (const std::exception& e) {
                err=std::string("Swift early body launch: ")+e.what(); return false;
            }
        }
        // Poll coherent memory, not the driver, while the pipeline is busy.
        if ((++polls & 4095u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) {
            if (*(volatile uint32_t*)hs_seq_h_ == top_seq_) break;
            err = "target TP4: input publication failed";
            return false;
        }
        _mm_pause();
    }
    for (int k = 0; k < 3; ++k) {
        const OnDevice on(k);
        if (!SwiftEarly::selected(k) || cudaStreamSynchronize(top_owner_[k]) != cudaSuccess ||
            cudaGraphLaunch(top_peer_[k][T], hs_[k].s) != cudaSuccess) {
            err = "target TP4: owner drain or helper launch failed";
            return false;
        }
    }
    return true;
}

bool Verifier::top_drain() noexcept {
    bool ok = true;
    for (int k = 0; k < 3; ++k) {
        const OnDevice on(k);
        if (!SwiftEarly::selected(k) || cudaStreamSynchronize(hs_[k].s) != cudaSuccess) {
            helper_lost_[k] = true;
            ok = false;
        }
    }
    return ok;
}

bool Verifier::top_finish(int T, const int32_t* tokens, std::string& err) {
    using namespace strata::kernels;
    if (!top_drain()) {
        err = "target TP4: helper sync failed";
        return false;
    }
    const auto* picks = static_cast<const HeadPick*>(top_results_);
    const bool early = verdict_.enabled && T >= 4;
    const int skip = swift::splice_offset(splice_, T);
    HeadPick pair[2]{};
    if (early && !verdict_read(T, pair, err)) return false;
    if (skip && !early) { err = "Swift splice: missing pair"; return false; }
    for (int t = 0; t < T; ++t) {
        // Never read stale shard slots 0/1 when PP0 supplied the global winners.
        const auto pick = t < skip ? pair[t] : merge_head_picks(picks+t, kTopRows);
        if (early && !skip && t < 2 && !swift::identical_pick(pair[t], pick)) {
            err = "Swift early: pick id/value/nonfinite mismatch"; return false;
        }
        if (skip && splice_ == swift::Splice::audit &&
            !swift::identical_pick(pick, merge_head_picks(picks+kTopPicks+t, kTopRows))) {
            err = "Swift splice: pick id/value/nonfinite mismatch T=" + std::to_string(T) + " row=" + std::to_string(t);
            return false;
        }
        const int id = pick.id;
        const bool bad = pick.bad != 0;
        uint32_t* flags = h_nf_ + t*kNonfiniteBlocks;
        if (top_check_) {
            bool ref_bad = false;
            for (int b = 0; b < kNonfiniteBlocks; ++b) ref_bad |= flags[b] != 0;
            if (id != h_out_[t] || bad != ref_bad) {
                err = "target TP4: mismatch vs full native id/nonfinite at row " + std::to_string(t);
                return false;
            }
        }
        h_out_[t] = id;
        std::fill_n(flags, kNonfiniteBlocks, 0u);
        flags[0] = bad;
    }
    if (early) {
        const int rejected = h_out_[0] != tokens[1] ? 1 : h_out_[1] != tokens[2] ? 2 : 0;
        if (!swift_early_->finish(rejected)) {
            err = "Swift early body drain or depth mismatch"; return false;
        }
        if (skip && splice_ == swift::Splice::audit) std::fprintf(stderr, "SWIFT_SPLICE exact T=%d\n", T);
    }
    if (top_check_) std::fprintf(stderr, "target TP4: exact T=%d rows=%d\n", T, T);
    return true;
}
