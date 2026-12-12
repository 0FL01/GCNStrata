// Included in verify.cpp. Unlike the legacy split, each helper owns exactly one
// shard, reads the published q8_1 input, and writes T mapped HeadPicks. No peer
// access, foreign spin kernels or cross-device floating point reductions.
namespace {
constexpr int kTopRows = 248320 / 4;
constexpr size_t kTopBytes = size_t(kTopRows) * 64 * 34;
constexpr int kTopInput = 64 * 36;

bool target_rows(const void* weights, const void* input, float* logits, int T, cudaStream_t stream) {
    // Select by the ORIGINAL matrix extent, not the shard shape.
    const auto policy = strata::kernels::qwen4_q8_policy(2048, 248320, T);
    return strata::kernels::native_qwen4_q8_rows_variant(weights, input, logits, 2048, kTopRows, kTopRows,
                                                         T, policy.rows_per_wave, policy.activation_lds, stream);
}
} // namespace

bool Verifier::top_active(int T) const {
    return top_ready_ && picks_only_ && !batch_rec_ && !ar_off_ && T >= 2 && T <= 8 && !(T & 1) &&
           head_sampling_ && sampling_.greedy && !hist_d_ && !sampling_.logit_bias && !spec_q_;
}

// Called on the last owner before ANY graph of the chain is launched.
void Verifier::top_setup() {
    using namespace strata::kernels;
    top_tried_ = true;
    if (!head_ || !head_->loaded() || head_->device() != 3 || head_->split().n || head_->type() != 8 ||
        head_->weight_bytes() != 4 * kTopBytes || n_vocab_ != 248320 || max_t_ != 8 ||
        !gfx906_opt_in("STRATA_Q4_Q8_POLICY") || gfx906_opt_in("STRATA_MMVQ_WAVE_LDS") ||
        !native_mmvq_multi_exact() || !argmax_rows_wanted() || !nan_guard_on() ||
        std::getenv("STRATA_DBG_NAN") || !top_owner_[0] || !top_owner_[1] || !top_owner_[2]) {
        std::fprintf(stderr, "target TP4: unsupported head/policy, keeping full logits\n");
        return;
    }
    auto fallback = [&] {
        (void)cudaGetLastError();
        const OnDevice on(device_);
        hs_free();
        std::fprintf(stderr, "target TP4: resource or kernel unavailable, keeping full logits\n");
    };
    auto mapped = [](void** host, void** dev, size_t bytes) {
        if (cudaHostAlloc(host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;
        std::memset(*host, 0, bytes);
        return cudaHostGetDevicePointer(dev, *host, 0) == cudaSuccess;
    };
    if (!mapped((void**)&hs_in_h_, &hs_in_d_, 8*kTopInput) ||
        !mapped((void**)&hs_seq_h_, (void**)&hs_seq_d_, 64) ||
        !mapped(&top_results_, &top_local_, 4*8*sizeof(HeadPick)) ||
        cudaMalloc((void**)&hs_ctr_, 64) != cudaSuccess || cudaMemset(hs_ctr_, 0, 64) != cudaSuccess)
        return fallback();
    std::vector<uint8_t> stage(4 << 20);
    for (int k = 0; k < 3; ++k) {
        HeadSplitPeer& p = hs_[k];
        HeadPick* picks = nullptr;
        {
            const OnDevice on(k);
            size_t free = 0, total = 0;
            if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < kTopBytes + (256u << 20) ||
                cudaStreamCreateWithFlags(&p.s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaMalloc(&top_bank_[k], kTopBytes) != cudaSuccess ||
                cudaMalloc((void**)&p.xq, 8*kTopInput) != cudaSuccess ||
                cudaMalloc((void**)&p.y, 8*kTopRows*sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**)&p.words, 64 + argmax_rows_scratch_bytes(8)) != cudaSuccess ||
                cudaMemset(p.words, 0, 64 + argmax_rows_scratch_bytes(8)) != cudaSuccess ||
                cudaHostGetDevicePointer(&p.hin_d, hs_in_h_, 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**)&p.hseq_d, hs_seq_h_, 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**)&picks, top_results_, 0) != cudaSuccess) return fallback();
        }
        // Copy the original native target bytes, not DFlash's private planar weights.
        for (size_t off = 0; off < kTopBytes; off += stage.size()) {
            const size_t n = std::min(stage.size(), kTopBytes - off);
            const auto* src = static_cast<const uint8_t*>(head_->weights()) + (k+1)*kTopBytes + off;
            if (cudaMemcpy(stage.data(), src, n, cudaMemcpyDeviceToHost) != cudaSuccess) return fallback();
            const OnDevice on(k);
            if (cudaMemcpy(static_cast<uint8_t*>(top_bank_[k])+off, stage.data(), n, cudaMemcpyHostToDevice) != cudaSuccess)
                return fallback();
        }
        const OnDevice on(k);
        for (int T : {2,4,6,8}) {
            if (cudaStreamBeginCapture(p.s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return fallback();
            bool ok = false;
            try {
                head_split_peer_in(p.hin_d, p.hseq_d, p.xq, T*kTopInput, p.words, p.s);
                ok = target_rows(top_bank_[k], p.xq, p.y, T, p.s);
                if (ok) head_pick(p.y, T, kTopRows, p.words+16, picks+(k+1)*8, p.s);
            } catch (const std::exception&) { ok = false; }
            cudaGraph_t graph = nullptr;
            const auto ce = cudaStreamEndCapture(p.s, &graph);
            ok = ok && ce == cudaSuccess && cudaGraphInstantiate(&top_peer_[k][T], graph, nullptr, nullptr, 0) == cudaSuccess;
            if (graph) cudaGraphDestroy(graph);
            if (!ok) return fallback();
        }
    }
    top_ready_ = true;
    top_check_ = gfx906_opt_in("STRATA_Q4_TARGET_CHECK");
    std::fprintf(stderr, "target TP4: native Q8_0 4x62080 T2/4/6/8 check=%d\n", int(top_check_));
}

bool Verifier::top_launch(int T, std::string& err) {
    // GPU3 publishes after consuming the last MICRO group. Also drain each
    // upstream stage explicitly: even a failed handoff cannot race a helper.
    ++top_seq_;
    unsigned polls = 0;
    while (*(volatile uint32_t*)hs_seq_h_ != top_seq_) {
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
        if (cudaStreamSynchronize(top_owner_[k]) != cudaSuccess ||
            cudaGraphLaunch(top_peer_[k][T], hs_[k].s) != cudaSuccess) {
            err = "target TP4: owner drain or helper launch failed";
            return false;
        }
    }
    return true;
}

bool Verifier::top_finish(int T, std::string& err) {
    using namespace strata::kernels;
    for (int k = 0; k < 3; ++k) {
        const OnDevice on(k);
        if (cudaStreamSynchronize(hs_[k].s) != cudaSuccess) {
            err = "target TP4: helper failed";
            return false;
        }
    }
    const auto* picks = static_cast<const HeadPick*>(top_results_);
    for (int t = 0; t < T; ++t) {
        const auto pick = merge_head_picks(picks+t, kTopRows);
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
    if (top_check_) std::fprintf(stderr, "target TP4: exact T=%d rows=%d\n", T, T);
    return true;
}
