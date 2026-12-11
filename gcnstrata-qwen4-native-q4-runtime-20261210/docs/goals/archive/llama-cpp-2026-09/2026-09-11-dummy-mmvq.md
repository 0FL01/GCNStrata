# Goal: skip explicitly marked dummy expert dot products

Status: complete
Source: user2026-09-11 C.3; shared campaign `2026-09-11-next-incremental-optimizations.md`.

## Frozen objective
Evaluate cache-only dummy-aware quantized MMVQ, preserving the ordinary operation, cache admission/remap/uploads and all mathematical contributions. Both single-token and multi-token kernels must participate. Adopt only after correctness and reproducible approximately>=2%16k TG improvement with64k control; otherwise preserve measured rejection and accepted PLE baseline.

## Constraints / envelope
- Baseline master02e853a44, runtimeea9f63909a90c799b21a4405ffe388e9d206f1cb87efa4b9e515d52e9faf561e. Ranked112/inserts2, MTP2 ROCm1, graphs-off, target/draft q4_0, DIO/NVMe, layer split1,1, ctx131072, batch/ub1024/threads16 unchanged. No QSA prototype or V deletion in this comparison.
- Canonical worktree only. Expected changes: cache graph marker, explicit ggml operation metadata/API if necessary, MMVQ dispatch/launch plumbing and both kernel bodies, focused tests. Unsupported F32/quant/fusion paths retain normal execution. No dynamic compaction, new heterogeneous operation, graph shapes, allocations or slot policy.
- Dummy marker/ID is explicit and cache-only, never inferred from last expert or zero-looking weights. Valid experts keep prior arithmetic. Dummy must write actual zeros for finite inputs and preserve applicable epilogues (nonzero bias cannot be skipped). No return before shared barriers; preserve lane/warp collectives, row tails and PDL behavior. Unproven fusion semantics falls back.
- Existing idle/stop/release/recreate gates and A/B/B/A exact16k/64k fixture blocks apply. Detailed diagnostics excluded from timings.

## Required outcomes
- R1 source dispatch and marked operation implementation with exact boundary tests.
  - Status: verified
  - Evidence: worktree `/home/bench/src/mx-llama.cpp-dummy-mmvq`, branch perf/dummy-mmvq. Explicit dummy ID encoded in reserved MUL_MAT_ID metadata slot1; CPU hit-skip src3/slot0 untouched. Cache graph opts in only with LLAMA_MOE_CACHE_DUMMY_SKIP=1. Both MMVQ dot loops predicate on marked dummy, retaining zero stores/collectives/barriers. Fusion lacking proven zero epilogue falls back; F32/ordinary ops unchanged.
- R2 both-gfx906 operator correctness: batches1–3, real IQ3_XXS/IQ3_S/Q8_0 and target inventory, all-hit/all-miss/mixed/eviction, strides/repeated IDs/tails, fused and unfused or safe fallback; valid output equivalence and zero contribution.
  - Status: verified
  - Evidence: fixed image96b3a8f846ff1ba55c7a4c7a3ca4bd9d0b38949c01235fa17a14b7256c576ee7 passes focused CPU, both gfx906 with fusion enabled/disabled and existing cache tests. Actual GGUF expert inventory144 tensors: IQ3_XXS94, IQ4_NL43, Q8_0 five, IQ4_XS two; added real IQ4 types to tests and reran both cards/fusion modes successfully. Strided/nonfinal dummy IDs, row17 tails, finite/zero/bias/fusion fallback assertions retained. Initial failures reproduced on original PLE backend and traced to pre-existing single-token tail overwrite; see ledger.
- R3 same-routing operator timing/dispatch coverage and real16k primary A/B/B/A,64k control, PP/wall, unchanged upload/acceptance policy. Adopt only reproducible>=~2% TG and cache-path improvement.
  - Status: verified
  - Evidence: completed36 timing requests including preregistered B-3/A-3.16k A13.35872362/B13.61018987 (+1.882412%, pairs+1.991167/+1.686088/+1.969676);64k A7.76889971/B7.88980291 (+1.556246%). All six corresponding streams exactly equal across all six blocks. Corrected separate diagnostic: same34 calls/shapes,4896 cache MMVQ dispatches and route hashes,19.705033% dummy positions, same6922803200 uploaded bytes/96 committed tokens, same8160 kernel launches. Synchronized MMVQ+preparation event sum1409.326→1301.589ms; not complete-FFN or critical-path timing. `decision.json` treats repeatable1.88% as approximately2% under the user's incremental-profit criterion, NOT as >=2.000% or significance proof. Qualification and a separate whole-image check against accepted PLE remain mandatory before publication.
- R4 normal/all-reject MTP, streaming/cancel/tools/retrieval qualification, healthy final accepted image, source publication and explicit outcome.
  - Status: verified
  - Evidence: qualification.json/all-reject/qualified.json passed stream/cancel/tools/retrieval64k, forced rejection and normal MTP restoration. Fresh whole-image R/B release check also passed exact output IDs, with16k13.455616→13.641237 (+1.379511%) and64k7.834937→7.922037 (+1.111698%); one pair, not another statistical series. Positive package result plus repeated same-binary mechanism evidence supports the user's incremental-profit adoption; no claim the package achieves2%. Final normalB96b3 config/idle verified, diagnostics removed. Tail fix committed separately3a3e4fe1f; feature/tests e7c58b4b1d4b5984c214583de27d04976538d79d; master/origin320bec8ae0c4451ff45a665c346133ae62783253 adds FEATURES.md only. Both source branches pushed, master sync0/0; protected dflash unchanged.

## Current checkpoint
Closed: timing, corrected mechanism profile, API/MTP qualification, full-PP trace and whole-image release comparison completed before the next atom's build. Normal dummy-aware+PLE+ranked112/2+graphs-off+MTP2 is the new accepted baseline. No further dummy timing scheduled. Evidence root `/home/bench/llama-backups/20260911-dummy-mmvq`; exact rollback is its original PLE baseline config/image.

## Measurement ledger
- Initial16k A-1 PP106.317s versus other arms97.3–97.7s remains in raw results; full PP does not execute the specialized dummy path, so do not claim causal PP acceleration from this outlier.
- `memory-phases.py`/`memory-phases.json` brackets requests with1Hz cumulative swap counters using response mtime minus wall (approximate boundaries). B-2 again filled8GiB swap BEFORE its first request; timed warm windows show small but nonzero page-ins (16k114/125 pages,64k97/37), no page-outs. Other warm windows0–46 page-ins, no page-outs. Preserve these observations, not a claim of zero swapping or a repaired driver; additional paired control provides independent timing evidence.
- Brief management-QUIC outage during B-3: SSH jump ConnectFailed twice, WAN curl healthOK and bridge TCP reachable; channel recovered after70s without touching runtime/controllers. Test series continued in its system unit, no duplicate run started.
- First observer read IDs via the per-thread copy stream before their nonblocking compute-stream producer completed; only first-gate telemetry raced, not production routing. Corrected observer synchronizes the actual executing backend before reading. Repeated diagnostics now have exact three-op/per-layer and cross-arm route hashes; original data preserved, not silently corrected.
- Initial PP bulk trace covered16380 rather than16384 tokens: original threshold>=128 omitted a4-token tail. Later full-PP trace covers all17 calls and confirms the tail's144 expert ops run on CPU with no expert H2D copies. Dedicated PP GOAL records this separately; no PP speedup attributed to dummy skipping.

## Material correctness finding
- Original single-token small-K MMVQ used token stride as row bound for MUL_MAT_ID. With17 rows and4 selected experts, an extra row17 passed `<68` and overwrote the next expert's row0; ordinary unmarked PLE and first dummy image both reproduce it. Full device input/ID readbacks were correct. This was NOT fixed by weakening tests or treating corrupt zeros as dummy output.
- Minimal in-envelope fix uses `ids ? stride_channel_dst : stride_col_dst` for fused-bias prefetch and output bounds. Dot/reduction/launch arithmetic unchanged.48-case ordinary CPU-reference reproducer and full focused both-GPU tests pass. Artifact `tail-diagnosis.md` records exact failures and correction. Actual model expert output rows640/2560 are even; no performance claim from this correctness fix.
- First image5203e552 lacked the fix and is not the timing image. New96b3a8f includes fix and default-off marker switch. Test-only IQ4 inventory expansion happened after image build and was compiled against that unchanged runtime library; no later runtime source changes.

## Completion
R1–R4 verified; adopted and published. Exact runtime core matches tested image96b3; subsequent master delta is documentation only. Same weights, MTP2, KV, cache, graph mode and placement preserved. Gains are small and reported without combining incompatible series or hiding loading/swap variation. This atom is complete; unused-V is a separate experiment against this accepted baseline.
