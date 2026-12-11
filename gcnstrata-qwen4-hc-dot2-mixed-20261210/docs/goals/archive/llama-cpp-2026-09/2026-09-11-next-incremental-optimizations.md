# Goal: qualify the next independent optimizations on ranked112 + MTP2

Status: complete
Source: user2026-09-11 supplied research and requested atomic goals, iterative hypothesis testing, documented positive/negative results and deployment of profitable solutions.

## Objective / execution directive
Evaluate the five bounded atoms below, one controlled implementation at a time, against the last accepted configuration. Deploy verified profitable changes; preserve negative evidence and rollback. Complete required outcomes without reopening explicitly deferred projects. A negative hypothesis result is valid, but not an excuse to skip the remaining atoms. Continue after each completed atom using the last accepted baseline.

## Frozen context and constraints
- Verified starting source: canonical master66bff31efa7125b4d6dc6bc49b3ac3bba6d5297a, clean. Runtime image12861e50398fe68a000377e63e5dda264b58a3cb00b922c8888e269a4726c347. Health reachable; authenticated model/slot and rollback preflight follows before disruption.
- Prior decision/evidence: `2026-09-10-long-context-adoption.md`; remote artifacts `/home/bench/llama-backups/20260910-long-context-adoption`. Reuse exact request16384/65536 token arrays,512 output window/greedy/seed4242/ignore_eos, full PP then two prefix-reuse requests per block. Actual cache_n/prompt_n/output IDs/timings/wall retained.
- Keep weights, NVMe read-only bind, DIO, ctx131072/slot1, layer split1,1, b/ub1024, threads16/16, FA on, target/draft q4_0, ranked112/inserts2, graphs-off, shared MTP2 onROCm1. NEVER disable MTP or spend cache capacity to make a candidate fit. No model/secret edits, no protected-branch rewrites.
- Downtime approved; check idle before disruption. Reuse separate stop/release/recreate guard: no llama processes, Shmem<1GiB, MemAvailable>100GiB, GPUs idle and VRAM<512MiB each before next load. No host reboot/reset authority is implied.
- Performance: A/B/B/A whole blocks at16k/64k; approximately>=2% at prespecified endpoint can justify TG adoption. Near threshold/inconsistent results need additional paired controls. Report PP and full wall independently; block is the independent unit, not token. Profiling/detail telemetry excluded from timing series.
- Measurements requested by supplied contracts: call shapes/accepted progress/upload bytes, mechanism cost, per-device allocation peak and host memory/swap where relevant. No fabricated timing attribution from overlapping API waits. If an observable cannot be obtained, document why and whether it blocks that atom's decision.
- Source work only canonical repository/worktrees; builds via Dockerfile-build-llama on benchmark host as radneon. Publish completed source under repository workflow; accepted source to master as prior user directive. No blind upstream merge.

## Required outcomes / atomic sequence
- R1 PLE indexed predecessor lookup: exact historical token/hash equivalence including duplicates/gaps and mutations/restore, measured lookup+mutation cost,64k primary TG A/B. Source boundary `src/llama-kv-cells.h`, `src/llama-kv-cache.cpp`, focused tests. Donor #28040 mergeb356fa2624643b6d5753162ae43efff8cdd4d8cb. Narrow old-semantics fallback permitted for duplicate/spatial cases. Detailed contract: `2026-09-11-ple-history-index.md`.
  - Status: verified
  - Evidence: PLE adopted after A/B/B/A (+2.7785%16k/+6.7981%64k), exact token/hash parity, actual getter profile18227→2.499us/call and MTP/API qualification. Published source02e853a44, implementation176027069, imageea9f63909a90c799b21a4405ffe388e9d206f1cb87efa4b9e515d52e9faf561e became the next baseline; now incorporated in the accepted dummy image. Details and loading-swap caveat in completed PLE goal.
- R2 target-only pooled QSA summaries: independent on/off allocation boundary, keep draft private path and persistent q4_0, real indexer layer IDs, exact dirty/tail/rollback/restore/abort semantics, accounted per-device F32 auxiliary storage and64k primary TG A/B. Boundary `llama-memory-hybrid-idx.{h,cpp}`, `models/qwen4exp.cpp`, tests. Donor #28699 head141f3f5646aa15e88d53198610a7540f4f4b0d71. Do not combine unused-V deletion in first A/B.
  - Status: verified
  - Evidence: completed negative outcome: QSA rejected after real-model numerical gate failure; extra router fusion19–22 localized, allocation-only/fusion-off controls pass, contiguous/subset attempts unqualified. No performance/adoption claim. Accepted PLE rollback verified before next atom. Full source/test patch and provenance archived and reverse-checked; private worktree removed, no unqualified QSA diff delivered. Detailed completed goal `2026-09-11-qsa-pooled-target.md`; no V deletion.
- R3 cache-only dummy-aware MMVQ: explicit marker/dummy ID through op/backend, both single-token and multi-token quant kernels, no global last-expert assumption, retain barriers and correct fused epilogues/fallbacks. Operator tests both GPUs/batches1–3/real quant inventory/strides/duplicates/tails,16k primary TG A/B with64k control and MTP/API gates.
  - Status: verified
  - Evidence: adopted96b3 image after36 same-binary requests (+1.8824%16k/+1.5562%64k), exact streams, corrected routing/upload/kernel mechanism evidence and full MTP/API qualification. Fresh whole-image PLE comparison is positive+1.3795%/+1.1117% (one pair; not another statistical series). Small gain accepted under approximate/incremental-profit criterion, never represented as>=2.000%. Source master/origin320bec8ae0c4451ff45a665c346133ae62783253, implementatione7c58b4b1, independent row-tail fix3a3e4fe1f. This is the accepted baseline for V. Detailed completed goal `2026-09-11-dummy-mmvq.md`.
- R4 unused indexer V memory atom: separately port #28330 merge311d4211bf1611ff7ca6b67035a4a07c79766efc; actual per-device removed bytes and unchanged K layout/logits/state/rollback. Acceptance is safe measured memory reduction, not invented TG gain. Real attention target/draft KV stays unchanged; old/new serialized-state compatibility explicitly checked.
  - Status: verified
  - Evidence: adopted no-V image be4163bc3aa149f04ca66c95b207d159f1210f955d5878efd6e8f35a939c26d9 after 100-tensor bit-identical cold/reuse/restore parity, whole-file identical same-mode round-trips, both-directions cross-version rejection and full normal MTP/API qualification. Measured 234MiB logical / 245370112B actual reduction. Source master/origin 62d3068d82683d9a6c966eb318af7669a70771f1; detailed goal `2026-09-11-indexer-unused-v.md`.
- R5 PP execution/transfer trace: identify actual expert backends/kernels/selected-expert transfers/assignment reasons and memory peaks at unchanged b/ub1024; deliver a measured diagnosis, NOT implement speculative PP staging in this campaign.
  - Status: verified
  - Evidence: full16384-token trace: bulk15×1024+1020 runs2304 MMQ expert ops onROCm0,256899 selected-weight copies/444650950144bytes;4-token tail runs144 CPU expert ops, no expert copies. Assignment-policy calls, actual dispatch/routes, per-device sampled peaks and swap counters recorded. Observer synchronized and excluded from timings; module/peer-byte limitations explicit. Normal runtime restored; no PP staging implemented. Detailed completed goal `2026-09-11-prefill-execution-trace.md`.
- R6 final deployment/publication: last verified winner active, normal MTP acceptance, loaded model/health/idle slot, exact config/image/source association and rollback, all atoms with explicit adopt/reject evidence.
  - Status: verified
  - Evidence: final service is qualified no-V image be4163, health ok, loaded current model, idle 131072 speculative slot, exact B config, no diagnostics. All atoms resolved: PLE adopted, QSA rejected/archived, dummy adopted, unused-V adopted, PP diagnosis closed. Sources published through master 62d3068d8, sync 0/0.

## Non-goals
Do not implement deferred radix/sparse attention/reserve-slot overlap/acceptance-aware interface/NUMA tuning or repeat no-MTP/frequency/inserts4 experiments. Those require their stated diagnostic unlocks and a new contract. Source claims in the supplied research are hypotheses until locally verified.

## Current checkpoint
Closed. All five atoms resolved with observed evidence; no further timing scheduled.

## Ledger
- Preflight: benchmark host access restored; original source66bff31 clean, healthOK.
- PLE and dummy closed/published; QSA rejected/archived; full PP diagnosis closed. Unused-V qualified, published and active.

## Completion
All required outcomes verified: PLE adopted (02e853a44), QSA rejected with archived evidence, dummy adopted (320bec8ae), unused-V adopted (62d3068d8), PP trace closed without staging. Final runtime is the qualified no-V image with normal MTP2, ranked112/2, graphs-off. Stop.
