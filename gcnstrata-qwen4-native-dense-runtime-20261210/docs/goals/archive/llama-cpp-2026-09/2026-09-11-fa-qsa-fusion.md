# Goal: FA batch3 vector dispatch + masked-tile + stateless QSA pooling

Status: complete
Source: user 2026-09-11 research pack (TL;DR + sections 1-3 + deferred head-sum); latest explicit instruction to run iterative A/B hypothesis rounds
Last updated: 2026-09-11

## Objective
Qualify, one at a time, three bounded decode hypotheses on top of accepted `62d3068d` / `be416` without stacking patches: FA vector for target batch3 q4_0, fully-masked tile skip in HIP vector FA, stateless QSA-pooling fusion. Adopt only reproducible ~2% warm TG winners at prespecified 64k endpoint.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: FA batch3 dispatch barrier + candidate (if barrier passes)
  - Source: research section 1 (priority first)
  - Acceptance: measured layer->Q/K/V ne/nb->physical n_kv->chosen FA kernel->conversion bytes->parallel_blocks->dependent FA time for target/draft per device; if tile+conversion dominates, implement single gfx906 q4_0 Q.ne[1]==3 vector predicate + FA fixtures, then A/B/B/A with 64k primary endpoint
  - Primary evidence: diagnostic trace + (if built) comparison.json with exact output IDs, PP/wall split, per-device peaks
  - Status: in_progress
  - Evidence: REJECTED predicate (not adopted, no publication): candidate dc47d34f3 changes output IDs on identical 16k fixtures (2/2 checked positions diverge, 512/512 lens) → numerical gate failed per contract. Same-acceptance TG also ~25-30% worse (A 13.124/15.183 vs B 10.453/11.568 warm, acceptance 92-97% both arms), opposite of hypothesis; vec-2+1 path is pathologically slower here, cause not chased. Fixtures nb=1/2/3 q4_0 D=256 GQA12 passed both GPUs vs CPU reference (necessary but not sufficient — real-workload IDs decide). Barrier measurements preserved (39 batch3 TILE execs, 8.52M conv elems/tensor/layer/call). No full series run; no source publication; images diag b0784a742b09 / cand d6fef6c6de44 retained as evidence only.
- R2: fully-masked tile skip diagnostic + candidate (separate, not stacked on R1 timing binary)
  - Source: research section 2 (priority second, upstream #28770 mechanism only, HIP excluded there)
  - Acceptance: measured empty-128-tile fraction + 2-row union emptiness per layer/target-draft/device/16k-64k; if material, minimal block-uniform predicate in fattn-vec.cuh with fallback, FA-mask fixtures, then separate A/B
  - Primary evidence: histogram + (if built) comparison with end-to-end TG
  - Status: complete
  - Evidence: REJECTED for a timing series (no skip patch, no A/B — per the pack's own early-elimination rule). Hist diag image 05bc449613e3 (commits 6dde585b3 + a0cc486b5; first attempt failed on bg-cwd, second found a global-counter gate bug firing once per threshold value instead of per launch, fixed to per-block prints). 2×16k×96-token requests: 19075 block lines, 288.7M counted (row,KV) pairs incl. heads: q=1/kv16640 1.25% masked (dense control ≈ padding), q=2/kv16640 81.05% masked, q=2/kv256 warmup 99.4%. Honest upper bound: masked-skippable ≈35M pairs/req vs total FA pair-work ≈660M/req (tile batch3 33×13×16640×3×heads + vec) → ~5% of FA pairs; at any plausible FA wall-share this is ~0.5–1.5% end-to-end even under optimistic assumptions (pair fraction fully tile-skippable, zero check cost) — below the 2% bar. Target/draft split of the q=2-81% population (draft-windowed visibility vs QSA-topk-masked dense attention vs tail-call padding) left unattributed — deliberately, since no attribution lifts the bound over the bar. Per-128-tile union analysis not run (unjustified under the bound). Diag timing ignored (printf instrumentation slowed gen ~35%, as expected). Production restored to baseline A each time (verified loaded).
- R3: stateless QSA-pooling fusion check (no graph/cache/state change)
  - Source: research section 3 (priority third, issue #28012 closed bug-unconfirmed; #28699 stays rejected for persistent cache)
  - Acceptance: prove CONT/ADD chain executes separately (launches, materialization traffic, dependent time); if material, private kernel via existing try_fuse matcher only, bit-exact pooled output + unchanged other fusion signatures, then A/B
  - Primary evidence: fusion/launch accounting + (if built) comparison
  - Status: complete
  - Evidence: REJECTED for kernel work on source-measured bound (no build, no runtime disturbance — production never touched in R3). Exact per-layer chain from our tree (build_qsa_top_k): GET_ROWS [128,4,n_blocks] + 4×CONT slices + 3×ADD + SCALE, then norm/RoPE. Fuser pattern audit (ggml-cuda.cu ~5040): only RMS_NORM,MUL,ROPE* variants — no pattern covers the GET_ROWS/CONT/ADD/SCALE prefix and our chain has no MUL between norm and rope, so the prefix provably executes as ~9 separate launches/layer (12 target QSA layers). Traffic with real dims (idx K q4_0 [128,131072] from allocation.jsonl, r=4, n_blocks=4160@16k): ~25MB/layer → ~300MB/call ≈0.3ms HBM + ~108 launches ≈1–2ms vs ~190ms call wall → ~0.5–1.3% optimistic; at 64k ~1.2GB/call ≈1.2ms + same launches vs ~380ms wall → ~0.5–0.8%. Below the 2% bar at both endpoints even assuming zero-cost fusion and full critical-path placement. Pooled-cache stays rejected; this verdict does not revive it.
- R4: deferred head-sum PP candidate recorded, not implemented in this round
  - Source: research deferred section (#28023 merged 09412af, PP-only claim)
  - Acceptance: PP cost of transpose/contiguous/sum_rows chain at b/ub=1024 measured or explicitly queued; donor q-cont removal NOT bundled
  - Primary evidence: PP trace slice or queued diagnostic plan
  - Status: verified
  - Evidence: REJECTED for port on source-measured bound (no code change; GGUF values read directly: indexer_n_head=4, key_length=128, top_k=2048, real ratio r=4 from 32770-row pooled buffers; 12 QSA layers). Score chain per layer: mul_mat [n_blocks,4×n_tps] + relu + cont(permute) + sum_rows. At PP 16k (n_blocks=4160, n_tps=1024): ~68MB tensors → ~350MB traffic/layer/PP-call → ~4.2GB/PP-call → ~67GB per 16k PP ≈67ms HBM time of ~97s PP (~0.07%) + ~960 launches (~10–20ms). At decode: ~12MB/call ≈0.01ms. Donor PP claim does not transfer — our PP is dominated by 444GB selected-expert H2D. q-cont removal stays out, per contract.

### Constraints
- C1: MTP2 on ROCm1, draft q4_0, target q4_0 KV, ranked112/2, graphs-off, production fusion, b/ub=1024, layer split, DIO/NVMe, same weights — frozen for both arms
- C2: one controlled variable per A/B; no stacking R1+R2+R3 in one timing binary; experimental switch set before reserve/graph build
- C3: no model/secret edits, no protected-branch rewrite, guarded stop/release/recreate only, idle + GPU check before disruption
- C4: correctness bar from pack (real IQ3_XXS/IQ4_NL/IQ4_XS/Q8_0, q4_0 KV, calls 1-3, PP 1024/1020 + 4-tail, strided/dup/dummy IDs, padding; then IDs, MTP accept/reject/all-reject/rollback, prefix reuse, state save/erase/restore, streaming/cancel/tools/retrieval)
- C5: GGUF-verified main-attention shape: D=256, n_head=24, n_head_kv=2 (GQA12, eff4), q4_0 KV; vec kernels exist for D=64/128/256 × q4_0/q4_0 in both FA_ALL_QUANTS branches

### Static barrier (R1, code-reading, 2026-09-11)
- Dispatch `ggml_cuda_get_best_fattn_kernel` at 62d3068d: gfx906 skips Turing/Volta arms; AMD MFMA needs Q.ne[1]*eff>64 for D<=256 (batch3: 3*4=12, no); WMMA needs D<=128 (ours 256, no); generic arm gives VEC iff quantized + Q.ne[1]<=2, else TILE. So batch3 q4_0 → TILE + full F16 K/V conversion per call; batch1/2 → VEC direct-quant, no conversion.
- Vec launcher `cols_per_block` = 1 for ne[1]==1 else 2 → batch3 tiles as 2+1 via ntiles_x=ceil(3/2); no new 3-wide specialization needed structurally.
- Frequency: prior profile2 diagnostic showed 34 target calls/96 tokens with shapes 3:33, 2:1 → ~97% of target calls are batch3. K padding: FATTN_KQ_STRIDE=256 divides 16384/65536/131072, so can_use_vector guard holds on length.
- Open runtime items: per-layer/per-device kernel table, conversion elems/bytes, parallel_blocks, dependent FA time → diagnostic image building.

### Non-goals
- Compact sparse QSA gather, TOP_K radix/select, MMVQ topology retune, state/checkpoint fast paths, PP packing/overlap/placement change, Reddit/CUDA-only ubatch/VRAM regime ports

## Change Envelope
- Target: decode FA path and QSA pooling execution only
- Expected paths, symbols, and direct consumers: ggml/src/ggml-cuda/fattn.cu (ggml_cuda_get_best_fattn_kernel), ggml/src/ggml-cuda/fattn-vec.cuh (flash_attn_ext_vec), ggml/src/ggml-cuda/ggml-cuda.cu (ggml_cuda_try_fuse), src/models/qwen4exp.cpp (build_qsa_top_k read-only for barrier), tests/test-backend-ops.cpp fixtures
- Allowed and forbidden artifacts: allowed isolated worktree + Dockerfile-build-llama image + diagnostic LD_PRELOAD artifact + A/B scripts under /home/bench/llama-backups; forbidden production fusion-off, persistent QSA cache/state format change, donor q-cont removal bundling, global AMD threshold changes
- User or harness budget: A/B/B/A whole blocks 16k/64k exact fixtures, 512-out greedy seed4242 ignore_eos; harmonic warm TG; block is unit; PP/full-wall separate; ~2% needs ~-1.96% time at fixed tokens; borderline needs extra pairs

## Current Checkpoint
- Closed. R1/R2/R3/R4 all resolved with evidence (three rejections on measured bounds, one PP diagnostic rejection). No patches adopted, none pending.

## Checkpoint History
- 2026-09-11: goal frozen, baseline verified (62d3068d/be416 healthy)
- 2026-09-11: R1 static barrier done (batch3→TILE given D=256/GQA12-eff4/thresholds; vec 2+1 structural; ~97% target calls batch3; K%256 holds)
- 2026-09-11: diag image b0784a742b09 built/run/restored; measured barrier (39 batch3 TILE execs, conv 8.52M elems/tensor/layer/call, vec batch1/2 zero-conv); warmup lines identified; QSA emits no FA_EXT nodes
- 2026-09-11: candidate dc47d34f3 (9-line predicate + 3 fixtures); cand images built (build 36c7534cac1d, runtime d6fef6c6de44 EXIT=0); FA fixtures pass both GPUs (nb=1/2/3 q4_0 D=256 GQA12 OK, 0 failures)
- 2026-09-12: probe pair B-probe 6/6 done, A-probe 2/6 done, then host reboot ended the run. R1 verdict: REJECT (ID divergence 2/2 + ~25-30% TG regression at matched acceptance). Production verified on be416 baseline (compose/preset byte-match, loaded, idle 131072 slot, GPUs 0%). Paused.
- 2026-09-12: R2 histogram collected (diag image 05bc449613e3, 19k block lines, pair-level exact -inf counts). Verdict: REJECT skip-patch/A-B on honest upper bound (~0.5–1.5% optimistic, below 2% bar); q=2-81% population left unattributed. Then R3 closed read-only: pooling prefix provably unfused but only ~25MB/layer (~300MB/call@16k, ~1.2GB/call@64k) → optimistic ~0.5–1.3%/~0.5–0.8%, below bar. Production never touched in R3.

## Barrier outcome (R1, measured 2026-09-11, diag image b0784a742b09)
- Target batch3 (Q=[256,3,24,1], full K) confirmed kernel=200 TILE, 39 executions in 12-token 16k diag (13 layers × 3 calls); batch2/batch1 kernel=100 VEC with convK=convV=0; draft Qn=1 VEC; PP Qn>=4 TILE (unchanged path).
- Conversion per batch3 call/layer: convK=convV=8519680 elems at Kn=16640 → ~34MB F16 writes/layer, ~443MB/call over 13 layers + q4_0 reads; ~4x larger at 64k.
- Scale estimate vs dependent call time: ~0.3-0.5% at 16k, ~1% at 64k — below the 2% adoption bar on paper. Proceeding to correctness fixtures + one bounded 64k probe pair for an empirical number (crumb rule); full A/B/B/A series only if probe is repeatable-positive.
- QSA emits no FLASH_ATTN_EXT nodes in the trace (mul_mat path), so the predicate is scoped to dense attention by construction; K%256 guard additionally excludes non-padded forms.
- First 25 FA lines are load-time warmup (empty cache K=256), not request traffic.

## Current State
- Resolved: baseline pinned (master 62d3068d82683d9a6c966eb318af7669a70771f1, image be4163bc3aa149f04ca66c95b207d159f1210f955d5878efd6e8f35a939c26d9, health ok)
- Last relevant evidence: remote `git rev-parse + docker inspect + /health` 2026-09-11
- Blocker: none
- Next: code inspection + diagnostic barrier

## Material Decisions
- 2026-09-11: R1 first per user pack order; R2 diagnostic histogram may be collected alongside but skipping NOT in first timing binary; R3 needs separate-launch proof before any kernel work

## Checkpoint History
- 2026-09-11: goal frozen from user pack; baseline verified; R1 in_progress

## Completion
- Resolved outcomes: R1 rejected (numerical gate + 25-30% regression), R2 rejected (optimistic bound ~0.5–1.5%), R3 rejected (optimistic bound ~0.5–1.3% @16k / ~0.5–0.8% @64k), R4 rejected (~0.07% of PP).
- Commands and artifacts: /home/bench/llama-backups/20260911-fa-batch3 (diag + cand + hist images/logs/parsers); worktrees fa-batch3 (dc47d34f3) and fa-mask (6dde585b3, a0cc486b5) retained unmerged; canonical master untouched at 62d3068d8; production on be416 throughout except guarded diag windows (restored + verified each time).
- Constraint and diff-scope check: zero production source changes; MTP2/ranked112/graphs-off/fusion/q4_0/b-ub/placement frozen; no model/secret/protected-branch changes.
- Final status: complete. Stop.
- Resolved outcomes:
- Commands and artifacts:
- Constraint and diff-scope check:
- Final status:
