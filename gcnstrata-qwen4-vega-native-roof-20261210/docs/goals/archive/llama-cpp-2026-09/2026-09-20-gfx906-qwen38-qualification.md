# Goal: gfx906 Qwen3.8 optimization qualification

Status: active
Source: user instruction in this session and the supplied optimization sequence
Last updated: 2026-09-21

## Objective

Produce an evidence-backed decision for the in-scope gfx906/Qwen3.8 optimization sequence on benchmark host: quantify `7bcdb78` GCN MMQ against `ef9c2a110`, isolate the Custom AllReduce and MTP optimization runtime flags, and, only if the donor is applicable, qualify the recurrent snapshot ring `7c5afc123`. Preserve the current Qwen3.8 MTP2/TP2 deployment and leave production on the known-good configuration unless a later explicit rollout is requested.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes

- R1: Freeze a reproducible current baseline and workload manifest.
  - Source: user request for iterative, controlled testing and the repository runtime contract.
  - Acceptance: an artifact manifest records the exact source/image/config/model identity, two gfx906 devices, request fixtures, warmup/repetition policy, and measured PP/TG/acceptance/output-hash fields before candidate qualification starts.
  - Primary evidence: `/home/bench/llama-backups/20260920-gfx906-qwen38-qualification/baseline-manifest.json` and fixture manifest.
  - Status: verified
  - Evidence: `/home/bench/llama-backups/20260920-gfx906-qwen38-qualification/baseline-manifest.json` records source `7bcdb78a015a68bb7f749b059cf8d0e30ad0eb9f`, image `sha256:ed629fe3682781919da2d9b44355d18e358c119f2042ccbbe3d0eca81f961664`, current Q4_0 model size, protected ref, current preset/compose hashes, enabled flags, and deterministic 16,384/49,152-token fixtures. A current-image 16k smoke passed with 512/512 tokens, PP 362.95 tok/s, TG 43.56 tok/s, draft acceptance 325/372, and `stop_type=limit`; health/load/idle gates were green.

- R2: Quantify the GCN MMQ change.
  - Source: supplied sequence item 1: compare `ef9c2a110` with a clean `ef9c2a110 + cherry-pick 7bcdb78` candidate, including Q4_0 PP at ubatch 256/512/1024.
  - Acceptance: the primary A/B uses the same `ef9c2a110` base and differs only by the `7bcdb78` cherry-pick; it reports PP at 2k/16k prompts and ubatch 256/512/1024 plus TG at empty/16k/64k/128k/192k contexts, with three post-warmup repetitions for the selected confirmation cells. Exact output, MTP acceptance, VRAM, swap, PSI, and runtime health are recorded. The already deployed full `7bcdb78` image is contextual evidence only because its intervening commits would confound a pure GCN attribution. Decide adopt, reject, or neutral from measured deltas; do not use the upstream headline as local evidence.
  - Primary evidence: immutable candidate image/version, raw request results, and `r2-gcn-mmq-summary.json`.
  - Status: verified
  - Evidence: The clean candidate worktree is `ef9c2a110 + 7bcdb78` at local commit `995fddd9a5`; image `sha256:4b61c174eb68f60093d550c724c339cf8186abd066699d471ade050a7cd128ca`. The matched ubatch-1024 confirmation cells in `r2-clean-gcn-summary.json` have three repetitions at 16k/49k: output hashes, acceptance, token count, and stop type match; PP is `-7.0637%` at 16k and `-6.0173%` at 49k, while TG is `+0.0644%` and `-0.0201%`. The requested extended screen and ubatch cells are complete in `r2-gcn-mmq-summary.json`: at ubatch 1024, PP deltas are `-6.72%` (2k), `-6.96%` (16k), `-5.72%` (64k), `-4.44%` (128k), and `-3.66%` (192k); at ubatch 256, PP is `-4.86%` (2k) and `-5.23%` (16k); at ubatch 512, PP is `-2.63%` (2k) and `-4.08%` (16k). TG stayed within `-0.30%` to `+0.12%` on the non-near-empty cells. All ten paired cells have equal output hashes, token counts, stop type, and MTP acceptance. The one-token near-empty proxy is explicitly recorded in `r2-fixture-extension.json` and is not used to claim PP benefit. Resource/VRAM/swap/PSI evidence is in `r2-resource-snapshot-after-screen.json`. Decision: reject `7bcdb78` as an incremental end-to-end optimization for this Q4_0 workload; it has no TG adoption signal and repeatable PP regression.

- R3: Isolate the runtime optimization flags on the same source/image.
  - Source: supplied sequence item 2: `GGML_ENABLE_CUSTOM_AR=1` and `LLAMA_ENABLE_MTP_OPT=1`.
  - Acceptance: verify whether each named variable is an effective control in the exact source/image before benchmarking. Compare `GGML_ENABLE_CUSTOM_AR` off/on on the frozen workload. If `LLAMA_ENABLE_MTP_OPT` is not read by the source/binary, mark that exact variable not applicable with source evidence instead of fabricating an A/B; qualify only the implementation-equivalent MTP gates actually present in the source (`LLAMA_MTP_DEFERRED_PREFILL` and `LLAMA_MTP_NO_KV_ONLY`) when they are needed to answer the optimization question. The live compose already has both named variables enabled, so this outcome measures incremental value rather than assuming they are absent.
  - Primary evidence: per-arm compose snapshots, raw results, and `r3-runtime-flags-summary.json`.
  - Status: verified
  - Evidence: `r3-source-controls.json` (`sha256 9b4795c11ce8db9b223d76f348c61c6e0fe6d679f7dee07b9d98e0886b222546`) proves that `GGML_ENABLE_CUSTOM_AR` is read by the CUDA source while the exact `LLAMA_ENABLE_MTP_OPT` name has no C/C++/HIP reference and is therefore not applicable as a control. `r3-runtime-flags-summary.json` (`sha256 344773bfdded7528e859d2370ec15595dd262d3b456bd468fcc346288862ddc9`) contains three-repetition 16k/49k A/Bs with exact output hashes, token counts, stop types, and MTP acceptance preserved. Custom AR on versus off improves TG by `+7.6302%` at 16k and `+6.0837%` at 49k, with neutral PP (`-0.0983%`/`-0.0488%`), so it remains enabled. The implementation-equivalent controls do not help: `LLAMA_MTP_DEFERRED_PREFILL=0` changes TG by `-0.0057%`/`-0.2021%`, and `LLAMA_MTP_NO_KV_ONLY=1` by `-0.1080%`/`-0.2676%`; both are rejected for adoption. Authoritative production was restored and verified on the known-good image after the arms.

- R4: Determine applicability and qualify the recurrent snapshot ring.
  - Source: supplied sequence item 3: donor commit `7c5afc123`.
  - Acceptance: inspect the exact donor diff; if it can be minimally and cleanly backported to an isolated worktree based on the winning R2/R3 source, compile focused coverage and run a matched A/B with exact output/acceptance gates. Record a measured adopt/reject/neutral result. If the donor is unavailable, conflicts materially, or fails correctness/compile gates, record the concrete reason and stop this branch without weakening the contract.
  - Primary evidence: donor provenance, isolated diff/worktree manifest, focused build/test output, raw A/B results, and `r4-snapshot-ring-summary.json`.
  - Status: verified
  - Evidence: Donor provenance is `donor-7c5afc123.patch`, exact commit `7c5afc123df6959b792faa7c16946baeb78564bd`, SHA-256 `253110798f0c3476bceb334eaf11d1cb39212553146e32ce11c0becc32ebd557`. The isolated worktree `/home/bench/src/worktrees/gfx906-qwen38-snapshot-ring` was based on `7bcdb78a01`; 14 donor files applied, `git diff --check` passed, and the image `sha256:cd81564bfbcaad9f9c8d538ac6e113569ed11cb2b392f5f046dcbf0a644fdbd2` built successfully. The two Qwen4EXP-specific conflicts were deliberately excluded because the current model is `qwen35` and the fork's existing QWEN4EXP rollback exclusion is a known correctness boundary. Candidate startup/health passed and the runtime logged `gdn-chunk-snapshots: keep_rs chunked path TAKEN (default)`. The first deterministic 16k request changed output hash from baseline `d4801f4b616e...` to `454b0ba402b...` and MTP acceptance from `325/372` to `325/371`; therefore the exact-output/correctness gate failed and the branch was stopped before further repetitions. Decision: reject the donor backport; no performance claim is valid.

- R5: Resolve only genuinely new follow-up interactions.
  - Source: supplied sequence items 4–5 and prior repository goals.
  - Acceptance: do not repeat unchanged experiments already closed by `2026-09-04-gfx906-q4-native-fa.md` (native Q4 FA rejected on exact output/performance) or `2026-09-03-adaptive-mtp-depth.md` (adaptive depth rejected). If R4 produces a materially different accepted baseline, qualify only the resulting snapshot-ring + adaptive-depth interaction with a new falsifiable workload; otherwise mark this outcome not applicable with those prior evidence references. DFlash/DFlash2 remains outside this goal as a separate drafter strategy.
  - Primary evidence: prior goal closure evidence or a new interaction A/B artifact.
  - Status: not_applicable
  - Evidence: R4 produced no correctness-preserving accepted baseline, so no snapshot-ring + adaptive-depth interaction is in scope. The unchanged native-Q4 FA and adaptive-depth candidates remain covered by completed negative goals `2026-09-04-gfx906-q4-native-fa.md` and `2026-09-03-adaptive-mtp-depth.md`; DFlash/DFlash2 remains explicitly outside this goal.

- R6: Preserve and verify production after each isolated arm and at closure.
  - Source: repository remote-runtime safety contract.
  - Acceptance: after every disruptive test, authoritative Compose is restored to the pre-goal known-good image/config (`7bcdb78` image with the current preset and both runtime flags enabled); health is OK, model is loaded, the authenticated slot is idle, both GPUs are idle, swap/PSI are normal, and no fatal runtime marker is introduced.
  - Primary evidence: guarded transition records, final Compose/config snapshot, health/slots/GPU checks, and post-test logs.
  - Status: verified
  - Evidence: After the R4 correctness failure, the candidate benchmark was stopped only after the slot became idle and GPU use returned to `0 0`; authoritative Compose was restored without changing the model preset. Closure artifact `/home/bench/llama-backups/20260920-gfx906-qwen38-qualification/r6-final-closure.json` (`sha256 96e761aa8460fa32a97ecb6991f6fb66dce34847b7d828a3529cfd92e2e6b3cf`) proves Compose syntax, production image `sha256:ed629fe...`, build `10843 commit 7bcdb78a01`, loaded/healthy model, idle slot, GPU use `0/0`, canonical source `7bcdb78a01`, protected ref `dflash-tensor-b10808=3881d69861033cb1aa88fd6723b2f9537b6dcb53`, unchanged compose/models hashes, and no fatal post-restore runtime markers.

### Constraints

- C1: Freeze the live model and MTP2/TP2 contract: `/models/orcarouter_Qwen3.8-27B-Uncensored-Q4_0.gguf`, tensor split `1,1`, one slot/parallel sequence, context `200000`, Q4_0 K/V, Flash Attention, batch/ubatch `1024` unless the R2 ubatch cell explicitly changes only that variable, and the current sampling/request manifest.
- C2: Use matched requests, warmups, three repetitions for confirmation, and one controlled variable per arm; report PP and TG separately rather than converting a microbenchmark headline into an end-to-end claim.
- C3: Require deterministic output hashes and valid MTP acceptance for a candidate to remain eligible; a correctness mismatch rejects the candidate before performance adoption.
- C4: Check authenticated slot idle and GPU use 0% before every recreate; never print or persist `.env` values; do not alter model weights or the active unrelated goal artifacts.
- C5: Preserve `dflash-tensor-b10808` exactly at `3881d69861033cb1aa88fd6723b2f9537b6dcb53` and keep candidate source in isolated worktrees.
- C6: Treat a repeatable median improvement of approximately 2% or greater in the candidate's target metric, with no material complementary-path regression or correctness loss, as the minimum evidence for adoption; smaller changes remain measured but are not promoted without explicit user direction. This is the narrow operational interpretation of “профит”.

### Non-goals

- Repeating the unchanged rejected native-Q4 FA implementation or unchanged adaptive-MTP implementation.
- DFlash/DFlash2 or a replacement drafter strategy.
- Broad upstream/fork patch harvesting, unrelated MMQ/FA/MoE tuning, model conversion, model-weight changes, or automatic production rollout.
- Editing or closing the active `2026-09-13-expert-cache-ubatch-ab.md` goal or its artifacts.

## Change Envelope

- Target: isolated source worktrees/images, temporary guarded runtime presets, fixed Qwen3.8 request fixtures, and this goal's evidence directory.
- Expected remote paths: `/home/bench/src/worktrees/`, `/home/bench/llama-backups/20260920-gfx906-qwen38-qualification/`, temporary Compose/model snapshots under that evidence directory, and the canonical source only for read/provenance checks.
- Allowed: building immutable images from `ef9c2a110`, `7bcdb78`, and a minimal isolated snapshot-ring backport; temporary environment/preset changes needed for one arm; focused tests and benchmark harnesses.
- Forbidden: changes to model weights, `.env`, protected branch, unrelated goal artifacts, permanent production config/image changes, new dependencies, or merging/pushing an experimental candidate without a separate explicit rollout request.
- Benchmark budget: screen the frozen cells once per arm; repeat only the confirmation cells and candidates that pass correctness and show a falsifiable positive signal.

## Current Checkpoint

- Closes: R4, R5, and R6.
- Smallest next action: none; all frozen outcomes are resolved and production is restored.
- Expected evidence: the closure artifacts and final local goal diff remain sufficient for a resumable audit.
- Stop or replan if: a future explicit request opens a new qualification goal; do not reopen this completed contract implicitly.

## Current State

- Resolved: every frozen outcome is resolved. R2 rejects GCN MMQ as an incremental end-to-end improvement for this Q4_0 workload; R3 keeps Custom AR enabled, marks the exact named MTP variable not applicable, and rejects both actual MTP escape-hatch arms; R4 rejects snapshot-ring on the first exact-output mismatch; R5 is not applicable; R6 restores and verifies production. Existing goals provide the prior negative evidence for unchanged native-Q4 FA and adaptive-depth candidates.
- Last relevant evidence: `r2-gcn-mmq-summary.json`, `r2-resource-snapshot-after-screen.json`, `r2-fixture-extension.json`, `r3-source-controls.json`, `r3-runtime-flags-summary.json`, `r4-snapshot-ring-summary.json`, `r6-final-closure.json`, baseline manifest, and final live health/slot/GPU gates. Canonical master is clean at `7bcdb78a015a68bb7f749b059cf8d0e30ad0eb9f`; protected `dflash-tensor-b10808` is unchanged.
- Blocker: none known.
- Next: none within this completed goal.

## Material Decisions

- 2026-09-20: The supplied statement that production is still on `ef9c2a110` is stale on benchmark host; live Compose and `llama-server --version` prove that `7bcdb78` is already deployed. R2 therefore uses an isolated `ef9c2a110` baseline against the live `7bcdb78` candidate rather than performing an unnecessary production switch.
- 2026-09-20: The supplied statement that the two runtime flags are absent is stale; both are already enabled in authoritative Compose. R3 will isolate their value with temporary off/one-at-a-time arms.
- 2026-09-20: Source review found no `LLAMA_ENABLE_MTP_OPT` read in `common/speculative.cpp` or any other C/C++/HIP source; actual MTP controls are `LLAMA_MTP_DEFERRED_PREFILL` (default-on for the current single-sequence path) and `LLAMA_MTP_NO_KV_ONLY` (default-off escape hatch). Do not benchmark the named no-op as if it were effective.
- 2026-09-20: Prior native-Q4 FA and adaptive-depth goals are closed negative qualifications. They are not repeated unchanged; only a proven new interaction after snapshot-ring adoption can reopen an in-scope measurement.
- 2026-09-21: Clean `ef9c2a110 + 7bcdb78` confirmation at ubatch 1024 is correctness-equivalent but not beneficial on the frozen 16k/49k workload: PP regresses 6.02–7.06% and TG is within 0.07%. The supplied upstream microbenchmark headline is not adopted as an end-to-end result.
- 2026-09-21: The API rejects a zero-token prompt with HTTP 400; the requested near-empty TG cell therefore uses one valid seed token, with this deviation recorded in `r2-fixture-extension.json` rather than silently treating a failed request as data.
- 2026-09-21: A first systemd benchmark launcher expanded unset shell variables before execution and wrote valid results to `--.*`; those artifacts were discarded. The corrected screen runs a fixed script file and writes only named evidence files.
- 2026-09-21: The complete clean R2 screen is negative for adoption. Across ubatch 256/512/1024 and contexts 2k/16k/64k/128k/192k, the exact candidate output/acceptance gates pass, TG is neutral within measurement noise, and PP regresses on every meaningful paired cell. The candidate was removed and authoritative production `7bcdb78` was restored with health/idle/GPU gates green.
- 2026-09-21: R3 source review and matched three-repetition A/B completed. `GGML_ENABLE_CUSTOM_AR` is real and improves TG by `+7.63%` at 16k and `+6.08%` at 49k with exact-output/acceptance invariants; keep it enabled. Exact `LLAMA_ENABLE_MTP_OPT` is not read by the source, and the actual `LLAMA_MTP_DEFERRED_PREFILL`/`LLAMA_MTP_NO_KV_ONLY` controls produced no positive signal, so those escape-hatch arms are rejected.

## Checkpoint History

- 2026-09-20: Created this active goal after checking existing goal documents, canonical source, live Compose, model preset, image provenance, and runtime idle state. No candidate benchmark has yet been run under this goal.
- 2026-09-20: R1 baseline manifest and current-image smoke completed. The existing 16k/49k deterministic token fixtures are accepted for the current Qwen3.8 tokenizer/model family; a longer-context fixture expansion remains part of R2 screening.
- 2026-09-20: A preliminary production-image versus `ef9c2a110` comparison was run at ubatch1024, but the full current master contains six commits between `ef9c2a110` and `7bcdb78`; those results are retained as contextual evidence, not as the clean GCN attribution. Build the required `ef9c2a110 + 7bcdb78` cherry-pick candidate before closing R2.
- 2026-09-21: Built isolated `ef9c2a110 + 7bcdb78`, completed matched 16k/49k three-repetition confirmation, and recorded the negative clean signal. Extended deterministic fixture screen is running on the candidate; production must be restored before R3.
- 2026-09-21: Completed the ubatch-1024 extended screen plus ubatch-256/512 paired cells for both arms. Wrote `r2-gcn-mmq-summary.json` and resource evidence, rejected the GCN-only delta, and restored authoritative production before R3.
- 2026-09-21: Completed Custom AR and actual MTP-control arms, wrote `r3-runtime-flags-summary.json`, and restored authoritative production. Proceed to the isolated donor snapshot-ring build without re-opening rejected GCN/native-Q4/adaptive-depth work.
- 2026-09-21: Applied the donor snapshot-ring patch in an isolated `7bcdb78` worktree, excluded only the unrelated Qwen4EXP conflict, built successfully, and confirmed the ring path was active. The first deterministic Qwen3.8 `qwen35` request changed output hash and MTP acceptance; stopped immediately and rejected R4. Restored production and passed the final closure gate.

## Completion

- Resolved outcomes: R1 verified; R2 verified/rejected for adoption; R3 verified with Custom AR kept and exact `LLAMA_ENABLE_MTP_OPT` marked not applicable; R4 verified/rejected on correctness; R5 not applicable; R6 verified.
- Commands and artifacts: clean R2 A/B and extended screen in `r2-gcn-mmq-summary.json`; source-control and runtime-flag A/B in `r3-source-controls.json` and `r3-runtime-flags-summary.json`; donor provenance/build/correctness result in `r4-snapshot-ring-summary.json`; final production closure in `r6-final-closure.json`.
- Constraint and diff-scope check: production Compose/model preset are restored; model weights, `.env`, protected `dflash-tensor-b10808`, canonical source, and unrelated active goal artifacts were not changed. Experimental source remains isolated in worktrees; no experimental image was rolled out or pushed.
- Final status: complete
