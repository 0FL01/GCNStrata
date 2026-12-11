# Goal: Adaptive chained-MTP depth

Status: complete
Source: user-approved plan in this session
Last updated: 2026-09-03

## Objective
Determine whether chained Qwen35 MTP needs workload/context-dependent depth and, only if fixed-depth evidence supports it, implement and measure the smallest chain-aware adaptive controller.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: Compare fixed MTP depths 2, 3, and 4 across representative context and workload classes.
  - Source: approved RECON plan.
  - Acceptance: one controlled sweep covers approximately 8k, 64k, 128k, and 190k contexts for Russian reasoning, English prose, and code/JSON/tool behavior, with TG, wall time, draft cost, acceptance, graph transitions, VRAM, swap, and PSI recorded.
  - Primary evidence: fixed-depth sweep table from the current pinned image.
  - Status: verified
  - Evidence: 39-request sweep used manifest SHA-256 `0c3dc3c1592421e2ad681a0e059b177521a125ec9b457c61f23af620275df4db`. Across RU/EN/code, mean n=3 TG beat n=2 by 0.77%, 5.88%, 9.40%, and 9.41% at 8k/64k/128k/190k. The only n=2 winner was 8k code (-1.31% for n=3), confirmed in reverse-order three-run medians: 41.75 vs 40.94 tok/s (+1.98% for n=2). n=4 changed all 12 main output hashes and is excluded by C3; it crossed the gfx906 4-row/5-row verification topology boundary. All depths produced the same valid tool call semantics. Peak VRAM grew about 74.3 MiB/GPU from n=2 to n=3 and another 79.7-80.4 MiB/GPU to n=4; swap and PSI had no material activity.
- R2: Apply the first sufficient depth policy supported by R1.
  - Source: approved RECON plan.
  - Acceptance: if one fixed depth materially wins throughout, retain it with no source patch; otherwise implement an opt-in, chain-aware, per-sequence controller bounded by the measured useful range, with hysteresis and depth telemetry.
  - Primary evidence: R1 comparison plus focused source diff when applicable.
  - Status: verified
  - Evidence: an opt-in 2/3 controller was implemented and measured on feature commit `75cda540`. Its 64-round early signal was not predictive over longer completions: all tested short requests switched to depth 2, but fixed depth 3 was faster. The selected policy is therefore the existing fixed depth 3; the experiment is not promoted.
- R3: Verify and publish any required source/image change.
  - Source: “начинай итеративную реализацию”.
  - Acceptance: focused build/tests pass, commits are pushed to `0FL01/mx-llama.cpp`, and a pinned candidate image reports its exact commit; not applicable if R2 retains a fixed depth without source changes.
  - Primary evidence: source refs, focused checks, immutable image ID, and runtime version.
  - Status: not_applicable
  - Evidence: the selected fixed-depth policy requires no source or image change. The rejected experiment remains reproducible on pushed branch `origin/perf/mtp-adaptive-depth` at `75cda540c7005c724ed9db2c0ca45d630b242a49`; CPU Release server build passed and HIP test image `sha256:6da08b816d3a8a2e3741b303366b71bf83be39beef3de0f51655ea22f17887e4` ran the exact model.
- R4: Compare the selected policy against current fixed depth 3.
  - Source: “жду отчёт со сравнением”.
  - Acceptance: identical deterministic workload A/B reports output/tool correctness, TG, draft and wall time, depth residency/transitions when adaptive, VRAM, swap, and PSI.
  - Primary evidence: same-binary controlled A/B table, or R1 if no adaptive patch is justified.
  - Status: verified
  - Evidence: same-image fixed-3 versus adaptive A/B used three identical 7961/2048-token code runs, one 7959/1024-token English run, and one valid 63906-token tool call. Code median TG regressed 48.14 -> 46.55 tok/s (-3.30%), generation time rose 3.41%, and wall time rose 3.46%. Total draft time fell 12.44%, but draft rounds rose 22.35%, normalized draft cost rose 2.84%, and mean accepted length fell 3.39 -> 2.77. English TG regressed 5.77%; the long tool request remained effectively unchanged. Mixed wall time rose 1.43%. Every normalized output hash matched and both tool calls were valid.
- R5: Restore production after all isolated tests.
  - Source: runtime safety invariant.
  - Acceptance: authoritative Compose remains on its pre-task image/config unless a later explicit rollout is requested; health, restart count, GPU state, swap, and PSI are normal.
  - Primary evidence: direct post-test runtime checks.
  - Status: verified
  - Evidence: production remains on `llama.cpp-gfx906:mtp-sharded-888c6d43` with fixed `spec-draft-n-max=3`; health is OK, restart count is zero, both GPUs are idle and healthy, swap is unused, and memory PSI is zero.

### Constraints
- C1: Freeze `LLAMA_SPEC_CHAIN_SUB=98304`, `p_min=0`, TP2 sharded output, one slot, `parallel=1`, model/KV/cache settings, and hardware clocks during comparisons.
- C2: Do not mix SUB tuning, scheduler pool, online phase timing, or unrelated rollback/meta changes into this objective.
- C3: Preserve deterministic greedy output and valid tool-call JSON.
- C4: Preserve `dflash-tensor-b10808` exactly at `3881d69861033cb1aa88fd6723b2f9537b6dcb53`.
- C5: Check idle before disruption, never print the API secret, and restore production after testing.

### Non-goals
- Depth above 4, scheduler pooling, a generic cost-model framework, or production rollout without separate approval.

## Change Envelope
- Target: fixed-depth temporary presets/harness; if R1 requires it, `common/speculative.cpp` and its nearest state/header/test consumers; canonical Dockerfile image.
- Allowed: one per-sequence bounded controller, acceptance feedback, hysteresis/epochs, and concise telemetry.
- Forbidden: public API redesign, new dependency, persistent state, model mutation, or authoritative runtime config edit during screening.
- Benchmark budget: one screening run per fixed depth/workload/context cell, then repeat only the selected fixed/adaptive comparison.

## Current Checkpoint
- Closes: R1-R5.
- Smallest next action: none; closure check passed.
- Expected evidence: recorded above.
- Stop or replan if: not applicable.

## Current State
- Resolved: R1-R5. Fixed depth 3 remains the runtime policy; the adaptive candidate is rejected and isolated on its feature branch.
- Last relevant evidence: same-image A/B preserved every output but adaptive code TG regressed 3.30%, English TG regressed 5.77%, and mixed wall time regressed 1.43%.
- Blocker: none.
- Next: none.

## Material Decisions
- 2026-09-03: Do not port PR #27210 directly; its generic loop does not control the current chained path.
- 2026-09-03: Reuse a deterministic common prefix across increasing context buckets so the sweep evaluates roughly one 190k prefill per depth rather than twelve.
- 2026-09-03: Exclude depth 4 despite its speed at short contexts because every main output diverged from fixed n=3 at the gfx906 target-verification topology cliff.
- 2026-09-03: Limit the candidate to n=2/3. Start at 3, and only below 32k make one 3->2 transition after a 64-round epoch when third-position acceptance is below 0.64; never oscillate or reduce long-context depth.
- 2026-09-03: Reject the candidate after A/B. Early third-position acceptance of 0.422-0.547 understated later value, causing 22.35% more target verification rounds and lower end-to-end TG despite lower total draft time. A longer epoch would leave too little generation to recover its cost, while reversible EMA would add graph churn.

## Checkpoint History
- 2026-09-03: User approved the RECON plan and comparative implementation workflow.
- 2026-09-03: Completed n=2/3/4 sweep at 8k/64k/128k/190k plus tool checks; production restored.
- 2026-09-03: Reverse-order three-run confirmation reproduced the sole safe-range exception: n=2 beat n=3 by 1.98% on 8k code with exact output.
- 2026-09-03: Implemented and pushed one-file opt-in candidate `75cda540`; CPU build and exact-model candidate startup passed.
- 2026-09-03: Same-image fixed/adaptive A/B showed a 3.30% code TG regression and 1.43% mixed wall regression; production was restored unchanged.

## Completion
- Resolved outcomes: R1, R2, R4, and R5 verified; R3 not applicable because the selected policy has no source/image change.
- Commands and artifacts: 39-cell fixed-depth sweep; reverse-order confirmation; feature commit `75cda540`; CPU build; test image; five-request same-image A/B.
- Constraint and diff-scope check: SUB, p_min, model, KV/cache, TP2, hardware, and request data stayed fixed; output/tool correctness passed; canonical master, Compose, and preserved runtime branch were not changed.
- Final status: complete; retain fixed depth 3 and do not merge or deploy the adaptive experiment.
