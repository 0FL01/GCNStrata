# Goal: time-boxed Milpster ports and comparison

Status: complete
Source: user request, Milpster README and Reddit 1w82kpd
Last updated: 2026-09-05

Pinned reference: `milpster/gfx906-llama-cpp@5e51ecad9c31093fb7b30efd1c6ec55453a2ce4c`.
Sources: [README](https://github.com/milpster/gfx906-llama-cpp/blob/5e51ecad9c31093fb7b30efd1c6ec55453a2ce4c/README.md), [Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1w82kpd/gfx906llamacpp_new_pptg_gains_for_mi50mi60radeon/).

## Objective
Within four hours, classify the advertised Milpster changes against our exact stack, port missing reachable changes, test and compare them, and report accepted/rejected/unmeasured results without replacing production blindly.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Do not add requirements from speculative improvements. Stop at the deadline, preserving evidence and restoring production; a budget boundary is not proof of completion.

## Frozen Contract
- R1: Classify all advertised change groups against current source and topology.
  - Source: user-named README and Reddit post.
  - Acceptance: pinned upstream SHA and adopted/already-present/inapplicable/rejected table.
  - Primary evidence: exact source diffs and direct consumers.
  - Status: verified
  - Evidence: exact Milpster HEAD fetched; classification below. No aggregate upstream merge is justified.
- R2: Port missing applicable patches conservatively, commit and push.
  - Source: “перетащить патчи отсюда к нам”.
  - Acceptance: isolated source commits with attribution; only tested winners promoted, no aggregate merge.
  - Primary evidence: diffs, targeted backend checks and source refs.
  - Status: verified
  - Evidence: Q4 candidates `2208e0f43`/`4520458b5` remain on the experimental branch. Only independent Q6_K commit `34c164b5eb4b132a18ad791e8ae3c37de7955502` was fast-forwarded and pushed to canonical/origin master after numerical, exact-model, and microbenchmark gates. One source file, six added lines.
- R3: Compare current baseline and candidates on the same exact-model workload.
  - Source: “перетестить всё и сравнить”.
  - Acceptance: measured PP/TG, output/acceptance, memory and stability; disclose untested cases and stop early on decisive regression or contamination.
  - Primary evidence: frozen synthetic payloads, timing tables, focused backend tests.
  - Status: verified
  - Evidence: four lanes completed 36 main requests and four valid tool calls; Q6 short-prefill comparison completed another 40 requests. All corresponding output hashes and draft acceptance counts match. Tables below separate kernel gains from end-to-end noise.
- R4: Restore production and publish evidence before the time limit.
  - Source: explicit four-hour budget and runtime safety contract.
  - Acceptance: health/config/GPU checks, no test service/proxy tail, report and pushed documentation.
  - Primary evidence: direct runtime observations and repository commit.
  - Status: verified
  - Evidence: production remains on `mtp-sharded-888c6d43`, model loaded, health OK, restart0, GPUs idle, swap0. Temporary containers/worktrees/build images and proxy listeners removed; no benchmark/build unit running. Final canonical candidate built and version-checked before the original deadline.

### Constraints and non-goals
- Start 2026-09-05 15:43 UTC; deadline 19:43 UTC (epoch 1788637382). Reserve final 20 minutes for restoration/report.
- Baseline source `888c6d43`, production `llama.cpp-gfx906:mtp-sharded-888c6d43`; preserve dflash branch `3881d69861033cb1aa88fd6723b2f9537b6dcb53`.
- Fixed model, q4 KV, chained MTP nmax3, SUB98304, TP2, parallel1; no model weights, secret values, ROCm upgrade or speculative algorithm replacement.
- Check idle and active requests before disruption. Use isolated benchmark loopback endpoint to avoid external-agent contamination.
- Production image/config rollout requires a separate explicit request. Rejected native Q4 experiment is not merged.
- Broad “all” means the advertised change groups and affected verification, not every model/backend combination.

## Change Envelope
- Canonical repository and worktrees; reachable gfx906 CUDA/HIP kernels and their nearest tests. Loader/scheduler edits only if a classified advertised patch requires them on our topology.
- Canonical Dockerfile and temporary build/test containers allowed; no new persistent infrastructure.

## Current Checkpoint
- Complete; no remaining action. User pause 17:27–17:33 UTC did not extend the original 19:43 UTC deadline.
- Adopt only the demonstrated Q6_K narrow-kernel improvement; do not claim a meaningful general PP/TG uplift or roll out without a separate request.

## Advertised patch classification
| Group | Exact-stack classification |
| --- | --- |
| Q4_0 MMQ Vega occupancy | Tested/rejected: `2208e0f43` changes occupancy2 -> occupancy1; PP regresses 0.62–1.61%, TG unchanged. |
| Q4_1 MMQ Vega occupancy | Tested/rejected: eight `blk.0..7.ffn_down.weight` tensors `[17408,5120]`; lane `4520458b5` adds Q4_1 to the Q4_0 policy, without recovering the PP regression. |
| Q6_K I64/occupancy2 (`cd97aeae0`) | Adopted only missing J<64 rows in `34c164b5e`; J64 was already tuned. Exact model has nine Q6_K tensors; measured narrow-kernel benefit, long-workload PP/TG unchanged. |
| Q8/MXFP4 MMQ | Our existing 512-thread gfx906 tuning differs; do not replace it with an unisolated older full table. |
| DFlash mirror (`e9494022b`) | Inapplicable to current chained MTP; our vocabulary-sharded TP2 top1 is already implemented. |
| FA Q8 native / F16-K Q8-V / path selector | Different KV types; direct port does not accelerate Q4/Q4. Previous native Q4 experiment is rejected, not reopened. |
| FA geometry/pipeline probes | Default-off in Milpster and reported losing; converted D256 production geometry is already equivalent. |
| Top-k | Different primitive, not our TP_TOP1_STATS/SELECT; no hot top-k in this dense MTP graph. |
| Robustness (`42fc61855`) | Already present: `043d2d3dd`, `5dc865a3d`, `d98c53b9c`; Milpster ports these from the parent fork. |
| GDN chunk (`80d985f4a`) | Already present (`1248e5e37`); Milpster's extra switches are diagnostics. |
| q8 activation cache (`1a619d0ac`) | Already present and more complete (`775a8051f`, `cfea4a1f6`, `0a694d8ad`). |
| Pipeline off/auto and conservative reserve | Missing policy, but basic fallback and draft exclusion already exist. No current allocation failure; importing a layer-oriented scheduler is not a demonstrated PP/TG patch for TP2. |
| Per-device fit | Conditional auto-context path; our fit=off and explicit 200k context make it inapplicable. |
| Upstream sync / ROCm6.1 pin | Not an isolated architecture-compatible patch; changing runtime/compiler/model stack would invalidate this comparison. |

## Measurements
Same model/runtime settings, temperature0, seed1234, 1024 generated tokens, three identical requests per context and image. Ascending contexts share a prefix: the first requests evaluate 14204/43474/50567 new tokens respectively. PP below is that first/extended pass, not a three-run cold median; TG is the median of three runs.

| Metric (tok/s) | Baseline 888c | Q4_0 | Q4_0 + Q4_1 | Q6_K |
| --- | ---: | ---: | ---: | ---: |
| PP, context14204 | 401.866 | 395.417 | 397.064 | 402.500 |
| PP, context56654 | 300.586 | 297.749 | 297.699 | 300.315 |
| PP, context106197 | 215.252 | 213.927 | 213.813 | 215.192 |
| Median TG, context14204 | 48.211 | 48.121 | 48.185 | 48.186 |
| Median TG, context56654 | 32.329 | 32.308 | 32.335 | 32.333 |
| Median TG, context106197 | 25.641 | 25.651 | 25.646 | 25.645 |

Q4 policies regress PP by 0.62–1.61% and show no TG gain. Q6 long-workload changes (-0.090..+0.158% PP, -0.053..+0.017% TG) are noise, not a claimed general speedup.

The exact per-rank Q6_K attention matrix M6144/K5120 shows an isolated kernel improvement:

| Batch width | Baseline | Q6_K candidate | Latency change |
| --- | ---: | ---: | ---: |
| N16 | 357.98 us | 207.81 us | -41.95% |
| N32 | 455.80 us | 305.24 us | -33.03% |
| N64, unchanged control | 520.91 us | 521.26 us | +0.067% |

The baseline microbench uses the Q4 candidate test image, whose Q6 implementation is unchanged. It is not a full-model TG comparison.

Short-prefill exact-model confirmation: ten requests per N/image, 64 generated tokens, `cache_prompt=false`; medians below exclude the first request of each shape to avoid graph warm-up. All 40 outputs and corresponding acceptance counts match exactly.

| Metric | Baseline | Q6_K candidate |
| --- | ---: | ---: |
| N16 prompt time | 413.486 ms | 412.124 ms |
| N32 prompt time | 490.339 ms | 488.602 ms |
| N16 request wall | 1.72831 s | 1.72567 s |
| N32 request wall | 1.86781 s | 1.86183 s |

Observed 1.36–1.74 ms prompt savings (about0.3%) do not establish a meaningful end-to-end gain. Promotion is justified by the large isolated kernel benefit, exact correctness and absence of a material long-workload regression, not by these small endpoint differences.

## Verification and artifacts
- ROCm0 against CPU reference: 120/120 affected Q4_0 cases, 120/120 Q4_1 cases, 14/14 Q6_K cases, and 3/3 exact Q6 matrix shapes. Other individual backends were skipped; exact-model TP2 runs exercised both GPUs.
- Peak VRAM stayed about14.631/14.456 GiB across all four main lanes; busy clocks1300MHz, swap unused, memory PSI unchanged during each lane. Host available RAM remained above108GiB.
- Frozen main payload SHA256 values: `92d3b23268d73769643e3cd11b1c33a4a1aa693b78c1721d5dc87385e60afd76`, `35feb4e87f4c966b76b07c78d2c425fa8ffc11925c29236a3afe7b844b12b3e6`, `5591e500f8c3cf06f89fb76c85be2769e9570bfaad722486b21f08d93c479c6e`.
- Small raw payload/result artifacts remain at `/tmp/milpster-bench`; backend evidence is in `/tmp/milpster-*.log`. These are temporary files, not running services.
- Setup failures (missing router model, one pre-request lane transition, initial empty Q6 filter) contributed no performance samples. Completed results were not overwritten.
- Final canonical image: `llama.cpp-gfx906:milpster-q6-34c164b5e`, ID `sha256:612ca805966b115a7a324d29eb21f6133c1b3ae57d7608b2178efacacc1dcbdd`; `--version` reports build10830/commit34c164b5e. GPU A/B used the clean-source test build of the same commit; the final canonical rebuild was version-checked.
- Canonical/origin master: `34c164b5eb4b132a18ad791e8ae3c37de7955502`. Rejected Q4 branch retained remotely. Dflash branch remains exactly `3881d69861033cb1aa88fd6723b2f9537b6dcb53`.
- Production unchanged on `mtp-sharded-888c6d43`; no config/model/KV/MTP tuning changes. No test containers, build workers, experimental worktrees, or proxy listeners remain. Only final candidate image is retained among experiment images.

## Completion
- R1-R4 verified before the four-hour deadline. Adopted one narrowly applicable source patch; rejected Q4 occupancy changes and classified the remaining advertised groups without an aggregate merge.
- Diff scope: one gfx906 config file, six added lines. Required source tests, exact-model comparisons and restoration passed. Final status: complete; production rollout remains a separate decision.
