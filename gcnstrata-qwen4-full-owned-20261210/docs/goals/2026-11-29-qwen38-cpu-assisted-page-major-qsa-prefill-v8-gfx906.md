# Qwen3.8-Flash-Next — CPU-Assisted Page-Major QSA Prefill V8

Status: **complete**
Source: user V8 request, 2026-11-29, §§1–6. Plan is a map of falsifiable hypotheses, not a fixed implementation prescription.
Last updated: 2026-11-30

## Objective
Measure and reduce cold QSA prefill's actual critical path on four 16 GiB gfx906 MI50s and the Xeon E5-2698B v3. Qualify and manually deploy only reproducible end-to-end improvements; preserve negative results and the next discriminating experiment when research continues across sessions. No speedup is assumed or guaranteed by the architecture proposal.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied. Continue research while an in-scope, materially different falsifiable hypothesis remains; do not declare completion merely because a prototype loses.

## Frozen Contract

### Required Outcomes
- R1: Establish current architecture/baseline and real cross-query locality.
  - Source: §§1–2,6; named prior goals and RECON artifacts.
  - Acceptance: provenance-pinned call flow, real query/KV/selection tapes across QSA layers and positions, group T2/4/8/16/32 cell/page unions and reuse, and cold 4K/16K/64K/128K/256K/384K observations using current production context configuration. Distinguish real AgentOps inputs from synthetic long extensions.
  - Primary evidence: sanitized reports and reproducible capture/analyzer scripts in `artifacts/qwen38-qsa-prefill-v8-20261129/`; large raw activation tapes remain on benchmark host with hashes.
   - Status: verified
   - Evidence: `ARCHITECTURE.md`, six cold lengths and controlled AgentOps; `extended-locality.json` covers1356 sampled selections/all12 QSA ordinals/all7 input sets/T2–T32. `tape-manifest.json` pins21 activation tapes/3.29GB and fixture/config/source/ELFs. Larger inputs are synthetic64K repetitions, not organic AgentOps.
- R2: Test shared/page-major execution and CPU/GPU planning economics.
  - Source: §§2–4,6.
  - Acceptance: multiple measured HIP activation-replay iterations against current V4/QK2, numerical oracles, CPU AVX2/GPU planner comparison including transfers/synchronization, compiler resource evidence and available hardware counters. Explicitly mark unavailable measurements; do not substitute source-byte estimates for HBM/L2 traffic.
  - Primary evidence: prototype sources, raw replay/planner timings, correctness and counter receipts with analysis.
   - Status: verified
   - Evidence: exact membership oracles, loaded/idle CPU AVX2, full CPU roundtrip1.34–1.45ms vs direct GPU31.5–31.7µs; live output/partial oracles; shared/grid/P1/P2/P3 HIP replays; compiler and all27 complete EA0+EA1 traffic/utilization counter sets. Full sparse CPU-band ID path is exact on tested tapes but384K5.441ms vs GPU5.168ms. Negative outcomes and limits in `REPORT.md`; no attention/CPU prototype promoted.
- R3: Integrate confirmed improvements, qualify E2E, and reprice PP4.
  - Source: §§4–6 and final execution instruction.
  - Acceptance: surviving candidates tested individually on matched cold workloads against shipped baseline, correctness and subsequent decode checked, all four stages reprofiled after accepted changes; only qualified changes committed/pushed to `0FL01/GCNStrata:main`, built and manually deployed. Losing candidates are not promoted; absence of a winner is not proof that all hypotheses are exhausted.
  - Primary evidence: paired request receipts, stage profiles, fork commit/build SHA and deployment/rollback receipt, or explicit no-go per tested candidate.
   - Status: verified
   - Evidence: clean A/B/A,26/26 full fresh retained IDs and cold signatures exact;128K79.049→74.490s (−5.767%),384K256.623→208.350s (−18.811%), short controls neutral, decode+0.084%. All four genuine stage profiles complete. Fork main`2dcd45be`, qualified ELF48362526… deployed manually. Post-profile equal-QSA cuts12/24/36 failed C02 signatures (466/stop→512/length), stopped and not promoted.
- R4: Maintain resumable research and a healthy production service.
  - Source: final execution instruction; repository operating rules.
  - Acceptance: this journal, artifacts and runbook reflect measured state; relevant control-repo changes committed/pushed without unrelated changes; lab GPU owners stopped, selected qualified production healthy with expected SHA, authenticated smoke and 401; temporary bulk outputs cleaned without deleting retained evidence or other work.
  - Primary evidence: final status/auth receipt, Git publication and artifact manifest.
   - Status: verified
   - Evidence: control evidence/docs92a3fb87 pushed; fork main2dcd45be. V8 restored after balance no-go; final health200/auth200/401/content42/cached0, expected live SHA, Compose unchanged, only production GPU owner and VmLck106.925GB/compact0. Redundant bundles cleaned; raw tapes/witness/provenance and unrelated files preserved. See final-status/API/runtime/cleanup receipts.

### Constraints and non-goals
- Preserve B3 weights, quantization, attention semantics, penalties, V7 short/bulk boundary, memory locks, `vm.compact_unevictable_allowed=0`, `pci=noats`, secrets and unrelated dirty worktrees.
- Production may stop for GPU experiments; inspect ownership/traffic first, serialize via existing `gpu.lock`, and never restore production onto occupied GPUs.
- Read exact runtime files immediately before edits; back up compose and create new JSONs; deployment/model selection/rollback remain manual. Diagnostic ELFs are not releases.
- Cold cache means zero reused input tokens, not an OS page-cache flush or free startup warmup. Report those separately.
- No model downloads, changed weights, automatic profiles/rollback, unrelated decode optimization or blanket performance claim from isolated kernels.

## Change Envelope
- Engine: fresh `.wt/q38-qsa-v8` from fetched `origin/main`; QSA/indexer/KV/prefill/scheduling direct dependencies and opt-in gfx906 paths, targeted probes and qualification receipts.
- Lab: `benchmark host:~/strata-rd/qwen38-qsa-v8-20261129/`; reuse pinned existing build caches read-only. No changes to deployed source tree or other experiments.
- Control: this goal, `artifacts/qwen38-qsa-prefill-v8-20261129/`, narrow runbook updates and any necessary architecture map.
- User permits substantial implementation and production downtime. No numerical/performance acceptance threshold invented: require repeatable user-visible benefit exceeding paired scatter and no reproducible control regression before promotion.

## Current Checkpoint
- Closed: R1–R4. Exact-long R1 qualified/published/deployed; all implemented CPU/HIP/flow candidates and the post-change equal-QSA split screen resolved.
- Final evidence: clean native A/B/A and genuine profiles; fork main2dcd45be; control92a3fb87; healthy selected V8/auto, expected48362526…d98, auth/401/content42, Compose12e481e0…, sole production GPU owner and retained evidence manifest.
- Next action: none for this contract. Do not repeat the losing split, promote diagnostic ELFs or change production selection as closure work.

## Current State
- Fetched `0FL01/GCNStrata:main = e65bb8ed`; original local `Strata/main` is old and dirty, left untouched. Fresh detached V8 worktree created.
- Qualified baseline: V7 R1 SHA29c7b518…7be1c, context393216/YaRN1.5. Current selected deployment: V8 R1 source`2dcd45be142f533bfa19d47f07c41a97edec056f`, ELF`4836252684cba813665bc51029bdbeec21136e6afbdde89a1e5f9dedaebb8d98`, `releases/gfx906-qsa-long-2dcd45be-20261130/strata`. New JSON06fa44dc… differs only by `STRATA_GFX906_SCORES_LONG=1`; Compose12e481e0…. Source and full rollback in `docs/RUNBOOK.md`.
- Read all four requested goals and `artifacts/qwen38-recon-cold-prefill-20261129/REPORT.md`, drivers, transforms and packed probe. Prior remote RECON directory was cleaned; source/receipts remain local. Existing V6 build cache and V7 generator object exist and match recorded source pins.
- Prior RECON 64K KV overlap is a **diagnostic** −1.27% TTFT observation, not a qualified production patch. Compact MMQ and packed/CPU expert experiments do not justify promotion.
- Unrelated initial control changes: HuggingFace publication goal modified; RECON artifact directory untracked. Preserve both outside V8 commits.
- Cold4K–384K observations, controlled AgentOps8622, full activation/selection capture and extended locality are complete. Correction: initial384K snapshots already existed; only128K/256K needed terminal-filter recapture. T2 canonical reuse64K/384K6.83/6.27%, whole-row22.88/22.88%; overlap alone overstates useful same-chunk reuse.
- Attention shared-LDS2.04–2.14× stock; P11.48–1.56×; P2 improved to1.11–1.13× but still loses; P31.57–1.61×. CTA-order/stream interleave only small unqualified screens. Complete counters confirm lower traffic is insufficient. None promoted.
- CPU membership roundtrip loses; sparse exact CPU refinement was repaired by head-dependent FMA contraction but full publication loses at all3 lengths (384K/128rows5.441ms with16threads vs exact GPU5.168ms). Isolated81µs refinement is not the complete705µs CPU selection-repair cost. No CPU prototype deployed.
- Exact-long clean A/B/A:128K−5.767%,384K−18.811%,256K−13.223%;4–64K neutral.26/26 full fresh IDs, cold hashes/finish/reuse and downstream decode checked. Embedded selection device .text SHA79669969… is identical; only host dispatch changed. Default, explicit thread-off, arithmetic, scratch and batch sizes unchanged.
- Genuine PP4 profiles (`profile-summary.json`): cuts0/10/23/36/48, QSA counts2/3/4/3. GPU2 select77.795→31.323s, attention26.655s, gate/up27.566s; longest phase-window sum192.558s vs other stages186.985/177.621/167.514s. Stage sums include waits, not additive TTFT. Equal-QSA cuts12/24/36 fit startup but changed C02 IDs/finish; no-go, no long performance claim or promotion.
- Native qualification/follow-up guards restored original R1; manual V8 install and final balance-guard restoration passed health/live SHA/auth/401. `vm.compact_unevictable_allowed=0`, locks, weights, context/YaRN, adapt4, penalties and MTP preserved. Rollback is explicit `compose.yaml.before-qsa-long-v8-20261130-020517`, retaining384K.

## R&D Handoff
- Confirmed: exact-long is qualified, published and deployed, not merely a kernel win. All other implemented HIP/CPU/flow candidates remain diagnostic/no-go. Post-change stage2 remains heavier with4 QSA layers, but naive equal-QSA repartitioning fails retained signatures.
- Did not work and why: explicit shared caches lose despite exact outputs; P1/P2 cut complete external traffic without a latency win; P3 packed-V staging loses further. CPU band arithmetic can match, but transfer/ID repair/publication erase the isolated refinement advantage.
- Run next: none; closure evidence passed, and no tested candidate remains awaiting promotion. This is not a proof that future QSA algorithms cannot improve further.
- Check result at: `balance-window.log`, `qual/balance12.jsonl`, `qual/balance12-engine.log`, `balance.exit`; final `stratactl status`, expected48362526…d98, auth/401, no test owners. Main release evidence is already under fork `bench/results/2026-11-29-gfx906-qsa-long/`.

## Material Decisions
- 2026-11-29: keep V7 R1/context384 as production control; only isolated V8 diagnostic changes until replay and E2E gates pass.
- 2026-11-30: qualified/published/manual-deployed exact-long R1; keep all attention/CPU prototypes out. Reprofile exposed QSA count imbalance; test explicit cuts separately rather than bundling an unmeasured placement change.

## Checkpoint History
- 2026-11-29: preflight completed; frozen contract and isolated worktree established. Next: capture real locality.
- 2026-11-29: architecture and donor RECON complete (`ARCHITECTURE.md`). Initial SFTP directory overwrite removed generated lab files; Docker then made an empty missing-ELF bind directory, causing the next link to fail. Removed only that empty directory, rebuilt, switched to per-file transfer, and added preflight file checks. First window failed before model execution and restored production with auth/401 and correct SHA. Subsequent actual capture is running; first locality evidence changes the kernel hypothesis from whole-row overlap to canonical-chunk reuse and explicit occupancy accounting.
- 2026-11-29: complete cold model observations through393152,64K locality and measured CPU page-run iteration changed next probes; long snapshot filter corrected without altering runtime arithmetic. Control checkpoint `7ff57c9` published to `0FL01/llama-mi50-lain:master`. Engine source remains unchanged. Current GPU ownership/restoration must be checked before the next window.
- 2026-11-29: iteration completed/restored R1. Shared/P1/planner no-go, CTA/flow unqualified; exact-long candidate survives replay and preliminary128K/384K E2E. Prepared clean release and A/B/A qualification, P2 dependency-staging and complete counters; correct previous statement that384K snapshots were missing.
- 2026-11-30: clean A/B/A and genuine four-stage profiles passed; P2/P3/full CPU-band and extended locality completed. Fork main2dcd45be and manual V8 deployment with auth/401/expectedSHA. Control70ecd3e published. Next measured bottleneck: equal-QSA split screen under the established guard.
- 2026-11-30: equal-QSA cuts12/24/36 passed startup/warm/C01, then changed C02 output/finish and stopped. Retain V8/auto; close with restoration, retained evidence and control publication, not with a false balanced-speed claim.
- 2026-11-30: final V8 restoration/auth/401/expectedSHA/sole-owner/locks and cleanup verified; all substantive control docs/evidence pushed as92a3fb87. R1–R4 resolved; execution contract closed.

## Completion
- Resolved outcomes: R1–R4 verified. Native cold128K−5.767%,384K−18.811%; short controls/decode neutral.26/26 fresh retained outputs and all cold signatures exact. No page-major/CPU speedup is claimed.
- Primary evidence: `qual/summary.json`, `profile-summary.json`, `extended-locality.json`, `tape-manifest.json`, `counters-complete-summary.json`, `band-rt/`, `balance-summary.json`, `final-{status.txt,api.json,runtime.json}`, `cleanup.json` in the V8 artifact directory.
- Publication/deployment: fork main2dcd45be; substantive control docs/evidence92a3fb87. Qualified ELF48362526…d98 is healthy on benchmark host; explicit same-context V7 rollback in `docs/RUNBOOK.md`.
- Constraint/scope check: only opt-in host scorer dispatch plus measured lab/receipt/docs changes; default/device arithmetic/scratch/decode unchanged. Weights, penalties, MTP, context/YaRN, adapt4, locks, old releases and unrelated HF/RECON work preserved. No lab GPU owner remains.
- Final status: **complete**,2026-11-30. All implemented follow-up hypotheses are resolved; no claim of an ultimate QSA performance limit.
