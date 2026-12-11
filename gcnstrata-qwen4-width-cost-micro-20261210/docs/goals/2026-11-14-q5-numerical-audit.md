# Goal: Q5_0 numerical correctness on gfx906

Status: complete
Source: user Q5_0 audit specification and «Делай копию плана в цель ... как только прод будет свободен ... down production ... замерам, локализации дефекта и исправлению и коммит пуш в main ветку форка».
Last updated: 2026-11-15

## Objective / execution directive
Establish Q5_0 down correctness for the actual four-gfx906 build, reproduce and minimally fix confirmed implementation error, measure Q3 impact without conflating backend error and model quantization, then commit/push to 0FL01/Strata main. Complete the frozen outcomes using the smallest sufficient changes/evidence; do not expand from speculative findings.

## Required outcomes
- R1: Record running binary/source/toolchain/dispatch and actual GGUF formats. Acceptance: FIX PRESENT/MISSING/UNCERTAIN with semantic and build provenance. Status: verified by RECON below.
- R2: Reproduce numerical behavior on synthetic IQ2_S/Q5_0, IQ3_XXS/Q5_0, IQ4_XS/Q5_0 and Q3 layers0,4,13,16,20,47 plus Q2 layer4. Separate float-reference quantization error from implementation error using identical quantized activation codes. Record L1/L2/max-abs/nonfinite, relevant group/window lengths1,2,3,4,6 and reachable modes. Status: verified (baseline evidence below).
- R3: If reproduced, minimally port aa678f10 arithmetic, add targeted regression/coverage, preserve other paths and validate before/after. No speculative changes to prefill or quantization policy. Status: verified (candidate numerical checks below; CUDA/SYCL not run).
- R4: If reproduced, measure identical-input down output and teacher-forced Q3 logits baseline/candidate, mean/p99 KL(P_baseline || P_candidate), top1 agreement; distinguish free-generation first divergence. Status: verified (635 fixed prefixes, full vocabulary; limits below).
- R5: Controlled Q3 65536/512 performance baseline/candidate with same PLE/KV/MTP/sampling/seed/cache/placement, requested1300MHz (superseded by user-approved1350), PP/TG/MTP acceptance. V8/Three.js practical checks if feasible, sufficient output budget and retained code/browser assertions; not evidence replacing numerical parity. Status: verified for performance; optional browser series not performed (limits recorded).
- R6: Publish evidence/limitations and minimal fix to fork main; preserve production contract and report final runtime state. Status: verified: c723df72f54b21d54db073710981163a435d1573 pushed to 0FL01/Strata main; remote ref confirmed, local fork clean. Original production restored, not candidate.

## Constraints / envelope
- Wait using sleep until current inference finishes; check slots/queue/GPU holders before explicitly authorized production stop. No overlapping GPU tests with production or other workloads.
- Production config/binary must not be silently replaced. Stop allowed; restore original Q2 service only after tests release GPUs. No IQ3 fallback.
- Never expose .env, API secrets or Docker env; no modifications/deletions to model weights.
- Separate audit source/build directories with same pinned image, CMake flags and llama.cpp. No production kernel edits, timeout changes, routing/MTP changes or unrelated optimization.
- Expected edits: src/kernels/cuda/iq_kernels.cu, nearest native_expert_parity/native_grouped_parity tests, minimal numerical oracle and existing dump-logit/benchmark evidence scripts where necessary. SYCL counterpart only as explicit parity of the upstream fix; do not claim unrun backend builds.
- A failing test or source difference alone does not establish model-quality impact. 0.018 belongs only to the upstream whole-expert GPU/float test, not universal CPU/GPU parity.
- No new browser/service/framework dependency without approval. Fixed GPU clock changes only if necessary for requested benchmark and safe existing mechanism is verified.

## Frozen plan (copy of RECON proposal)
### A. Isolated baseline, reproduction and minimal candidate
1. Freeze source, toolchain, config and binary hashes; build native_expert_parity, native_grouped_parity and native_expert_bench in separate audit directories using pinned image and llama.cpp.
2. Run `native_expert_parity --synthetic iq2_s/q5_0 iq3_xxs/q5_0 iq4_xs/q5_0`; run Q3 first-shard parity with layer args `0 4 13 16 20 47`; Q2 first-shard parity with layer4. Preserve seeds and outputs.
3. Extend existing tests only to close specified measurement gaps: L1/L2/max-abs/NaN/Inf; grouped Q5_0 (currently omitted); lengths1,2,3,4,6. Distinguish verifier-window size from group entry count. Use identical quantized blocks and nonzero-mean SwiGLU-like activations for independent dot oracle.
4. If mismatch confirmed, port `sumu` from quantized codes and `d5*d8*(sumi-16*sumu)` into vec_dot_q5_0_q8_1, tighten applicable Q5_0 parity limit, rerun matched cases. Do not modify prefill automatically.
### B. Q3 causal impact
1. Same Q3 GGUF, identical down inputs/token IDs, then fixed-text teacher forcing for both binaries.
2. Use full logits for KL(P_baseline||P_candidate), mean/p99 and top1. Existing quant_quality.py only has approximate top64 KL and cannot stand in for full KL.
3. Identify first divergence and internal values. Treat free generation separately after contexts diverge.
### C. Performance / practical checks
1. Q3 64K/512 A-B-B-A with counts checked; constant PLE/KV/MTP/caches/sampling/seed/placement and1300MHz. Record PP/TG/acceptance; prior Q2-vs-Q3 figures are not this comparison.
2. Browser-checked V8/Three.js series only if existing facilities suffice; retain generated source and functional assertions, enough output tokens. Do not interpret appearance as numerical proof.
3. Report supported conclusions, unmeasured limits, minimal diff; commit/push main. Production deployment is not automatic.

## RECON evidence
- Local main d3a7502d1b871ae55de0fec8fed8baf7a8c6a0e4. Production lab645a3c17 + three-line verify heartbeat; source iq_kernels.cu SHA158bdf785bfd9107186edc7d7095bcfd56d30e51130f79fb3f0a6fac6d71e58a matches local.
- Running /proc/505893/exe, release and build-a binary SHA d398fe48e8219336e4c169e1d1e35b3dd4cd6db404e1250cc34c1aa9505a8c33. Release gfx906-k906-capture-heartbeat-20261114. HIP7.14.60850, clang23 patched; image sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646. llama.cpp3cf03257f219afbe7334045ff7c6a06ac68c627d, clean.
- Build Release O3 gfx906, STRATA_HIP_GFX906/ORCA_Q4KS_MMQ/MMQ_KQUANTS/HC_BF16_CLONE/HC_BF16_N4/HC_F16_EXACT enabled. build.make compiles iq_kernels.cu as HIP and links strata_kernels into production.
- FIX MISSING in source: old ds.y/original-float-sum expression remains. Upstream aa678f10 patch read over HTTPS; Git ancestry unavailable locally (object missing, exit128, not proof of absence).
- Runtime Q2 config EXP_MODE16, FP16, pipeline2, context262144, KVint8, MTPmaxT2/spec6, shared IQ4_NL; logs100% VRAM resident experts. Q5_0 down bypasses mode16 special down kernels and reaches launch_down<6>/row_dot<6>. CPU path separate.
- Q3 headers confirm Q5 down layers0,1,2,3,4,5,6,13,16,19,20,22,24,25,26,27,37,39,40,47. Selected GU:0 IQ2_S;4,13,20 IQ3_XXS;16,47 IQ4_XS. Q2 has only layer4 IQ2_S/Q5_0. Shapes GU[2560,640,512], down[640,2560,512]. Q3 on SATA, Q2 NVMe; layer47 shard3, other selected layers shard2.
- Existing expert parity uses expert7/T3 and L1<0.03; CPU/GPU activation quantization differs. Grouped parity omits Q5_0. Expert bench reads one shard (cannot pass all selected layers against shard1). Prefill fused IQ excludes Q5_0; MMQ supports Q5_0 with current build, actual prompt dispatch requires separate verification.

## Current checkpoint
- Idle watcher job1794690298638-93 sleeps30s while in_flight>0, requires two idle/GPU0 samples5s apart, then compose down. Log `/home/bench/strata-rd/q5-audit-20261114/artifacts/idle-stop.log`.
- Isolated CPU-only baseline build job1794690600599-103; root `/home/bench/strata-rd/q5-audit-20261114`, snapshot src645a3c17+heartbeat. No GPU test before down.
- Local test extensions prepared (no arithmetic change): expert --tokens/--q5_0-dot signed-code oracle and metrics; grouped --q5_0 coverage. Harness exports/q5-audit-20261114/audit.py prepared for conditional impact/perf phase.
- User explicitly selected **1350MHz existing profile** for performance A/B after learning1300MHz historical profile also changes voltage. This supersedes1300MHz acceptance above; no clock/voltage modifications.
- Next: finish baseline build, incorporate test-only instrumentation, run baseline oracle and real layers once idle; choose smallest arithmetic fix from measured evidence.

## Checkpoints
- 2026-11-15 01:01:33 host time: after ~57min sleep polling, two samples in_flight0/GPU0; compose down completed and no /dev/kfd holders remained. No inference interrupted.
- Clean baseline rebuild SHA matches running production exactly: d398fe48e8219336e4c169e1d1e35b3dd4cd6db404e1250cc34c1aa9505a8c33. Tests rebuilt with instrumentation only.
- Baseline numerical run: `artifacts/baseline-parity/` (synthetic/dot/grouped); real tests initially abort134 because absolute shared-engram symlink mount omitted. Corrected container mount, reran only real tests into `artifacts/baseline-real/`, job1794694464053-117 completed.
- Confirmed GPU defect: crafted zero signed-weight row outputs -0.2734375, oracle0; exactly old ds.y result. T1 relativeL1 .332304771, relativeL2 .311926567, maxabs1.3671875, no NaN/Inf. Reproduces all four GPUs; all tested token counts1,2,3,4,6.
- Real Q3 T3 same-hq implementation relL1 by layer:0 .02308525;4 .02312960;13 .02130969;16 .01912295;20 .02024451;47 .01703645. Whole-expert GPU/float about .0206-.0251; CPU/float .0127-.0148. Default old .03 gate alone falsely calls these okay. Q2 layer4 also fails same-hq oracle. Grouped mode0/2/7/16 v1/v2 equality passes (both share old defect).
- Minimal candidate arithmetic copied from aa678f10; GPU Q5 whole-expert threshold .018. Separate candidate-src and candidate build; build job1794694549809-119. No production binary/config replacement.
- Candidate HIP build passed; SHA fbc52b5228c32709e86b009fe690db5c3edd9f83f0d2433fdc72fffc87f775b2. Candidate parity job1794694752190-122: all27 invocations exit0, logs `artifacts/candidate-parity/`. Identical blocks oracle error for real Q3 T3 about6e-8, maxabs<=3.73e-8; GPU/float .0109-.0126, CPU unchanged. Crafted zero row exactly0; all four GPU dot checks pass; no nonfinite. Grouped modes0/2/7/16 pass. Independent final code review: no blockers.
- Raw numeric logs copied locally to exports/q5-audit-20261114/{baseline-parity,baseline-real,candidate-parity}. Production remains down.
- R4 current: job1794694991862-124, quality --tokens128 (635 scored positions across5 frozen segments, full248320-vocab logits), matched Q3 baseline/candidate. Root artifacts/quality-prefix128, log artifacts/quality-run.log. Existing STRATA_DUMP_FIRST_LOGITS, no extra runtime instrumentation. O(N²) prefixes; not entire1000-token corpus and not BF16 comparison.
- R4 blocker discovered: job1794694991862-124 failed because existing full-logit hook is only in serial decode, not configured pipeline2; request itself completed. Minimal envelope expansion: identical **audit-only** pipeline first-logit hook in diagnostic/{src,candidate-src}/src/program/generate.cpp, after final-stage pl_finish, before commit/parity reuse, asserting GEN1/T1/prompt-end. No shipped runtime change. Patch exports/q5-audit-20261114/pipeline-first-logits.patch SHA e24296c5af95b1e1241fbc94399be4c3a5b1b2f13d452d74cb27b14ed84bed46. Separate diagnostic build copies prepared/applied; defer compilation until performance ends to avoid contention.
- R5 running job1794695758127-127, artifacts/perf-abba (fresh A1,B1,B2,A2) and perf-run.log. Original uninstrumented baseline/candidate binaries immutable. A1 DONE512/65536 PPms56927.6/TGms8975.2, MTP208/270. Diagnostic-copy I/O occurred during A1 startup; no compilation during performance. Load timings excluded; inspect request timing before claiming clean performance.
- Harness cleanup waits up to30s for sampled GPU utilization to settle after its own container exits, preserves original failure if cleanup also fails. No production auto-start.
- R5 initial ABBA job finished successfully. A1 PP1151.2166/TG57.0461 accept208/270; B1 PP1155.4444/TG65.9310 accept238/263; B2 PP1146.5039/TG67.2507 accept238/263; A2 PP1152.5448/TG55.8123 accept208/270. Per-variant outputs identical, cross-variant first difference zero-based35 (1396 vs1017). A1 diagnostic-copy I/O overlaps start of request (~14s by job/manifest timestamps), so exclude A1 from clean performance claim; consider one additional isolated baseline A3, not whole new campaign. Copies/compilation absent during B1/B2/A2.
- Diagnostic baseline/candidate builds passed job1794697755228-135. Actual R4 retry job1794697901400-137, artifact root quality-pipeline128, full635 positions, same pipeline2. Instrumented builds separate under diagnostic/; performance binaries remain untouched. Numerical and performance raw artifacts copied locally into exports/q5-audit-20261114.
- R4 retry completed. Full-vocabulary KL(Pbaseline||Pcandidate): mean .02137260673909726, p99 .15959979139361333, top1 agreement .9307086614173228. First numeric difference index0; first top1 difference code prefix30 (baseline318 vs candidate31950), corresponding logits in quality-summary.json. This is backend impact, not BF16/model quality. All635 prefixes completed per variant; full raw rows retained remote (about1.2GiB total).
- R5 cleanup evidence: extra isolated baseline A3 job1794699818517-141 replaces contaminated A1 for summary. No compilation/copy during A3. Freeze all settings and clock tables against original identity.
- Browser/V8 task series not run: no pre-existing fixed tasks/browser harness available; do not add dependency/service or claim subjective quality benefit. CUDA/SYCL not built. Prefill arithmetic untouched and not claimed covered by the same-block decode oracle.
- A3 completed clean: PP1153.73985/TG55.45026, MTP208/270. Clean B1,B2,A2,A3 summary excludes A1: baseline mean PP1153.14230/TG55.63130 vs candidate PP1150.97419/TG66.59084; TG+19.7003%, PP-.1880%, acceptance77.0370% ->90.4943%. Not isolated kernel speed because output IDs and MTP work differ; no PP gain claimed. Clean sequence is BBAA, not ABBA; order/OS-cache drift remains a limit.
- All audit containers stopped. Original unmodified Q2 production restored job1794700405556-143: loaded=true, auth=true, container healthy, binary still d398fe48...a8c33. No Q5 candidate promoted.
- Final report/evidence prepared in Strata/bench/results/2026-11-15-q5-gfx906/: numerical metrics/log hashes, full-vocab per-position KL summary, performance/settings, task runners and audit-only diagnostic patch. Source hashes match tested candidate. Next: diff closure and authorized fork-main commit/push.

## Completion
- Confirmed source/GPU implementation defect; corrected candidate passes all27 numerical invocations. Same-input expert error removed; Q3 full-vocabulary logits change measured over635 fixed prefixes. Matched64K512 performance recorded with contaminated A1 excluded and extra clean A3.
- Published code, tests, commands and bounded results: fork main c723df72f54b21d54db073710981163a435d1573, bench/results/2026-11-15-q5-gfx906/. Final code hashes matched the tested candidate; git diff --check, artifact JSON and runner syntax passed. Source reviewer found no blockers.
- Production: original Q2_K_XL + IQ4_NL FP16 restored healthy/loaded, original d398fe48...a8c33 binary, auth enabled. Candidate not deployed; no audit GPU container remains. No weights, hardware clocks, production config, timeout or prefill arithmetic modified.
- Limits remain explicit in report: CUDA/SYCL untested, no browser-quality series or BF16 comparison, no full256K/logit audit, no per-layer trace of exact first free-generation divergence. Clean perf order BBAA rather than ABBA; quality change is not a task-quality score.
- Goal kept in control repo; only Strata fork main was committed/pushed as requested. Work complete; no further tuning or cleanup scope opened.

## Follow-up: production deployment, 2026-11-15
- User explicitly requested immediate production deployment after publication. Two idle checks confirmed zero in-flight requests and zero GPU utilization; no test containers/jobs were running. After stopping the old service, KFD had no remaining process holders.
- Promoted the **uninstrumented, already-qualified** candidate, SHA-256 `fbc52b5228c32709e86b009fe690db5c3edd9f83f0d2433fdc72fffc87f775b2`, to `/home/bench/strata/releases/gfx906-q5-fix-c723df72-20261115/strata`. `BUILD.md` records provenance and the published fix `c723df72f54b21d54db073710981163a435d1573`.
- The only production compose change is the binary mount. Q2_K_XL + IQ4_NL, FP16, INT8 KV, MTP, pipeline2, 262144 context, image and authentication remain unchanged. Configuration SHA-256 stays `24474ea539778d1da95adb02fe70528d024674a1e1570fb8e9ab7a63e1ccc3a4`; `vm.compact_unevictable_allowed=0` confirmed. No weights, clocks or production source files changed.
- Verified `loaded=true`, container `healthy`, restart count0, unauthenticated API rejected with401. Authenticated text smoke:27 prompt/51 completion tokens, `finish_reason=stop`; `/proc/<engine>/exe` SHA-256 matches the promoted candidate. No watchdog/HIP/crash markers in startup/request logs. No new performance benchmark or vision test was run for this binary-only deployment.
- Deployment/verification evidence: `/home/bench/strata/deploy/q5-fix-20261115/{deploy.log,health.json,smoke-response.json,verification.json,final-status.json}`. Rollback compose: `compose.before.yaml` in the same directory; previous `d398fe48...a8c33` release retained. **The Q5 fix is now deployed in production**, superseding the audit's earlier no-deployment state.
