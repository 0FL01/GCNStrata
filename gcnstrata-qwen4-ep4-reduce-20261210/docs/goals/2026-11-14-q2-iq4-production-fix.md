# Goal: restore Q2_K_XL + IQ4_NL production

Status: complete
Source: user: «Переходи к фиксу ... коммиты и дифф гляди ... нужно исправить дефекты и починить работу».
Last updated: 2026-11-14

## Objective
Make the requested Q2_K_XL + shared IQ4_NL, FP16, four-GPU production service work without masking its observed first-request failure.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Required Outcomes
- R1: Diagnose the reachable Q2 first-request failure, including review of previous agent's relevant commits/diffs; fix its confirmed cause.
  - Acceptance: causal evidence and minimal correction, targeted regression check.
  - Primary evidence: source diff, runtime traces and reproduction.
  - Status: verified
  - Evidence: timestamped completed captures before watchdog; independent source/history review; three-line verify.cpp fix; host regression passes and fails with heartbeat removed.
- R2: Leave working Q2_K_XL + IQ4_NL FP16 production.
  - Acceptance: loaded model identity, authenticated text and vision succeed, auth remains enforced.
  - Primary evidence: production smoke artifacts and final health.
  - Status: verified
  - Evidence: final-check.log reports FINAL_DEPLOY_PASSED; auth/text/vision passed; final health loaded=true and container healthy.

## Constraints and Change Envelope
- Downtime and disruptive deployment explicitly authorized. No automatic or manual fallback to IQ3; keep Q2 as target.
- Never print credentials or Docker environment. Preserve model weights and preexisting dirty trees.
- Change only confirmed runtime owner, necessary deployment config and task-specific evidence/tests. No speculative tuning or timeout increase.
- Production `/home/bench/strata`; lab `/home/bench/strata-rd/k906-20261114/src`; local fork `Strata/`.
- No unrelated branch integrations, benchmark campaigns or hardware tuning.

## Current State / Checkpoint
- Config `unsloth-q2-k-xl-4gpu-f16-iq4-20261114.json`; active binary `releases/gfx906-k906-capture-heartbeat-20261114/strata`, base lab 645a3c17 / main equivalent 2810bd1d plus three-line capture heartbeat fix.
- Two requests failed HTTP503 / engine exit -6, watchdog60s at decode -1 during graph capture; API remains alive but loaded=false. No observed OOM/GPU reset; memlock unlimited and vm.compact_unevictable_allowed=0.
- Evidence `/home/bench/strata/deploy/q2-iq4-rollout-20261114/direct-first-start.log`, `direct-final.log`, `direct-retry.log`.
- Old rollback controller terminated. No unattended request test remains running.
- Confirmed: timestamped logs show successful new N-token graph captures continuously from 20:01:56Z through 20:02:53Z, then watchdog abort at 20:02:57Z. `Verifier::capture` / `capture_all` / `pl_prepare` had no heartbeat for serial graph preparation. Pipeline2 on four GPUs reaches this path; every upload/sync in this sequence reported success.
- Independent source reviews agree on missing capture progress. Previous pinning commits' accidental intermediate rollback is restored in 645a3c17; no proven scanner regression. Unused pinning fallback gaps are outside this fix.
- Final minimal edit: beat only after successful upload+sync, never on cached-hit or from background thread. Existing deadlines/error behavior unchanged. Removed an initially added diagnostic label after review because it could remain stale after capture.
- HIP final build job 1794694838672-73 passed. Final deployment/smoke job 1794694886315-81 passed, without rollback. `final-runtime.log` records FP16 on all four GPUs and text51/vision64 completion tokens, finish=stop. These short smoke rates are not a model benchmark.

## Completion
- R1/R2 verified. Source `src/core/verify.cpp` SHA256 b6fd5192555e84dce68c24ee1905ff227eb610e68f155b9e2ed9669bb372c778 (remote; compare local at closure).
- Active binary SHA256 d398fe48e8219336e4c169e1d1e35b3dd4cd6db404e1250cc34c1aa9505a8c33. BUILD.md and capture-heartbeat.patch preserve build provenance.
- `python3 tests/test_verify_capture_progress.py`: passes against extracted production method; success/cached/error heartbeat behavior tested. Removing heartbeat reproduces assertion failure.
- Final smoke verifies auth enforcement, model identity, context262144, text and vision. No computation, pinning, deadlines, model weights or unrelated engine code changed.
- Limits: CUDA/SYCL builds not run; no long-context or memory-pressure qualification in this task. Slow graph-capture timing variability itself was not diagnosed or claimed fixed.
- No new commits/push performed in this task; source changes retained in local Strata and remote lab, plus remote release patch. No unattended workload/rollback controller remains.
