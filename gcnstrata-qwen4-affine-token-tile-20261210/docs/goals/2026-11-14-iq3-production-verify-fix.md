# Goal: IQ3 production and verify-window defect

Status: done
Source: user: «ставь в прод IQ3_XXS и повторяй тесты нужно найти дефект почему падает и исправить».
Last updated: 2026-11-14

## Objective
Run IQ3_XXS + existing IQ4_NL in production, diagnose the observed pipeline failure and fix its confirmed cause; repeat short and 65536/512 tests without masking the failure.

## Execution Directive
Complete the frozen outcomes using the change envelope and direct evidence. Do not add speculative requirements. Stop after verified completion or a proven external blocker.

## Required Outcomes
- R1: Promote IQ3_XXS + IQ4_NL with rollback and verify health/auth/text/vision.
  - Source: latest user instruction; preserve existing service contracts.
  - Evidence: active config, health, API artifacts, backup compose.
  - Status: verified
  - Evidence: active `unsloth-iq3-xxs-4gpu-f16-iq4-20261114.json`, healthy before diagnostics; `rollout-api-checks.json`, text and vision passed. Q3 backup `compose.before-iq3.yaml` in task directory.
- R2: Find and fix confirmed cause of observed verify-window failure (#267), not merely increase timeout.
  - Source: latest user instruction, bench-20261114T134209Z/smoke-C.stderr.
  - Evidence: causal runtime/source evidence, minimal fix, targeted regression/reproduction.
  - Status: verified
  - Evidence: cause and fix below (section "Root cause and fix"); #267 reproduced on demand on the old binary, absent on the fixed one under the same and harsher triggers.
- R3: Repeat short and65536/512 workload after fix, restore healthy production, report timing/stability limitations.
  - Source: repeat-tests instruction and preceding comparison workload.
  - Evidence: fresh request metrics/errors, GPU/RAS/cleanup, final health.
  - Status: verified
  - Evidence: production `gfx906-k906-645a3c17`: short 762-token requests 61 tok/s under compaction, arena page-out storm, 30 GiB THP hog and a 37 GiB hog over available RAM (1 GB left, swap nearly full) — 0 queue evictions, no errors; 74441-token prompt PP 1226 / TG 62.1, cached repeat identical; auth/text/vision `postfix-api-checks.json` passed; healthy.

## Constraints and Envelope
- benchmark host via remote MCP, radneon; never print secrets; preserve weights and existing dirty worktrees.
- IQ3 weights remain SATA; ngram shared IQ4_NL; no new download, GPU clock/voltage change or unrelated tuning.
- User authorizes production switch and disruptive testing; check idle/holders first. Roll back to Q3 if IQ3 service qualification fails.
- Production config/compose, task-specific diagnostics, and confirmed runtime owner in current binary source may change. No generic infrastructure/dependency or adjacent refactor.
- All long jobs must use durable redirected output independent of SSH (previous MCP output disconnect caused BrokenPipe).

## Evidence and Current Checkpoint
- Starting production Q3+IQ4 healthy, config `unsloth-q3-k-xl-4gpu-f16-iq4-20261114.json`; binary releases/gfx906-k906-02759a20/strata SHAe29f4509378e5b7958ec4cb4f313206605a727938ec507da975f2f4fbdc27332.
- IQ3 short128/512 failed pipelined verify-window5s drain (#267), no hardware monitor faults. Later65536/512 passed twice, PP1253–1256/TG66.20–66.26, identical output. Q2 also watchdog60s and unexplained timing variance; do not assume quant alone causes fault.
- Source `/home/bench/strata-rd/k906-20261114/src` clean at current check. Read-only source diagnosis delegated; parent handles promotion and runtime tests independently.
- Prior evidence `/home/bench/strata/deploy/unsloth-q3-k-xl-20261114/`; new artifacts `/home/bench/strata/deploy/iq3-verify-fix-20261114/`.
- Remote source verified against production BUILD.md and build-a binary SHA before edits. Only diagnostic change in `src/core/verify.cpp` Verifier::done: dump pipeline/handshake/breadcrumb state before/after GPU-wait release on existing20s timeout. No timeout or computation changes; not a defect fix.
- Diagnostic CPU-limited build succeeded. `diagnostic-strata` SHA365f6ee1b8d4296bd583d3cd807d08526864a190ffac82a9cc4fedbe15c6a669; production release remains original SHAe29f…27332.
- Task runner reviewed/static checks passed; transient `iq3-verify-diag-20261114` launched. Sequence original128/512(no trace), up to3 fresh diagnostic128/512 with STRATA_VERIFY_TRACE=1, then diagnostic65536/512. Abort first diagnostic failure; original failure can continue only after cleanup/holder/RAS gate. Durable per-run runner.log; restores actual IQ3 production1800s. Do not modify pinned helpers/binaries while running.
- Next: inspect run artifacts for first reproduced failure, derive cause from pre-release traces, then minimal causal fix and replay. Promotion alone does not close R2/R3.
- First diagnostic series completed `run-20261114T151541Z-64d49878`: original128/512 passed TG15.39; diagnostic128/512 passed TG56.20,70.99,70.49; diagnostic65536/512 passed PP1047.23/TG63.93. All cleanup passed; IQ3 restored healthy. Failure did not reproduce, so no root-cause fix is claimed and diagnostic binary is NOT deployed.
- Telemetry: slow original-short spent most time with GPUs idle (average2–8% busy); faster repeats had22–58% averages. Same48 graph captures completed in each run. This is evidence of waiting/host-side overhead, not proof of a specific race or a quant defect.
- R2 remains unresolved. Follow-up read-only source review targets pipeline completion/handoff lifetime invariants; no speculative tuning, deadline increase or production binary replacement.
- Source review found no reachable premature parity/flag reuse. Production pipeline-windows2 disables STRATA_SPLIT_OVERLAP handoff-wait route. Actual all-resident service publishes PLE flag1 and marks CPU steps complete immediately; pending completion is the GPU graph tail, not unserved CPU expert layers.
- Host-only recorder added to lab source (verify.cpp + verify.hpp), separate STRATA_VERIFY_HOST_TRACE, no GPU breadcrumb nodes or added GPU queries, existing deadlines unchanged. Bounded4096-event ring tracks staging/publication/event-query and per-window max host-poll gap. Built `host-diagnostic-strata`; not deployed. `host-runner.py` executes exactly one128/512 case; compiled and read-only preflight passed.
- Host-only `run-20261114T160236Z-2fd481f1` passed128/512: PP49.16/TG71.23,1368 completed windows across8 verifier instances; maximum tail261.759ms onGPU1, max poll gap9.022ms. No20s timeout captured. Production IQ3 restored healthy; original production binary remains pinned e29f…27332. No automatic diagnostic job remains running.

## Root cause and fix (2026-11-14 evening)
- Cause: on ROCm, `hipHostRegister` (expert arena, 46 GiB) and `hipHostMalloc` (KV host copy, verify flags, conversation snapshots, runtime staging/kernarg buffers in `rw-s /dev/zero` mappings) do NOT pin pages. KFD follows them through MMU notifiers (SVM / userptr). On xnack- gfx906 a single migrated or reclaimed page (kcompactd, kswapd, khugepaged) makes KFD evict every queue of the process on all four GPUs until the range is revalidated (bpftrace on `kgd2kfd_quiesce_mm`, `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`). One 4 KiB arena page moved by kcompactd0 idle = 380 ms of all-GPU stop; under memory pressure revalidation takes seconds to minutes (`amdgpu_amdkfd_restore_userptr_worker` blocked 295 s, kernel hung-task report).
- The original failures line up with memory pressure: `smoke-C` #267 at 16:48:44, journald "Under memory pressure" at 16:48:53 (right after loading the 46 GiB arena through the page cache). The windows are not stuck: the GPUs are stopped, so a window exceeds 20 s and finishes during the release (`finished in 3266 ms`).
- Reproduction on the old binary e29f4509 (production): `process_madvise(MADV_PAGEOUT)` on 4–16 MiB arena slices during a request → TG 60 → 5 tok/s, then `verify: the window never finished ... (#267)` (`repro-before-dense.request.out`). Page-cache pressure alone (dd) caused no evictions.
- Fix (lab k906, `02759a20..645a3c17`, mirrored in fork `Strata/`): mlock + MADV_NOHUGEPAGE on the registered arena (`src/core/pinned.cu`); mlock every `cudaHostAlloc`/`cudaMallocHost` (`include/strata/platform/hip_compat/strata_hip.h`); a thread started before the load mlocks the runtime's `rw-s /dev/zero (deleted)` mappings every 500 ms (`src/platform/memory.cpp`, `generate.cpp`). Host: `vm.compact_unevictable_allowed=0` in `/etc/sysctl.d/90-strata-kfd.conf` (compaction otherwise moves mlocked pages too). A/B: `STRATA_ARENA_LOCK=0`, `STRATA_LOCK_GPU_HOST=0`.
- Intermediate releases d6ceef82 (arena only: survived page-out but failed #267 + 301 s engine hang under a 37 GiB hog via unlocked shmem userptr buffers) and 0021a32f/0f18860a (scan after load only) are superseded. Lab commit 0f18860a recorded two files reverted by mistake; its binary was built from the correct tree; 645a3c17 is the consistent final tree.
- Residual: KFD evictions during the model load (59 s total while loading, before the scan reaches the first buffers) and ~89 ms / 3 events on the first request after a start (capture buffers before the next scan). Neither fails a request.
- Not changed: verifier timeouts, computation, pipeline, clocks/voltages, weights.
- Rollback: binary `deploy/iq3-verify-fix-20261114/compose.before-arenalock.yaml` (02759a20); quant `compose.before-iq3.yaml` (Q3_K_XL). The sysctl is harmless for the old binary.

## Completion
Done: IQ3_XXS + IQ4_NL in production on `releases/gfx906-k906-645a3c17` (SHA d923c791…bce6), cause proven by reproduction, fix verified under the reproducing and harsher triggers, 64K and short workloads, auth/text/vision. Artifacts: `/home/bench/strata/deploy/iq3-verify-fix-20261114/` (`current-state.json`, `kfd-evict-trace-*.log`, `stress-*.log`, `probe64k-kfdlock3.out`).
