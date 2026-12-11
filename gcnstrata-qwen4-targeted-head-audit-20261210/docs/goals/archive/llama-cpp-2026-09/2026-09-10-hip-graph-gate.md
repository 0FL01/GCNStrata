# Goal: HIP graph diagnostic gate before dummy-MMVQ work

Status: complete
Source: user-supplied analysis C.2 diagnostic gateway, A.5 and F; user permits downtime and iterative hypothesis tests.
Last updated: 2026-09-10

## Objective / execution directive
Resolve whether graph update overhead is a demonstrated next bottleneck on this runtime, using same-workload graphs on/off and a bounded HIP API trace. Do not patch dummy execution or upgrade HIP without this evidence. Complete the frozen outcomes and stop at the measured gate decision; no claim of isolated kernel acceleration from end-to-end timing.

## Context
- Admission atom `2026-09-10-moe-admission.md`: frequency reduces uploads65% but paired TG improves only2.69–3.27%; PP regression persists. This motivates a separate execution-overhead test, NOT changing the policy A/B graph mid-experiment.
- Same tested candidate image12861e50398fe68a000377e63e5dda264b58a3cb00b922c8888e269a4726c347, ranked LRU112/inserts2. Common graph key is already shape-aware; HIP update already re-instantiates on kernel-function changes and self-disables unstable graph entries. These are not new candidate fixes.
- `ggml/src/ggml-cuda/common.cuh:1426` confirms presence-based `GGML_CUDA_DISABLE_GRAPHS`; unset means on, even value0 means off. HIP7.14.60850-0000000. Pinned image contains `rocprofv3` supporting bounded attach, HIP API and kernel traces.

## Required outcomes
- R1: controlled diagnostic graphs on/off.
  - Source: C.2 gateway.
  - Acceptance: same ranked policy/image, weights, workload,112/2 and frozen runtime flags; repeated requests, cold/warm distinguished, token streams checked. Record decision without attributing all overhead to one API.
  - Primary evidence: existing ranked-on blocks plus separate graph-off blocks using identical harness and summaries.
   - Status: verified
   - Evidence: `graphs-off-1/2-*`, closing `ranked-3-*`, `comparison-summary.json`, `experiment-decision.json`; `final-analysis.py` asserts all four output token arrays/text AND routing/upload/cohort counters identical across graph modes and repeats. Off warm TG medians17.832/17.687 versus bracketing on17.301/17.375t/s (+2.85%/+2.01%). PP68.756/68.972s unchanged. Full warm wall medians29.733/31.863s versus on30.634/30.609s are not a consistent win; retained short-PP spike3819.505ms is not discarded.
- R2: measure HIP API cost rather than infer it from scheduler wait.
  - Source: C.2/F.
  - Acceptance: bounded trace of actual decode, graph update/capture/replay and synchronization/H2D API durations/counts recorded. Profiled request excluded from uninstrumented performance series. Aggregate overlapping durations are not additive critical-path latency.
  - Primary evidence: rocprofv3 trace and grouped report with request response; per-cache-step denominators remain in the separate unprofiled admission series.
  - Status: verified
  - Evidence: `profile-hip/ranked_hip_api_trace.csv`, `ranked_hip_api_stats.csv`, `trace-request.json`, `graph-api-summary.json`:45s bounded attach enclosing one512-token request (36.103s profiled wall). hipGraphExecUpdate562 calls,201.898ms total; all graph/capture APIs599.227ms. Update duration is at most0.56% of this request wall, not a dominant explanation. hipStreamSynchronize99779 calls/18.644s and memcpy API durations include waits/overlap; not standalone compute or additive latency. No kernel time/copy-byte claim from API-only trace.
- R3: restore and verify resident production reference; document next justified boundary.
  - Source: supplied recommendation and repository rollback rules.
  - Acceptance: exact current NVMe resident backups restored, healthy loaded idle service; graph/dummy hypotheses explicitly supported/rejected/inconclusive. No runtime upgrade or unqualified adoption.
  - Primary evidence: shared final restoration artifacts with admission goal and gate summary.
   - Status: verified
   - Evidence: `final-state.json` and `resident-final-*`: exact resident NVMe configs/image restored, no profiler/graph-disable/cache diagnostic env, current loaded/healthOK/idle131072 slot and GPUs0%. Final resident PP61.647s, four output arrays/text equal original control. Source hashes/clean branches and preserved master/dflash checked. Decision and justified next evidence boundary recorded below; no runtime upgrade or unqualified flag retained.

## Constraints / envelope
- Authoritative runtime `/home/bench/llama/{docker-compose.yml,models.ini}`, read immediately before patch. Explicit idle/GPU checks before disruptive actions; approved downtime, never an active request.
- Preserve DIO, NVMe read-only model bind, layer split, ctx131072, b/ub1024, threads16/16, target/draft q4_0 and MTP2 ROCm1. Same existing synthetic code and11931-token PP inputs. No new unrelated performance workload.
- No source changes for this gate. Only diagnostic graph env toggle, bounded profiler attachment and nonsecret artifacts/scripts under `/home/bench/llama-backups/20260910-moe-admission`. Do not expose `.env` or profile payload/memory contents. No graph-off change mixed into frequency-vs-ranked conclusions.
- Dummy-aware MMVQ, PP placement/staging, radix integration and exact sparse QSA remain separate implementation atoms; this gate does not declare them qualified.

## Current checkpoint
- Closed R1–R3. Final resident restoration verified jointly with admission atom. No active profiler or experiment jobs, no further graph tests/source changes; stop.

## Hypothesis ledger
- H2 rejected for this measured decode: graph update is201.9ms out of36.1s profiled wall. This does not test asymptotic behavior on other shapes or long contexts, but does not justify a blind HIP runtime upgrade for current short TG.
- H2b supported narrowly: graphs-off has a small repeatable TG-phase advantage on identical outputs/routes, but no consistent whole-request wall advantage or PP recovery. Do not attribute this to hipGraphExecUpdate alone or adopt the flag globally. Dummy-kernel cost remains unmeasured; next justified implementation boundary needs isolated real/dummy FFN timings or actual PP placement/transfer evidence, not another speculative runtime patch.

## Checkpoint history
- Attach attempt1 failed before measured request: target lacked `rocp-bg-attach`; installed tool explicitly requires `ROCP_TOOL_ATTACH=1` at process start. Saved `rocprof-attach-no-support.log`.
- After idle recreation with the diagnostic env, attempt2 failed with PTRACE_SEIZE EPERM. Saved `rocprof-attach-no-ptrace.log`. No timing sample from either failure enters A/B.
- A bounded privileged **profiler exec only** supplied ptrace capability (no persistent container security or server-capability change). Attach/detach succeeded,45s trace copied before container recreation. Profiling env subsequently removed for uninstrumented graph-off tests. Source/runtime libraries unchanged.
- Trace aggregates all API calls across its45s window, so quoted graph cost is a conservative bound, not exact critical-path attribution. Cache-step boundaries were not captured in this trace; no invented per-step API costs. A/B logs independently contain exact cache-step/output counters.
- First unprofiled graph-off block: warm17.831801/16.693423/18.441423t/s, all512tokens; PP68.755640s. All four cold/warm output token arrays and text exactly match ranked graph-on. This suggests a small broader graph-path effect, not graph-update dominance; second off block and a closing on control remain necessary to check drift.

## Completion
- R1–R3 verified. Three on blocks, two off blocks, identical outputs/routes/uploads, one separately bounded API trace, and exact resident restoration provide the measured gate decision.
- `hipGraphExecUpdate` dominance rejected for the measured short decode. Broader graph-path TG overhead is small and supported; consistent full-request acceleration and dummy-kernel cost remain unproven. No HIP upgrade, dummy patch or production graph toggle adopted.
- Evidence: `comparison-summary.json`, `experiment-decision.json`, `graph-api-summary.json`, raw CSV/API stats, profile attempt logs, `final-state.json` and runtime logs under `/home/bench/llama-backups/20260910-moe-admission`.
- Constraints/closure: no source changes for this gate; profiler capability applied only to a bounded diagnostic exec and the profiled container was recreated. All temporary env removed, exact original nonsecret configs/image active, NVMe/DIO/context/MTP/KV preserved. No failed gate or created blocker remains.
- Final status: complete. Independent dummy-MMVQ/radix/PP/sparse-QSA implementations are not claimed complete or qualified.
