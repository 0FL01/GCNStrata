# Goal: frequency-gated admission — measured decision on gfx906

Status: complete
Source: user 2026-09-10: «Создавай GOAL атомизированый с контекстом, далее итеративно проверяй гипотезы, downtime прод инстанса допустим, документировать всё и без шума»; supplied analysis C.1, F and engineering recommendation.
Last updated: 2026-09-10

## Objective / execution directive
Complete the next atomic experiment: compare ranked LRU112/inserts2 against frequency-gated admission without changing the execution graph. Deliver a measured adopt/reject decision, verified source/tests and a healthy service with rollback preserved. A negative result is evidence, not permission to claim acceleration. Work observation → falsifiable hypothesis → minimal change → verification; keep significant evidence here and raw nonsecret artifacts on benchmark host.

## Context and interpretation
- Previous experiment: `2026-09-10-qwen38-next-lru.md`, completed with resident15 retained. Source `5f2a436b38f6d1e69636b596b27459d9602c7074`, worktree `/home/bench/src/mx-llama.cpp-qwen38-next-lru`, branch `feat/qwen38-next-lru`. Canonical master `b1354b8d83c88fefc4f9bf2a8b9bb56e38c2be7d`.
- Prior warm laboratory medians: all-host 14.2611, ranked/overlap LRU112 17.1874, resident15 16.7440 tok/s. Not a production comparison or statistical proof. Prior 11931-token PP: resident60.974s, LRU68.146s, single observations.
- Existing cache: synchronized post-decode updates, owning backends, queued three-tensor uploads then remap, ranked recency, dummy slot, GPU-hit/CPU-miss graph. Do not reimplement those as new improvements.
- NVMe migration complete; preserve `/home/bench/models-nvme:/models:ro`. Old LRU backup Compose has SATA paths and must NOT be blindly restored.
- Supplied research is hypothesis input, not verified local profiling. Start with the explicitly recommended admission experiment. Independent graph/dummy, radix runtime qualification, PP placement/staging and sparse QSA are sequenced follow-ups, not silently bundled into this policy A/B. They require their own atomic contracts and evidence; no claim they are completed here.

## Frozen contract
- R1 — establish current runtime/source, exact nonsecret rollback and reusable workload.
  - Source: user context; C controlled comparison; repository rules.
  - Acceptance: pinned image/config and source recorded, idle window checked before disruption; existing workload reused.
  - Primary evidence: remote baseline manifest/config snapshots, existing request.json.
   - Status: verified
   - Evidence: `/home/bench/llama-backups/20260910-moe-admission/{baseline.sha256,docker-compose.resident.yml,models.resident.ini,resident-image.txt,source-base.txt,request.json,request-prefill.json}`. Current resident image3e34ccf37b2b; exact existing PP request extracted from prior response artifact, not invented. HIP7.14.60850-0000000.
- R2 — implement/test frequency-gated admission and useful-admission observations without changing graph or upload ordering.
  - Source: C.1.
  - Acceptance: bounded decaying counters cover nonresident experts, candidate must beat victim; ranked recency tie-break, slots112/inserts≤2 unchanged; quant/batch1–3 tests pass on both gfx906. Observe admissions, unused evictions, time-to-first-hit and bytes; committed tokens taken from response, not speculative route counts.
  - Primary evidence: source diff and both-device test logs.
   - Status: verified
   - Evidence: `test-ROCm0.log`, `test-ROCm1.log` pass both policies, F32/IQ3_XXS/IQ3_S/Q8_0, batches1–3, strided IDs, dummy slots, NMSE, no-new-observations, decay bounds, phase adaptation and cohort conservation. Candidate image12861e50398fe68a000377e63e5dda264b58a3cb00b922c8888e269a4726c347; builder2a27cc7f25ed; tests7b5ffdf64f88. Exact tested source committed/pushed as `ef9c2a110effad9be7e002b859ea4de774798c94` on `origin/feat/qwen38-next-lru`, not master. `tested-source.sha256` and `admission.patch` retain build association.
- R3 — controlled policy A/B and explicit timing decision.
  - Source: C.1/F.
  - Acceptance: same supplied synthetic request, cold/warm separated, repeated paired blocks; uploads/hit/update and request time compared. Target evidence for a promising policy: uploads −25%, hit loss≤2pp, TG +5%; these are decision thresholds, not guaranteed outcomes. PP on the existing11931-token input checks request economics. No production speed claim from synthetic code only. If the candidate fails, diagnose observed cause and test a materially different in-scope policy when evidence supports it.
  - Primary evidence: raw responses/logs and derived summary with limitations.
   - Status: verified
   - Evidence: A/B/B/A completed (`ranked-1`, `frequency-1`, `frequency-2`, `ranked-2`), four requests and same PP per block, `comparison-summary.json`. Warm block medians A17.103/17.301, B17.662/17.766 tok/s: paired gains3.27%/2.69%, below proposed5% gate. Uploads −65.01%, hits +2.428pp; traffic hypothesis supported but adoption rejected (small TG effect, different output streams, unchanged~68.8s PP versus resident61.6s). No statistical/production acceleration claim. Next justified experiment is separately frozen HIP graph gate, not another arbitrary admission threshold.
- R4 — end in verified service, preserve rollback, publish tested source.
  - Source: repository workflow and supplied production qualification gaps.
  - Acceptance: retain resident15 unless policy wins and all required production qualification passes. Experimental source may remain isolated; no model/secret/protected branch changes. Final config syntax, model loaded, idle131072 slot and health checked.
  - Primary evidence: final runtime/config equality and source diff/tests; source publication under repository instructions.
   - Status: verified
   - Evidence: `final-state.json`, `final-resident.log`, `resident-final-*`: exact NVMe resident Compose/preset restored; original image3e34ccf37b2b, healthOK/current loaded, idle131072 slot, both GPUs0%, target/draft q4_0 and MTP ROCm1 verified. All four final output arrays/text equal initial resident control; PP61.647s versus initial61.621s. Source checksums match tested files, experimental branch clean/synchronized, master/protected dflash unchanged. Diagnostic env removed. Final available RAM55.29GB; swap278.6MB remains, with zero swap-in/out pages over the final2s sample (not a zero-swap claim).

## Constraints / change envelope
- Runtime/llama/Docker only benchmark host via MCP, no nested SSH. User permits production downtime; verify slot/GPU idle first, never interrupt an active request.
- DIO, layer split, same weights, target ctx131072, one slot, b/ub1024, threads16/16, MTP2 ROCm1, target/draft KV q4_0. Same112 slots and2 inserts. No ROCm upgrade, new dependency, model edits or secret output.
- Expected source: `src/llama-moecache.{cpp,h}`, nearest cache test; policy selector diagnostic environment or existing parameter plumbing only if needed for same-binary A/B. Preserve public defaults and barriers. No acceptance-aware interface change in this atom.
- Baseline host counters only record per-call expert presence: existing observations retain latest ranked timestamps, not full multiplicities or accepted-prefix identity. Explicitly label this approximation; do not claim token frequency.
- Artifacts: new nonsecret directory under `/home/bench/llama-backups`; builds/tests use canonical worktree. Do not overwrite old evidence or `.env`.

## Current checkpoint
- Closed R1–R4. Policy experiment and shared final restoration verified. No pending build, profiler or benchmark from this atom; resident production reference active. Stop.

## Checkpoint history
- Source boundary confirmed; added diagnostic `LLAMA_MOE_CACHE_POLICY=frequency` (default ranked),32 observed-call half-life, minimum2 observations and candidate score strictly greater than victim+1. Scores bounded below64; no acceptance-aware claims. Added same-cost telemetry to both modes, opt-in per-step report for exact request boundaries. Existing uploads/barriers/graph unchanged.
- First build command had wrong cwd, failed before compilation; corrected canonical worktree cwd. Final builder/runtime/test source synchronized. Both device regression gates passed before runtime A/B. Existing synthetic request and exact prior PP request reused; new harness records raw requests/responses, wall timing and logs only, no credentials.

## Hypothesis ledger
- H1 traffic component supported, production adoption rejected: ranked warm69.149MiB/generated-token,74.303% hits versus frequency24.198MiB/token,76.731% hits. Both repeated blocks of each policy reproduce identical token counts/routing/upload counters. Cold/warm streams differ between policies (ranked warm512/512/512, frequency222/236/512), so shorter wall time is NOT a speedup claim.
- First block TG medians17.103 ranked versus17.662/17.766 frequency; PP68.801s versus68.943/68.794s remains worse than resident61.621s. Frequency reduces cumulative update cost~10.4→4.8ms/call but this is a small share of total decode wall cost. Further tightening admission alone is not yet justified: traffic already fell65% with no PP improvement.
- Denominator verified in `tools/server/server-context.cpp`/`server-task.cpp`: `tokens_predicted` is `stats.n_gen`, incremented for sampled/accepted output tokens, not all speculative verification positions. Final EOS/output-limit token convention retained. g≈2.7–2.9 generated tokens per cache step in these runs; no fabricated per-layer accepted-suffix observations.

## Completion
- Resolved R1–R4 with both-device quant/batch tests, A/B/B/A request evidence, exact tested-source hashes and publication, and final resident runtime/config checks.
- Decision: keep the opt-in frequency implementation on `origin/feat/qwen38-next-lru` at `ef9c2a110effad9be7e002b859ea4de774798c94`; do not adopt in production. Upload reduction alone did not pass the frozen timing gate or recover PP.
- Commands/artifacts: `Dockerfile-build-llama`, test-moe-cache ROCm0/1; `run-block.py`, `summarize.py`, `final-analysis.py`, `experiment-decision.json`, `final-state.json` under the evidence directory; Compose config-q, authenticated model/slot checks, anonymous health, byte comparison to exact backups, tested-source SHA256 and clean branch checks passed.
- Scope/invariants: only `src/llama-moecache.{cpp,h}` and `tests/test-moe-cache.cpp` changed in the isolated source branch. No graph/backend/upload-lifetime change, production preset/image change retained, weights/secret/protected branch edit, or HIP upgrade. DIO/NVMe/layer/ctx/MTP/q4_0 preserved. Independent follow-ups remain unqualified, not claimed complete by this atom.
- Final status: complete as a measured rejection of production adoption, with useful transfer-saving evidence preserved.
