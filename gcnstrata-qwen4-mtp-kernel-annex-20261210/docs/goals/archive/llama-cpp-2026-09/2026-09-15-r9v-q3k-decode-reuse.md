# Goal: Extract gfx906 Profit from q3_K Intra-Call Expert Reuse

Status: complete
Source: User instruction on 2026-09-15 to copy the post-RECON plan into a goal and iteratively verify its profit hypotheses; follows `docs/goals/2026-09-14-r9v-gfx906-expert-reuse.md`.
Last updated: 2026-09-15

## Objective

Determine whether exact q3_K decode-once reuse for repeated non-dummy experts inside target batch3 GPU-cache MMVQ produces an adoptable warm-TG gain on the accepted 2×gfx906 Qwen3.8 deployment. Adopt only a correctness-safe, repeatable approximately +2% or greater 16k warm-TG result; otherwise preserve an evidence-backed negative verdict and restore production unchanged.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes

- R1: Isolate correctness at one GPU MMVQ call before another full-model candidate run.
  - Source: approved post-RECON plan, step 1.
  - Acceptance: a standalone/replay test on the actual gfx906 HIP path compares canonical MMVQ, owner-routing with canonical per-output dot, and decode-once reuse for q3_K gate/up batch3 (`2560 -> 640`). It proves exact F32 output equality and one-write/in-bounds routing for no repeats, repeat2, repeat3, cross-slot repeats, distinct per-token activations, dummy, and fallback cases on both GPUs and across repeated launches; failures localize routing versus decode rather than relying on generated text.
  - Primary evidence: focused test source, exact output comparison artifact, commands, source/compiler/GPU identity, and sanitizer or canary/OOB evidence where available.
  - Status: verified
  - Evidence: Added a temporary `tests/test-r9v-q3k-reuse.cpp` in isolated branch `perf/r9v-q3k-decode-reuse` and built it against the production HIP/ROCm toolchain for gfx906 with HIP graph replay disabled so every selected mode reached the dispatcher. On each of ROCm0 and ROCm1, eight deterministic cases (`no-repeat`, `repeat2-mixed`, `repeat3`, `cross-slot`, `dummy-mixed`, and three fallback boundaries) completed 120 bitwise comparisons covering canonical, route-only, true decode-once, grouped-parallel, and same-slot/LDS modes over three repeated launches. Every comparison passed; per-run NaN sentinels proved every output element was written and finite. `rocprofv3` captured distinct candidate kernel symbols, proving the comparisons did not replay the initially captured canonical graph. No accelerator memory sanitizer is installed on the host/container, so no unavailable sanitizer claim is made. Final logs: `bench-v5-final-gpu0.log` SHA256 `391ac52502f18f9fa5a2315cd7b8c38657a889871ca2be3ab76b93c5baac3aef`; `bench-v5-final-gpu1.log` SHA256 `72af8bfc72da2b9a45b3485269930a3b4073453002757368f6264c09da263e09`.

- R2: Implement a narrow true q3_K decode-once candidate only after the route-only control is exact.
  - Source: approved post-RECON plan, step 2.
  - Acceptance: the first owner loads/extracts q3_K packed values/scales once per lane/K step and applies them to independent Q8_1 activations while preserving canonical FP32 accumulation order and wave64 reduction; unsupported shape/type/fusion/layout and non-batch3 cases retain the canonical path.
  - Primary evidence: minimal source diff plus exact standalone/replay comparisons against canonical.
  - Status: verified
  - Evidence: The archived experimental patch contains separate route-only and true decode-once template modes. Decode-once extracts each lane's q3_K values and scales once per packed block/K step, then applies them to each matched route's independent Q8_1 block with the canonical FP32 expression and wave64 reduction. It passed the final bitwise replay on both devices. Two materially different parallelism-preserving controls were also implemented and tested: a grouped 30-route grid and a same-slot repeat3 specialization that shares decoded q3_K values through LDS while retaining three active output warps.

- R3: Establish whether the exact candidate reduces real gfx906 kernel cost rather than only source-level load expressions.
  - Source: approved post-RECON plan, steps 3–4.
  - Acceptance: identical-input paired measurements report standalone MMVQ latency distributions and candidate VGPR/LDS/scratch/spill/resource data, with generated ISA or counters used where available to establish whether repeated weight/decode work fell. Proceed to model qualification only if the candidate is exact and shows a repeatable positive kernel-level signal without a prohibitive resource regression; otherwise close with the measured stop reason.
  - Primary evidence: raw paired samples, summary, build resource output, and ISA/counter evidence where the installed toolchain exposes it.
  - Status: verified
  - Evidence: The clean line-buffered benchmark collected 16 samples per mode/case/device, 100 launches per sample, sequentially on each otherwise idle GPU. General owner-route true decode-once was slower than canonical by 19.4–26.0% across both GPUs. The grouped-parallel control was slower by 38.7–48.3%. The narrow same-slot/LDS design was effectively neutral only for ideal repeat3 (`-0.157%` GPU0, `+0.072%` GPU1) and regressed all other routes by 1.6–5.3%, so it has no repeatable positive signal and covers only the small same-slot subset. `rocprofv3` reported canonical 64 VGPR/32 SGPR/0 LDS/0 scratch; sequential decode-once 64/64/0/0; grouped-parallel 64/64/0/0; same-slot 68/48/4608/0. `kernel-verdict.json` records `NO-KERNEL-PROFIT` and the excluded preliminary evidence.

- R4: Qualify a kernel-positive candidate on the accepted full model and production workload.
  - Source: approved post-RECON plan, step 5, and the prior goal's correctness/timing contract.
  - Acceptance: exact 16k and 64k fixtures pass full cold/warm output, MTP acceptance/rejection/rollback, prefix reuse, state and affected API gates. Clean timing binaries are compared in guarded whole-block ABBA with 16k warm TG as primary and 64k as regression/secondary. Adoption requires repeatable approximately +2% or greater 16k warm TG with correctness and resource safety; a mismatch or sub-threshold result is rejected rather than expanded.
  - Primary evidence: response/token hashes, gate results, ABBA blocks and paired summary, TG/PP/wall data, routing/upload counters, VRAM/RAM/swap/resource data, and image/source provenance.
  - Status: not_applicable
  - Evidence: R3's mandatory progression gate failed: no exact q3_K design produced a repeatable positive kernel-level signal. Per the frozen stop rule, no candidate image was deployed and no full-model correctness or ABBA timing was run merely to seek a positive result.

- R5: Leave the remote production and source state in an intentional final condition.
  - Source: user instruction and repository runtime contract.
  - Acceptance: either a qualified source change is committed and pushed and its accepted runtime is healthy/idle, or all candidates are archived/rejected and the original pinned production image/config is restored healthy/idle. Canonical and protected source states remain preserved, and the goal records the final profit verdict.
  - Primary evidence: final Compose/image/model/health/slot/GPU/log checks, source/worktree status, commit/push evidence if adopted, and artifact hashes/listing.
  - Status: verified
  - Evidence: All experimental source was archived to `experimental-source.patch` and removed from the isolated worktree; no rejected candidate was committed, pushed, or deployed. Final Compose validation passed and production is restored on pinned image `sha256:be4163bc3aa149f04ca66c95b207d159f1210f955d5878efd6e8f35a939c26d9`, health `ok`, model `current=loaded`, slot 0 idle at `n_ctx=131072`, and both GPUs at 0% use. The final restore log contains none of the checked GPU/page/abort fault markers. Canonical `master`, isolated `perf/r9v-q3k-decode-reuse`, and protected `dflash-tensor-b10808` states are clean/preserved; the protected local and origin refs both remain `3881d69861033cb1aa88fd6723b2f9537b6dcb53`.

### Constraints

- C1: Preserve the accepted production contract: 2×gfx906 16 GiB, layer split, MTP2, ctx131072, parallel1, q4_0 K/V, DIO/NVMe bind, ranked112/inserts2, dummy-skip, no-indexer-V, production fusions, and current batch/ubatch 1536/1536.
- C2: Do not alter `.env`, model weights, host/driver/ROCm/NUMA/PCIe/reset state, Docker daemon/containerd state, protected `dflash-tensor-b10808`, admission/remap/upload policy, KV, MTP topology/depth, cache policy, or global fusion.
- C3: Use guarded transitions only: immediately before a disruptive run verify no active request, idle slot, GPU use 0%, and required stop/reclaim conditions. Use the exact pinned experimental image help rather than generic flags.
- C4: Correctness precedes timing. Timing binaries contain no trace readback, profiler, per-step diagnostics, or `LD_PRELOAD`; do not obtain green results by loosening exactness or excluding a failed repeated block.
- C5: Tune one controlled variable at a time using the supplied exact workload. Preserve and restore unrelated remote and local work.

### Non-goals

- q5_1 down reuse, batch2 reuse, CPU misses, persistent unpacked-weight cache, global route sorting, static expert maps, cache-policy changes, MTP-depth changes, donor runtime/images, or gfx1201-specific ports.
- Reinterpreting the full 27.5748% requested-byte ceiling as expected TG gain. The first q3_K gate/up batch3 scope accounts for 13.7780 percentage points of that whole traced-byte denominator.
- Expanding scope to manufacture a positive result after a correctness failure or sub-threshold full-model result.

## Change Envelope

- Target: standalone/replay coverage and one q3_K cache-marked batch3 specialization around `ggml/src/ggml-cuda/mmvq.cu`; private `vecdotq.cuh` support only if needed to preserve exact canonical arithmetic.
- Expected remote paths and symbols: isolated worktree under `/home/bench/src/worktrees/`; `mul_mat_vec_q_moe`, its dispatcher, private q3_K decode/dot helper, and a focused test under `tests/`. Runtime files under `/home/bench/llama` may be read and temporarily selected only for guarded qualification; they are not source-controlled and must be reread immediately before any patch.
- Allowed artifacts: isolated source branch/worktree, focused CPU/HIP test, candidate image, exact fixtures, timing/resource data, and evidence under `/home/bench/llama-backups/20260915-r9v-q3k-decode-reuse/`.
- Forbidden artifacts: secret copies, model modifications, broad donor cherry-picks, unrelated source changes, permanent instrumentation, new persistent routing/cache owners, or commits for an unqualified candidate.
- Budget and stop rule: test one q3_K design at a time. A route-only failure must be localized before decode-once work; an exact candidate with no repeatable kernel signal stops before full-model deployment; any full-model correctness mismatch or less than approximately +2% repeatable 16k warm-TG gain rejects adoption.

## RECON-Derived Staged Plan

1. Build a small exact GPU replay: compare canonical, owner-routing plus canonical per-output dot, and owner-routing plus shared decode on immutable identical inputs. Cover route permutation, dummy/fallback, distinct activations, both GPUs, repeated launches, exact F32 equality, and write/OOB safety.
2. After route-only is exact, implement true decode-once: load/extract packed q3_K values and scales once, then apply them to each route's independent Q8_1 activation while retaining canonical accumulation and reduction order.
3. Verify less work on gfx906: paired kernel latency, VGPR/LDS/scratch/spills, generated ISA or counters where available, and warm-cache behavior. Include route-plan creation/launch overhead in any alternative plan measurement.
4. Establish critical-path relevance rather than extrapolating byte ceilings. A kernel win must survive the complete model path; do not use synchronized diagnostic trace intervals as production timing.
5. Only then run full qualification: exact 16k/64k fixtures, MTP/state/API gates, and clean ABBA. Accept only repeatable approximately +2% 16k warm TG with no correctness or resource regression.

## Current Checkpoint

- Closes: R1–R5; all frozen outcomes are resolved.
- Smallest next action: none within this objective.
- Expected evidence: recorded in Completion.
- Stop or replan if: a later independent check contradicts the final restored-production evidence.

## Current State

- Resolved: R1–R3 verified, R4 `not_applicable` after its mandatory kernel-profit gate failed, and R5 verified. Exact replay localized no arithmetic/routing mismatch, but repeated kernel measurements disproved practical gfx906 profit: sequential reuse loses parallelism, the 30-route grouped grid adds excessive block/routing cost, and same-slot LDS sharing only breaks even on its ideal repeat3 case while slowing ordinary/fallback routes.
- Last relevant evidence: `kernel-verdict.json`, `experimental-source.patch`, `bench-v5-final-gpu0.log`, `bench-v5-final-gpu1.log`, `rocprof-v3-modes-gpu0/`, `final-restore.log`, `final-vram.txt`, and `manifest.json` under `/home/bench/llama-backups/20260915-r9v-q3k-decode-reuse/`.
- Blocker: none.
- Next: none within this frozen objective.

## Material Decisions

- 2026-09-15: keep the completed parent goal terminal and create this separate follow-up objective.
- 2026-09-15: begin with q3_K gate/up batch3 because it is the simplest observed high-value slice and avoids down-projection route-specific activation complexity.
- 2026-09-15: treat approximately +2% repeatable 16k warm TG as the adoption finish line inherited from the approved plan; kernel microbench gain is a progression gate, not the final profit claim.
- 2026-09-15: q5_1 down is explicitly deferred even though it accounts for another 12.0245 percentage points of the traced requested-byte ceiling.

## Checkpoint History

- 2026-09-15: read-only RECON completed. Recomputed the prior trace by shape/type, reviewed canonical MMVQ and archived route-only/decode candidate, and found no standalone intermediate HIP bit-comparison artifact. Production remained on pinned image `sha256:be4163bc3aa149f04ca66c95b207d159f1210f955d5878efd6e8f35a939c26d9`, healthy, idle, with both GPUs at 0% use before starting this follow-up.
- 2026-09-15: the initial graph-enabled replay produced 144 apparent equal comparisons across both devices, but this evidence was later invalidated after profiling proved those mode changes replayed the initially captured canonical kernel.
- 2026-09-15: invalidated the first apparent equal-latency replay because HIP graphs retained the initially captured canonical kernel; `rocprofv3` showed no candidate symbols. Rebuilt the replay with graphs disabled, re-ran exactness, and thereafter required profiler-confirmed kernel identities.
- 2026-09-15: sequential route-only, true decode-once, grouped-parallel, and same-slot/LDS implementations all remained bit exact. Sequential decode-once regressed 19.4–26.0%; grouped-parallel regressed 38.7–48.3%; same-slot/LDS was neutral only for ideal repeat3 and regressed other patterns 1.6–5.3%. R3 closed `NO-KERNEL-PROFIT`; R4 became `not_applicable`. Experimental source was archived and the isolated worktree restored clean before production restart.
- 2026-09-15: final restore passed Compose, pinned-image, health, loaded-model, idle-slot, VRAM/use, log-fault, source cleanliness, protected-ref, and artifact-integrity checks. R5 verified and the objective closed without adoption.

## Completion

- Resolved outcomes: R1 verified exact standalone routing/decode behavior; R2 verified true decode-once implementation; R3 verified with `NO-KERNEL-PROFIT`; R4 `not_applicable` by its predeclared progression gate; R5 verified with production restored.
- Commands and artifacts: guarded `/slots?model=current` and GPU-use checks; gfx906 Docker builds; standalone exact replay; sequential paired 100-launch timing blocks; `rocprofv3 --kernel-trace --scratch-memory-trace --stats`; `docker compose config -q`; final image/health/model/slot/log/VRAM/source checks. Primary artifacts are under `/home/bench/llama-backups/20260915-r9v-q3k-decode-reuse/`; `manifest.json` covers 39 files and has SHA256 `bc88a471c796d1dc8f2c0a294caf7e1f3d47fdfca5bf2c9cb231dcd6195c8214`.
- Constraint and diff-scope check: no model/runtime/config/driver/host/protected-branch change was adopted. The only source experiments were isolated to MMVQ, one focused test, and its test Dockerfile; they were archived then removed. Production retains DIO, cache112/inserts2, split1.7,1, batch/ubatch1536, ctx131072, parallel1, q4_0 KV, and MTP2.
- Final status: complete — negative profit verdict; production unchanged.
