# Goal: Use DPP wave reductions on gfx906

Status: complete
Source: User instruction, 2026-09-03; furnace commit `32f2842448bc661d1e1a1e24fa3a85fdd055eb4d`
Last updated: 2026-09-03

## Objective

Port the furnace DPP reduction primitives behind an exact gfx906 guard, build a
pinned candidate, and compare it with the current production source using one
identical deterministic workload.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and
Primary Evidence. Work on the smallest unresolved outcome. Do not add
requirements from reviews, tests, tools, speculative risks, or optional source
text. Finish when every required outcome is resolved and affected constraints
remain satisfied.

## Frozen Contract

### Required Outcomes

- R1: Generic gfx906 integer/float/float2 sum and float max wave reductions use
  the furnace DPP/swizzle sequence; other architectures and half2 stay on the
  existing path.
  - Source: User-requested furnace reduction patch.
  - Acceptance: The one-file port is guarded by `GGML_USE_HIP && __gfx906__`.
  - Primary evidence: Focused source diff and successful HIP compile.
  - Status: verified
  - Evidence: Source commit `b641882e` changes only `common.cuh`, uses the
    `GGML_USE_HIP && __gfx906__` guard, and compiled in the canonical HIP Docker
    build. Half2 and non-gfx906 paths remain unchanged.
- R2: The changed shared primitives preserve backend correctness.
  - Source: User-requested implementation and comparison.
  - Acceptance: `test-backend-ops` passes on gfx906.
  - Primary evidence: Exact test command and result.
  - Status: verified
  - Evidence: `test-backend-ops test -b ROCm0 -j 1` passed 13727/13727 tests on
    an MI50; backend ROCm0 reported OK.
- R3: The source change is committed/pushed and a pinned candidate image exists.
  - Source: “Нужно внедрить данный патч, коммит”.
  - Acceptance: Feature commit, image ID, build number, and source commit are
    recorded.
  - Primary evidence: Git refs and Docker image inspection.
  - Status: verified
  - Evidence: Commit `b641882e` is pushed as `origin/perf/gfx906-dpp` and the
    worktree is clean. Test-only image
    `llama.cpp-gfx906:gfx906-dpp-b641882e-test` is pinned at
    `sha256:ead165842091efda0a23d8b1f793623ea94673584bea4abdbea07fc717c7af2c`;
    its worktree build reports build 0 / unknown because the container cannot
    resolve the external worktree Git directory.
- R4: Baseline and candidate are compared under identical current settings.
  - Source: “провести A/B тестирование со сравнением”.
  - Acceptance: Exact output/acceptance plus TG, draft time, prompt rate,
    VRAM/RAM/swap/PSI are compared over the same deterministic request.
  - Primary evidence: Three valid runs per image and computed medians.
  - Status: verified
  - Evidence: Three runs per image used request SHA-256
    `31eb813f4c4240cf4bcf321b993aa3bc19adcf0a554a1fe99fdf17c8ec0cd87c`,
    37,934 prompt tokens, 2,048 generated tokens, temperature zero, seed 1234,
    and identical `n-max=3` runtime settings. Median TG increased from 36.10 to
    37.11 tok/s (+2.79%); generation time fell from 56,700.87 to 55,163.64 ms
    (-2.71%); raw draft time fell from 9,736.34 to 9,218.64 ms (-5.32%), and
    normalized draft time fell 2.68%. Cold prompt rate increased 0.63%.
    Baseline and candidate were each deterministic across all three runs, but
    their output hashes and acceptance differed: baseline
    `ea56e09677fbd024669b5f0d51b4936073ba27359886263c035fa4293043cfb0`
    at median acceptance 0.76667 versus candidate
    `8a0c75193c8679a1c53de24c7ed9731e2027722aefb743cfdc7e5f82437f4a87`
    at 0.79724. Swap and PSI remained zero; active GPU clocks held 1300 MHz.
- R5: Production is restored unchanged after isolated benchmarking.
  - Source: Repository disruption boundary; rollout was not requested.
  - Acceptance: Original image is healthy with zero restarts after restoration.
  - Primary evidence: Compose, image, health, logs, and GPU state.
  - Status: verified
  - Evidence: Production was restored on
    `llama.cpp-gfx906:mtp-no-softmax-b9b62c2d` /
    `sha256:e08747677cc9005cf2a8dc89970f17b01a5da2dbaf4331e2fd85adcd91be1824`;
    compose syntax and health passed, restart count is zero, both GPUs are idle,
    and swap and PSI are zero.

### Constraints

- C1: Preserve `dflash-tensor-b10808` exactly.
- C2: Check idle immediately before disruptive model runs.
- C3: Hold model, `n-max=3`, chain, cache, context, request, and runtime flags
  identical between A and B.

### Non-goals

- DPP-specializing the separate argmax implementation or MMQ.
- Deduplicating existing local Gated DeltaNet or Q8-repack DPP helpers.
- Scheduler/meta/model changes or production rollout.

## Change Envelope

- Target: `ggml/src/ggml-cuda/common.cuh` reduction primitives.
- Expected direct consumers: generic block reductions, Flash Attention, MMVQ,
  normalization, Gated DeltaNet decode, sum rows, and top-k kernels.
- Allowed artifacts: One source commit, one candidate image, focused test and
  benchmark artifacts. Forbidden artifacts: dependencies, runtime tuning, model
  weights, or unrelated backend edits.

## Current Checkpoint

- Closes: R1-R5.
- Smallest next action: None; closure check passed.
- Expected evidence: All required outcomes remain verified.
- Stop or replan if: A later instruction expands the objective to master
  promotion or production rollout.

## Current State

- Resolved: R1-R5. The guarded port, backend tests, candidate image, controlled
  A/B, restoration, and report are complete.
- Last relevant evidence: Candidate improved median TG by 2.79% and normalized
  draft time by 2.68%, while changing the deterministic greedy output and MTP
  acceptance. Production is restored unchanged and healthy.
- Blocker: None.
- Next: None within this objective. Master promotion and rollout require a
  separate decision because the candidate is not bit-exact with baseline.

## Material Decisions

- 2026-09-03: Restrict the port to `__gfx906__`, rather than the furnace branch's
  broader `GCN` macro.
- 2026-09-03: Keep the tested commit on its feature branch after A/B because the
  floating reduction order changes greedy output; do not silently turn a
  performance experiment into a production behavior change.

## Checkpoint History

- 2026-09-03: RECON confirmed the global furnace patch is absent; contract
  frozen for its one-file semantic port and controlled A/B.
- 2026-09-03: R1-R3 verified with source commit `b641882e`, a pinned test image,
  and 13727/13727 passing gfx906 backend tests.
- 2026-09-03: R4-R5 verified. Three-run A/B measured +2.79% median TG and -2.68%
  normalized draft time; output remained deterministic within each image but
  differed between images. Production was restored unchanged.

## Completion

- Resolved outcomes: R1-R5 verified.
- Commands and artifacts: Source commit `b641882e`; image
  `llama.cpp-gfx906:gfx906-dpp-b641882e-test` /
  `sha256:ead165842091efda0a23d8b1f793623ea94673584bea4abdbea07fc717c7af2c`;
  gfx906 backend suite and three-run A/B recorded above.
- Constraint and diff-scope check: One source file changed under the exact
  gfx906 guard; model, runtime tuning, production image, scheduler/meta code,
  and `dflash-tensor-b10808` remain unchanged.
- Final status: Complete on 2026-09-03.
