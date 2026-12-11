# Goal: Elide chained-MTP softmax when probability is unused

Status: complete
Source: User instruction, 2026-09-02
Last updated: 2026-09-03

## Objective

Build a pinned candidate that preserves chained-MTP behavior while avoiding the
draft softmax when `spec-draft-p-min=0`, then wait for explicit approval before
running comparative benchmarks.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and
Primary Evidence. Work on the smallest unresolved outcome. Do not add
requirements from reviews, tests, tools, speculative risks, or optional source
text. Finish when every required outcome is resolved and affected constraints
remain satisfied.

## Frozen Contract

### Required Outcomes

- R1: Chained MTP does not build softmax when `p_min=0` and retains its
  non-finite fail-safe; `p_min>0` retains the current probability path.
  - Source: User-proposed optimization and approved implementation plan.
  - Acceptance: Graph topology is derived from `p_min`, packed output remains
    `[id, value]`, and focused build/check evidence passes.
  - Primary evidence: CPU Release build and focused source/runtime-independent
    checks of both graph branches.
  - Status: verified
  - Evidence: Source commit `b9b62c2d` derives graph topology from `p_min`,
    retains softmax/gather for positive `p_min`, uses scalar `ggml_sum` as the
    zero-`p_min` status value, and gates thresholding in the direct consumer.
    `llama-server` CPU Release build and `git diff --check` passed.
- R2: The source change is committed and pushed to `0FL01/mx-llama.cpp`.
  - Source: “начинай итеративную реализацию и коммит”.
  - Acceptance: Canonical source and `origin/master` identify the committed
    implementation after its focused checks pass.
  - Primary evidence: Local and remote commit hashes.
  - Status: verified
  - Evidence: Canonical and `origin/master` both resolve to
    `b9b62c2d75732c2a707cee47fa3115d10b0720e9`; feature branch
    `origin/opt/mtp-no-softmax` is also pushed.
- R3: A pinned gfx906 candidate image is built from canonical source.
  - Source: “пиши код и билд”.
  - Acceptance: Image tag, immutable image ID, build number, and source commit
    are recorded.
  - Primary evidence: Docker image inspection and `llama-server --version`.
  - Status: verified
  - Evidence: `llama.cpp-gfx906:mtp-no-softmax-b9b62c2d`, image ID
    `sha256:e08747677cc9005cf2a8dc89970f17b01a5da2dbaf4331e2fd85adcd91be1824`,
    reports build 10826 / commit `b9b62c2d`.
- R4: Candidate and baseline are compared only after explicit user approval.
  - Source: “бенчмарки сравнения гонять только после моего апрува”.
  - Acceptance: An approved same-setting A/B records correctness and
    performance evidence.
  - Primary evidence: Exact output/acceptance comparison plus TG, draft time,
    prompt rate, kernel trace, VRAM/RAM/swap/PSI.
  - Status: verified
  - Evidence: The user approved A/B execution on 2026-09-03. Three identical
    15,921-prompt/2,048-generation-token runs per image at `n-max=3` produced
    the same output SHA-256
    `3049ff558418be5f98649d83deb2e8738a0a574f3e637254d1dcfe744b7e7516`
    and identical acceptance. Median
    TG increased from 31.93 to 32.18 tok/s (+0.78%), generation time fell from
    64,104.49 to 63,608.19 ms (-0.77%), and per-run draft time fell from
    11,071.78 to 10,546.16 ms (-4.75%). Peak VRAM fell by about 20.15 MiB/GPU;
    swap and memory PSI remained zero. A HIP kernel trace showed 604
    `reduce_rows_f32<false>` status reductions at `p_min=0`; a `p_min=0.1`
    smoke returned HTTP 200 with the same output and replaced those reductions
    with 604 additional selected-value gathers, confirming the probability
    topology remains active.

### Constraints

- C1: Do not run comparative benchmarks before a later explicit approval.
- C2: Do not restart or change production while implementing or building.
- C3: Preserve the current `p_min>0` softmax/probability behavior.
- C4: Keep `dflash-tensor-b10808` unchanged.

### Non-goals

- A new fused GGML top-1/logsumexp operation.
- Output-projection fusion or scheduler-pool changes.
- Production rollout.

## Change Envelope

- Target: Chained Qwen35 draft graph and its direct speculative consumer.
- Expected paths, symbols, and direct consumers: `src/llama-cparams.h`,
  `src/llama-context.*`, `src/llama-ext.h`, `src/llama-graph.h`,
  `src/models/qwen35.cpp`, and `common/speculative.cpp`.
- Allowed artifacts: One focused source commit and one canonical candidate
  image. Forbidden artifacts: dependencies, public behavior changes, runtime
  config edits, or unrelated backend work.
- User limit: Build now; benchmark only after separate approval.

## Current Checkpoint

- Closes: R4.
- Smallest next action: None; run the closure check and stop.
- Expected evidence: All required outcomes are verified and production is
  restored unchanged.
- Stop or replan if: Any final source, image, runtime-health, or scope check
  fails.

## Current State

- Resolved: R1-R4. Source is pushed, candidate build 10826 is pinned, and the
  approved A/B proved exact output/acceptance with a small positive TG result.
- Last relevant evidence: Production was restored unchanged and healthy on
  `llama.cpp-gfx906:chained-mtp-0d796517` with `n-max=3`, restart count zero,
  GPUs idle, swap zero, and memory PSI zero.
- Blocker: None.
- Next: None within this objective; production rollout remains a separate
  decision.

## Material Decisions

- 2026-09-02: Use graph state derived from `p_min`, not an environment flag.
- 2026-09-02: Preserve fail-safe status with an existing scalar reduction;
  defer fused reductions until A/B evidence justifies them.

## Checkpoint History

- 2026-09-02: Contract frozen; implementation and build approved, comparative
  benchmark withheld pending separate user approval.
- 2026-09-02: R1-R3 verified at `b9b62c2d`; candidate image built and
  production left unchanged. Goal blocked on R4 approval.
- 2026-09-03: User approved A/B execution; goal resumed with `n-max=3` frozen
  from the now-restarted production configuration.
- 2026-09-03: R4 verified. Candidate retained exact output and acceptance,
  improved median TG by 0.78% and draft time by 4.75%, reduced peak VRAM by
  about 20.15 MiB/GPU, and preserved the positive-`p_min` path.

## Completion

- Resolved outcomes: R1-R4 verified.
- Commands and artifacts: Source commit `b9b62c2d`; image
  `llama.cpp-gfx906:mtp-no-softmax-b9b62c2d` /
  `sha256:e08747677cc9005cf2a8dc89970f17b01a5da2dbaf4331e2fd85adcd91be1824`;
  request SHA-256
  `1176c1e6360a576af79dd13f4165807c08667225cd6ef18996678c6e6bdf0910`;
  three-run A/B and focused `p_min=0/0.1` HIP traces recorded above.
- Constraint and diff-scope check: A/B held image settings and workload fixed,
  used the current `n-max=3`, and did not change production, scheduler/meta,
  output projection, model weights, or `dflash-tensor-b10808`.
- Final status: Complete on 2026-09-03.
