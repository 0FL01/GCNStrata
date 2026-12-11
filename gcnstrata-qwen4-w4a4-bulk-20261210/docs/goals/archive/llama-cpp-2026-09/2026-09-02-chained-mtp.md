# Goal: Isolated chained MTP experiment

Status: complete
Source: User approval on 2026-09-02 of the chained MTP KISS plan
Last updated: 2026-09-02

## Objective
Semantic-port chained Qwen35 MTP into the canonical gfx906 fork, build a pinned image, and compare chain-off against chain-on on one identical user-approved workload without bundling scheduler pooling or unrelated backend changes.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: Port chained Qwen35 MTP and sub-vocabulary drafting into the current fork.
  - Source: Approved plan item 3.
  - Acceptance: An opt-in chain path performs up to four dependent MTP draft steps in one graph with `LLAMA_SPEC_CHAIN_SUB=98304`, while the default path remains unchanged and current KV-only prefill remains valid.
  - Primary evidence: Focused build/tests and source inspection of the changed graph and speculative coordinator paths.
  - Status: verified
  - Evidence: Feature commits through `0d796517` are pushed on `origin/feat/chained-mtp`; CPU Release builds pass. Exact-model chain-on at `n-max=4`, `SUB=98304`, and scheduler pool off completed with the same greedy output hash as chain-off. The required opt-in output mirror is isolated in `141d60ca`; `0d796517` preserves the current fork's quantized-KV Hadamard rotations in the chained graph.
- R2: Preserve speculative state correctness across acceptance, rollback, and requests.
  - Source: Approved deterministic and long-context correctness gates.
  - Acceptance: Recurrent rollback coverage passes; greedy chain-off/on output matches; long-to-short and multi-turn tool-call checks show no state contamination, malformed output, HTTP 500, or canceled stream.
  - Primary evidence: Focused rollback test and identical runtime correctness requests against the pinned image.
  - Status: verified
  - Evidence: Chain-off/on greedy smoke produced the identical 204-token content hash. A 12,941-token chained tool-call request produced valid `add` JSON, completed the tool-result turn without HTTP/cancel errors, and the identical short request before and after it retained the same hash. The exact-model rollback test's single-sequence checkpoint/replay passed; its later two-sequence split-replay case fails identically at the same position and max diff on unmodified `bfc4fc37`, so it is a pre-existing `parallel > 1` failure outside the one-slot runtime path and not caused by this diff.
- R3: Build and push the source change and produce a pinned gfx906 image.
  - Source: User instruction to implement iteratively and await the result.
  - Acceptance: Canonical `origin/master` contains the focused source commits, the preserved runtime branch is unchanged, and `Dockerfile-build-llama` produces a uniquely tagged image reporting the new revision.
  - Primary evidence: Tests, source/remote commit equality, preserved branch hash, image digest, and server version.
  - Status: verified
  - Evidence: Canonical and `origin/master` both resolve to `0d7965175519fbc4ef6ba80f1cd796d2d4b24387`; preserved `dflash-tensor-b10808` remains `3881d69861033cb1aa88fd6723b2f9537b6dcb53`. Canonical `Dockerfile-build-llama` produced `llama.cpp-gfx906:chained-mtp-0d796517` with image ID `sha256:de57cc5f453106781e00ade1e93d4d142de9e44f9af0a98ef5f99515e5622cd5`; the server reports build 10825 and commit `0d796517`.
- R4: Compare chain-off and chain-on on one identical workload.
  - Source: User instruction to run comparative benchmarks.
  - Acceptance: With `spec-draft-n-max=4`, scheduler pool disabled, and the required output mirror enabled identically, both modes run the same workload and record TG, accepted draft length, draft/host-sampler time, TTFT or prompt evaluation, GPU/VRAM, RAM, swap, and PSI.
  - Primary evidence: Server timings and bounded host/GPU observations from the user-approved workload.
  - Status: verified
  - Evidence: The user authorized a deterministic synthetic workload: 64,904 prompt tokens, 1,024 generated tokens, temperature 0, seed 1234, request SHA-256 `9102aaef27d085e23230a3b2ea1daaf2e6fed0164faeab040636d0dbee6f2bd3`. Chain-off/on produced identical reasoning-output SHA-256 `ba572372b5787c6535e0beedc8f8e6ac14d62f409480e35aeaee8c32d4d86c05`, identical draft acceptance (709/1255, mean 3.26), and prompt rates 316.77/317.04 tok/s. Chain-on increased TG from 26.43 to 27.74 tok/s (+4.93%), reduced generation time from 38.699 to 36.880 s (-4.70%), reduced total draft time from 9.736 to 7.881 s (-19.05%), and removed 628.462 ms of host draft sampling. Maximum VRAM increased by about 20 MiB/GPU; swap and memory PSI remained zero.

### Constraints
- C1: Change source only through canonical `/home/bench/src/mx-llama.cpp-b10808` `master` using an isolated worktree; preserve `dflash-tensor-b10808` exactly.
- C2: Do not port scheduler pooling, upstream AllReduce changes, or unrelated generic meta changes in this phase; output mirroring is allowed only as the opt-in prerequisite for chain.
- C3: Keep `spec-draft-n-max=4`, `LLAMA_SPEC_CHAIN_SUB=98304`, and scheduler pool off for the first A/B.
- C4: Use `Dockerfile-build-llama`; check active requests and GPU use before any stop, recreation, or standalone GPU run.
- C5: Compare only one identical user-approved workload; do not substitute unrelated live traffic.
- C6: Never read, print, copy, or commit `[private access path]` values.

### Non-goals
- Scheduler pool implementation or tuning.
- Scheduler/meta pooling and distributed-argmax redesign.
- Changing context size, tensor split, model, KV types, cache size, or sampling settings.
- Production rollout before the isolated comparison proves correctness and value.

## Change Envelope
- Target: Qwen35 MTP graph construction, speculative MTP coordination, directly required recurrent rollback state, nearest focused tests, one isolated worktree, and one pinned image.
- Expected paths and symbols: `common/speculative.cpp`, Qwen35 graph code, llama graph/context parameters needed by the chain, recurrent rollback code/tests, the existing output-tensor placement decision, and no unrelated backend-meta or AllReduce rewrite.
- Allowed artifacts: focused source commits, opt-in output mirroring required by chain, one uniquely tagged image, bounded test/build/benchmark logs, and control-plane documentation.
- Forbidden artifacts: scheduler pool, distributed-argmax/meta rewrite, model/config changes outside the benchmark mechanism, secrets, new services, and changes to model weights or `dflash-tensor-b10808`.
- User budget: iterative source implementation, commits/pushes, image build, and comparative benchmark are approved; disruption must wait for idle verification.

## Current Checkpoint
- Closes: R1-R4.
- Smallest next action: None; run the closure check and stop.
- Expected evidence: Every required outcome is verified and production remains on its unchanged healthy image.
- Stop or replan if: Any final source, image, runtime-health, or scope check fails.

## Current State
- Resolved: The focused source is pushed on canonical master, correctness gates pass, the pinned image reports the canonical revision, and the identical long-context A/B measured a +4.93% TG improvement with identical deterministic output and acceptance.
- Last relevant evidence: Production was restored healthy on unchanged image `llama.cpp-gfx906:prompt-cache-bfc4fc37`; compose validation and health passed, restart count is zero, GPUs are idle, swap and memory PSI are zero, and benchmark containers/files and temporary proxies are absent.
- Blocker: None.
- Next: None within this experiment; production rollout requires a separate explicit decision.

## Material Decisions
- 2026-09-02: Isolate chain at the existing `n-max=4`; defer scheduler pool and `n-max=5` to later controlled variables.
- 2026-09-02: Initially exclude output mirroring because VRAM is constrained; runtime evidence later superseded this for the chain prerequisite.
- 2026-09-02: Do not cherry-pick the full PR because its old-base meta and AllReduce changes are not default-neutral in the current fork.
- 2026-09-02: Runtime evidence proved that no-mirror chain is not executable with the current vocabulary-parallel head; implementing distributed maxloc or a selectively mirrored sub-head is a materially larger design, not a hidden continuation of the accepted port.
- 2026-09-02: User approved the recommended isolated full-output-mirror trial after the fail-closed runtime evidence; this supersedes the earlier mirror-off constraint only for the chain prerequisite.
- 2026-09-02: Exact-model runtime evidence found that the current q4 KV path requires its Hadamard Q/K/V rotations inside the manually unrolled chain; `0d796517` restores that existing invariant without adding another mechanism.
- 2026-09-02: The user explicitly authorized synthesizing the missing workload; one deterministic 64,904-token agent-like ledger request was used identically for the final A/B.

## Checkpoint History
- 2026-09-02: RECON found chained MTP plausible, identified current KV-only-prefill and output-ID integration conflicts, and froze a minimal semantic-port plan.
- 2026-09-02: Pushed the minimal source branch, built the test image, and passed chain-off exact-model smoke. Chain-on stopped at the expected fail-closed axis-0 global-argmax assertion; production and temporary proxy state were restored cleanly.
- 2026-09-02: Added the approved opt-in mirror prerequisite, reproduced the initial acceptance regression, traced it to omitted quantized-KV rotations, and verified the corrected chain with identical greedy output, bounded TG improvement, and a 12,941-token tool-call/long-to-short check.
- 2026-09-02: Promoted the verified source, built the canonical pinned image, and completed the identical long-context A/B: TG +4.93%, generation time -4.70%, draft time -19.05%, identical output/acceptance, and no swap or pressure.

## Completion
- Resolved outcomes: R1-R4 verified.
- Commands and artifacts: Source commits `19a0f0c8`, `f7bed062`, `141d60ca`, and `0d796517`; pinned image `llama.cpp-gfx906:chained-mtp-0d796517` / `sha256:de57cc5f453106781e00ade1e93d4d142de9e44f9af0a98ef5f99515e5622cd5`; exact-model rollback, deterministic smoke, long-to-short tool-call, and 64,904-token A/B evidence recorded above.
- Constraint and diff-scope check: Scheduler pool, upstream AllReduce, generic meta rewrites, model/KV/context/cache settings, and preserved branch were unchanged. Output mirroring was added only after runtime proved it was required and the user approved it. Production compose was not changed.
- Final status: Complete on 2026-09-02.
