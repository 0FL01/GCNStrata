# Goal: Safe 32 GiB prompt cache

Status: blocked
Source: User instruction on 2026-09-02 to implement the accepted KISS plan
Last updated: 2026-09-02

## Objective
Run the pinned llama.cpp service with the stale-LRU and cross-session checkpoint cache defects fixed, a 32 GiB host prompt-cache limit, one 200k-token slot, and the compose service pinned to the newly built image.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: Backport the minimal stale-LRU prompt-cache fix from llama.cpp PR #27624.
  - Source: User KISS plan item 1.1.
  - Acceptance: An LRU-selected slot is cleared when no valid cached state is restored, while valid live-LCP reuse remains intact.
  - Primary evidence: The focused two-slot LRU regression test from PR #27624 passes against the changed source.
  - Status: verified
  - Evidence: Source commit `f36b12d0` has the exact stable patch-id of upstream `c7198301` and is pushed to `origin/master`. The added two-slot regression reproduced `cache_n = 1` before the fix, then passed for `cache_ram = 0`, `cache_ram = 100`, and the live-LCP retention case after the fix.
- R2: Stop copying session-internal context checkpoints into cross-session prompt-cache entries.
  - Source: User KISS plan item 1.3 and llama.cpp PR #24649.
  - Acceptance: New RAM prompt-cache entries contain no copied context checkpoints.
  - Primary evidence: Focused server prompt-cache tests pass and the changed save/allocation path stores empty checkpoint state.
  - Status: verified
  - Evidence: Source commit `bfc4fc37` stores an empty checkpoint list in each prompt-cache entry and excludes checkpoints from its size calculation. All focused prompt-cache tests passed, including clear/restore, disabled mode, both LRU cache modes, and live-LCP reuse; the commit is pushed to `origin/master`.
- R3: Build and publish a new pinned llama.cpp image from the canonical source.
  - Source: User KISS plan items 1.4 and request to update the compose image.
  - Acceptance: `Dockerfile-build-llama` produces a uniquely tagged image whose `llama-server --version` identifies the new source revision and whose help exposes `--cache-ram`.
  - Primary evidence: Successful image build plus version/help output from the built image.
  - Status: verified
  - Evidence: `Dockerfile-build-llama` built `llama.cpp-gfx906:prompt-cache-bfc4fc37` (`sha256:ff135a9e4e3a...`). Its server reports build 10821, commit `bfc4fc37`, and current help exposes `--cache-ram` with the 8192 MiB default.
- R4: Run the authoritative compose service with a 32 GiB host prompt cache and one 200k-token slot.
  - Source: User KISS plan item 2 and explicit compose-image request.
  - Acceptance: `models.ini` sets `cache-ram = 32768`, keeps `parallel = 1`, compose references the new image, and the recreated service is healthy.
  - Primary evidence: `docker compose config -q`, effective container image/arguments, `/health`, logs, RAM/swap/PSI, and GPU state.
  - Status: verified
  - Evidence: `docker compose config -q` passed; the recreated healthy container uses `llama.cpp-gfx906:prompt-cache-bfc4fc37` / `sha256:ff135a9e4e3a...`. Startup resolved `32768`, initialized one slot with `n_ctx_slot = 200192`, and loaded the model. Host swap remained unused, memory PSI stayed zero, and both GPUs were idle and healthy after loading.
- R5: Compare cold and warm cache behavior using one identical user-provided workload.
  - Source: User KISS plan item 2 verification list.
  - Acceptance: Cold and warm TTFT, prompt evaluation time, generation throughput, RAM growth, swap, and memory PSI are recorded for the same workload.
  - Primary evidence: Server timing logs and host memory observations from the provided workload.
  - Status: blocked
  - Evidence: No workload has been provided. R1-R4 are complete, so no remaining approved experiment can produce a valid comparison without inventing the workload forbidden by C5 and the non-goals. Smallest unlock: the user supplies one representative request/workload to run identically cold and warm.
- R6: Commit and push completed source and control-plane documentation changes.
  - Source: User instruction to push iterative commits.
  - Acceptance: Source commits are on canonical `origin/master`; control-plane documentation records the final runtime and is pushed to its `origin/master`.
  - Primary evidence: Local/remote branch equality and commit IDs.
  - Status: verified
  - Evidence: Source commits `f36b12d0` and `bfc4fc37` are on canonical `origin/master`; control-plane commit `b1a1059` records the final runtime on its `origin/master`.

### Constraints
- C1: Change canonical llama.cpp only through `/home/bench/src/mx-llama.cpp-b10808`, branch `master`, remote `origin`; preserve `dflash-tensor-b10808` exactly.
- C2: Use a worktree for source isolation and `Dockerfile-build-llama` for the image.
- C3: Read `/home/bench/llama` runtime files immediately before patching; never read, print, copy, or commit `.env` values.
- C4: Check active requests and GPU use before recreation or benchmark work; downtime is approved.
- C5: Tune one runtime variable at a time and compare only the same task-provided workload.

### Non-goals
- Moving active KV cache or model layers to host RAM.
- Increasing `parallel` above 1.
- Changing context size, KV quantization, model weights, sampling, or speculative decoding.
- Inventing a benchmark workload when none is provided.

## Change Envelope
- Target: prompt-cache state lifecycle in canonical llama.cpp, its nearest server tests, the pinned runtime image, `/home/bench/llama/docker-compose.yml`, `/home/bench/llama/models.ini`, and control-plane documentation.
- Expected source symbols: `server_prompt_cache::load`, LRU slot selection/clearing, prompt-cache allocation/save checkpoint state, and focused server tests.
- Allowed artifacts: one isolated worktree, source commits, one uniquely tagged image, bounded build/test logs, runtime config edits, and documentation.
- Forbidden artifacts: model changes, secrets, schema/services, unrelated refactors, and changes to `dflash-tensor-b10808`.
- User budget: iterative implementation, image build, service recreation, commits, and pushes are approved.

## Current Checkpoint
- Closes: R5.
- Smallest next action: Obtain one representative workload from the user before any comparison.
- Expected evidence: A supplied workload unlocks identical cold/warm measurements.
- Stop or replan if: No workload is supplied; remain blocked and do not invent one.

## Current State
- Resolved: R1-R4 and R6 verified.
- Last relevant evidence: The healthy runtime uses image `llama.cpp-gfx906:prompt-cache-bfc4fc37`, `cache-ram = 32768`, `parallel = 1`, and one 200k-token slot. Canonical and remote source `master` are at `bfc4fc37`; `dflash-tensor-b10808` remains exactly `3881d69861033cb1aa88fd6723b2f9537b6dcb53`.
- Blocker: R5 needs one user-provided workload for the identical cold/warm comparison.
- Next: Request the workload and stop.

## Material Decisions
- 2026-09-02: Keep the active KV cache in VRAM and preserve the single 200k-token slot; host RAM is used only for the server prompt cache.
- 2026-09-02: Start with a bounded 32 GiB cache rather than attempting to occupy all free RAM.

## Checkpoint History
- 2026-09-02: RECON confirmed the default 8 GiB host cache, one slot, near-full VRAM, and the unpatched stale-LRU path in the pinned runtime.
- 2026-09-02: R1 verified; the upstream regression failed on the old source, passed after the exact PR #27624 backport, and source commit `f36b12d0` was pushed to canonical `origin/master`.
- 2026-09-02: R2 verified; prompt-cache entries no longer copy session checkpoints, focused tests passed, and source commit `bfc4fc37` was pushed to canonical `origin/master`.
- 2026-09-02: R3 verified; canonical `Dockerfile-build-llama` produced pinned image `llama.cpp-gfx906:prompt-cache-bfc4fc37`, which reports build 10821 / commit `bfc4fc37` and exposes `--cache-ram`.
- 2026-09-02: R4 verified; the idle service was recreated with the pinned image and 32768 MiB prompt-cache limit, then passed compose, health, startup, memory, PSI, and GPU checks.
- 2026-09-02: R5 blocked only on the missing user-provided workload; no benchmark was invented.

## Completion
- Resolved outcomes:
- Commands and artifacts:
- Constraint and diff-scope check:
- Final status:
