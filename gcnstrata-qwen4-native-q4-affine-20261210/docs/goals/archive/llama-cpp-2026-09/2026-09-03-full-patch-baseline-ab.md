# Goal: Full patch-stack baseline A/B

Status: complete
Source: user instruction in this session
Last updated: 2026-09-03

## Objective
Build commit `5dc6c8dd8b7c66a91f73847150752aa3707915ac` and measure it against current `master` with one identical controlled workload.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: The historical baseline is available as a pinned image built from the requested commit.
  - Source: “Собери образ с данным коммитом `5dc6c8dd...`”.
  - Acceptance: the image reports commit `5dc6c8dd` and uses the historical canonical Dockerfile content.
  - Primary evidence: immutable image ID and `llama-server --version`.
  - Status: verified
  - Evidence: image `llama.cpp-gfx906:baseline-5dc6c8dd` is `sha256:3c080fd283fdcb49b787bffe1436acaf0738e41518bd3aecc1e394e2c1c246d4` and reports build 10818 / commit `5dc6c8dd`; its historical Dockerfile hashes identically to the current canonical Dockerfile.
- R2: Baseline and current `master` are compared on identical settings and request data.
  - Source: “сравни с последним ... head master”; “цель оценить сразу до/после патчей”.
  - Acceptance: three runs per image report median TG, generation and draft time, draft ms/token, warm/cold wall time, cold prompt rate, peak VRAM, swap/PSI, acceptance, and deterministic output hashes.
  - Primary evidence: one before/after result table from the isolated A/B harness.
  - Status: verified
  - Evidence: request SHA-256 `c121dee53f63580378f644063d0da5f1f1e87f6638ea5db624678603eb032268`, 38823 prompt and 2048 generated tokens, ran three times per image. Median TG was 39.46 -> 41.41 tok/s (+4.94%), generation 51.869 -> 49.435 s (-4.69%), draft 8.782 -> 7.098 s (-19.17%), draft cost 5.019 -> 4.168 ms/token (-16.96%), warm wall 52.366 -> 49.993 s (-4.53%), and cold prompt rate 366.99 -> 366.61 tok/s (-0.10%). Peak VRAM changed by only +19.41/+18.98 MiB. Swap and memory PSI remained zero. Each image produced one stable hash across all three runs; hashes differ across images as expected from the accepted DPP reduction-order change.
- R3: Production is restored to the current pinned image after the benchmark.
  - Source: current production invariant.
  - Acceptance: Compose runs `mtp-sharded-888c6d43`; health, restart count, GPU state, swap, and memory PSI are normal.
  - Primary evidence: Compose/runtime checks after cleanup.
  - Status: verified
  - Evidence: authoritative Compose is back on `llama.cpp-gfx906:mtp-sharded-888c6d43`; health is OK, restart count is zero, both GPUs are idle and healthy, swap is unused, and memory PSI is zero.

### Constraints
- C1: Preserve `dflash-tensor-b10808` exactly at `3881d69861033cb1aa88fd6723b2f9537b6dcb53`.
- C2: Keep model, request, seed, sampling, `n-max=3`, context, KV/cache, tensor split, and hardware clocks identical across A/B.
- C3: Do not print or persist the API secret.
- C4: Check idle before disruption and restore production after testing.

### Non-goals
- Source edits, retuning, production image changes, or attributing gain to individual commits.

## Change Envelope
- Target: isolated historical worktree/image, temporary benchmark artifacts, and this result record.
- Expected paths: `/home/bench/src/mx-llama.cpp-baseline-5dc6c8dd`, Docker images, temporary `/tmp` benchmark files, this goal, and `INFRASTRUCTURE.md`.
- Allowed: the historical `Dockerfile.dflash-tensor`, whose content is byte-identical to current `Dockerfile-build-llama`.
- Forbidden: model/config/source mutation or leaving production stopped.

## Current Checkpoint
- Closes: R1-R3.
- Smallest next action: none; closure check passed.
- Expected evidence: recorded above.
- Stop or replan if: not applicable.

## Current State
- Resolved: R1-R3.
- Last relevant evidence: direct post-benchmark checks confirmed current production health, restart count zero, idle GPUs, and no swap or memory pressure.
- Blocker: none.
- Next: none.

## Material Decisions
- 2026-09-03: Pass the same environment and model preset to both images; unsupported post-baseline optimization variables are inert in the historical binary.
- 2026-09-03: Require determinism within each image, not an identical hash across images, because the accepted DPP patch changes floating reduction order.

## Checkpoint History
- 2026-09-03: Verified the requested commit, exact patch range, current production image, and Dockerfile equivalence.
- 2026-09-03: Built and pinned the historical baseline image from its byte-identical canonical Dockerfile.
- 2026-09-03: Completed three runs per image. Head improved median TG by 4.94% and normalized draft cost by 16.96%; output was deterministic within each image.
- 2026-09-03: Restored production. The harness cleanup probe reported a pipefail/SIGPIPE false-negative, while direct Compose, health, log, GPU, swap, and PSI checks all passed.

## Completion
- Resolved outcomes: R1-R3 verified.
- Commands and artifacts: pinned build 10818 / `5dc6c8dd`; three-run isolated A/B against build 10829 / `888c6d43`; direct production checks.
- Constraint and diff-scope check: identical request, model preset, environment, hardware, and clocks; no source, model, runtime config, or production image change; preserved branch unchanged.
- Final status: complete; historical image retained and production restored to current head.
