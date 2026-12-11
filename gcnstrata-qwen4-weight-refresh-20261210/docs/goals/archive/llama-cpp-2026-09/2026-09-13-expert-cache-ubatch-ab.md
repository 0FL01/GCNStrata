# Goal: expert-cache 128 + ubatch 2048 A/B (16k/48k)

Status: active
Source: latest user instruction 2026-09-13: "обнови тестовый набор тестить будем 16к и 48к ... выкинуть и зафиксируй"
Last updated: 2026-09-13

## Objective
Use the fixed 16k and 48k token fixtures for the next A/B qualification of the expert-cache, ubatch, and tensor-split hypotheses; keep the obsolete longer fixture out of the active test set and record the decisions.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: H1 measured (`moe-expert-cache` 112 vs 128)
  - Source: earlier user instruction to test `moe-expert-cache 112 → 128`.
  - Acceptance: compare pp/tg/draft acceptance on identical 16k and 48k fixtures; retain or reject 128 with the measured decision.
  - Primary evidence: per-arm raw JSON/logs and a summary in `/home/bench/llama-backups/20260913-expertcache-ubatch-ab/`.
  - Status: pending
  - Evidence: previous 16k-only round rejected 128 as noise; 48k must be measured under this amended fixture contract.
- R2: H2 measured (`ubatch` 1024 vs 2048)
  - Source: earlier user instruction to test `ubatch 1024 → 2048`; latest user decision: "ставь 1536 PP, ибо +18% выговнее, 3% потери TG не критично".
  - Acceptance: compare pp/tg/draft acceptance on identical 16k and 48k fixtures; retain the accepted PP-oriented intermediate when the user explicitly accepts its TG trade-off.
  - Primary evidence: per-arm raw JSON/logs and a summary in the same artifact directory.
  - Status: verified
  - Evidence: `candidate1536-summary.json`: effective `batch/ubatch=1536/1536` improved PP by 18.08% at 16k and 17.10% at 48k; TG changed by -3.23% and +0.19%, respectively. The user explicitly accepted the 16k trade-off; runtime confirmed `n_batch=n_ubatch=1536` and the profile was deployed. The earlier effective 2048 arm also improved PP but regressed TG and remains rejected.
- R3: tensor-split placement decision
  - Source: earlier user instruction to rebalance `tensor-split` and then test.
  - Acceptance: compare pp/tg/draft acceptance on identical 16k and 48k fixtures and record VRAM balance; keep the best validated placement.
  - Primary evidence: per-arm summary plus `rocm-smi` snapshots.
  - Status: pending
  - Evidence: prior 16k-only round accepted `tensor-split=1.7,1`; 48k requalification remains pending.
- R4: active fixture set updated and fixed
  - Source: latest user instruction to test 16k and 48k and remove the obsolete fixture.
  - Acceptance: artifact directory contains exact 16384- and 49152-token requests, runner scripts iterate only those values, and no obsolete-fixture artifact remains there.
  - Primary evidence: `fixture-manifest.json`, `request-16384.json`, `request-49152.json`, `run-arm.sh`, `run-arm-16-48.sh`, and directory check.
  - Status: verified
  - Evidence: manifest records 16384/49152 tokens with seed 4242; all obsolete-fixture files and request were removed from the active artifact directory; scripts now iterate `16384 49152`.

### Constraints
- C1: disruptive restarts only on idle slot + GPU use 0% (check `/slots?model=current` + `rocm-smi --showuse` before each recreate).
- C2: one variable per A/B arm; if a runtime cap makes a requested value ineffective, record that fact and test the smallest effective prerequisite separately.
- C3: never print/copy `.env`; NVMe RO bind and image pin unchanged.
- C4: service must end healthy (`current loaded`, health ok, idle slot) on the decided config.

### Non-goals
- Any new draft-device placement, expert-cache size above 128, context-size change, graphs change, sampling change, or source/image change.

## Change Envelope
- Target: pp/tg of `Qwen3.8-Flash-Next-Uncensored-Q3_K_L` + its Uncensored MTP draft, with the current 131072 context and q4_0 KV.
- Expected paths: `/home/bench/llama/models.ini`, this goal document, and test artifacts under `/home/bench/llama-backups/20260913-expertcache-ubatch-ab/`.
- Allowed: fixture/runner updates, preset edits for the frozen hypotheses, container recreates, and local `/completion` benchmark POSTs.
- Forbidden: model-weight changes, source/image changes, `.env` exposure, and changes to unrelated historical goal artifacts.
- Budget: 3 repetitions per arm at each of 16k and 48k; no longer-context arm in the active set.

## Current Checkpoint
- Closes: R2
- Smallest next action: none in the approved 1536 A/B window; R1/R3 remain separate pending requalification outcomes.
- Expected evidence: `candidate1536-summary.json`, raw `baseline1024-*`/`candidate1536-*` runs, and final health/config checks.
- Stop or replan if: slot busy, a restart/load gate fails, or a fixture does not report the requested prompt length.

## Current State
- Resolved: fixture set and runners updated; R2 baseline/candidate A/B completed on both active fixtures; final live service uses 1536/1536 by explicit user decision.
- Last relevant evidence: `candidate1536-summary.json`; fixture-manifest SHA256s: 16k `37d19eae0827d9babe030a4fb2aac7f834f3f45195784a82f844ff57f9353ee2`, 48k `d291b6f11de3ced0fdc5f3f8929d497f66e0836c135a845ab8829b9aef6b125f`.
- Blocker: none.
- Next: 16k/48k A/B requalification.

## Material Decisions
- 2026-09-13: active fixture contract changed from the previous set to exactly 16384 and 49152 prompt tokens; superseded fixture and its active-round artifacts were removed.
- 2026-09-13: retain exact token-array prefixes from the established 16k workload; the 48k fixture is the 49152-token prefix with the same seed, output window, and request parameters.
- 2026-09-13: keep the prior live placement (`tensor-split=1.7,1`, cache112) and use batch/ubatch1536 after the user's explicit acceptance of the measured TG trade-off.
- 2026-09-13: effective 1536/1536 arm loaded successfully; PP rose on both fixtures while 16k TG fell 3.23%, then the user explicitly accepted that trade-off for PP priority.

## Checkpoint History
- 2026-09-13: prior hypothesis round completed; tensor-split 1.7,1 was the adopted placement, cache128 and effective ubatch2048 were rejected.
- 2026-09-13: user amended the test set; active artifacts were replaced with exact 16k/48k fixtures and the runners were updated accordingly.
- 2026-09-13: 3×3 A/B completed for 1024/1024 vs 1536/1536 on 16k and 48k; user accepted the PP-priority candidate despite the 16k TG regression, and final health/config gates passed.

## Completion
- Resolved outcomes: R2 and R4 verified; R1/R3 await separate amended 16k/48k measurements.
- Commands and artifacts: baseline/candidate A/B completed with 3 repetitions per arm and fixture; `candidate1536-summary.json`, raw runs, manifest, and final preset snapshot are recorded above.
- Constraint and diff-scope check: image/model/secret unchanged; accepted candidate is deployed; final live preset is `batch/ubatch=1536/1536` with `tensor-split=1.7,1` and cache112.
- Final status: active
