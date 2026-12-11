# Goal: Vocab-sharded chained MTP head

Status: complete
Source: user instruction in this session
Last updated: 2026-09-03

## Objective
Replace the mirrored chained-MTP output head with a correctly prefix-sharded two-GPU head, device-side global selection, and measured evidence against the current production path.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: Chained MTP runs with `LLAMA_META_MIRROR_OUTPUT=0` and an evenly sharded `LLAMA_SPEC_CHAIN_SUB=98304` prefix.
  - Source: “Заменить mirrored output head на vocab-sharded MTP head”; “реализовать полностью”.
  - Acceptance: each rank computes its correct contiguous half of global token IDs 0..98303 without a full output-head copy.
  - Primary evidence: exact-model load plus traced rank-local projection ranges.
  - Status: verified
  - Evidence: segmented loader state `{98304,1},{150016,1}` packs 49152 prefix rows per rank: rank 0 owns IDs 0..49151 and rank 1 owns 49152..98303. The exact model loaded and generated with mirror disabled; peak VRAM fell by 495.07/495.41 MiB on ranks 0/1.
- R2: Every chained step selects and broadcasts one deterministic global top-1 ID entirely inside the device/backend path.
  - Source: “device-side TP2 maxloc”; “deterministic tie-break”; “broadcast выбранного ID”.
  - Acceptance: max logit wins, equal logits choose the lowest global ID, non-finite input fails closed, and the selected ID feeds the next row without a host round trip.
  - Primary evidence: focused backend correctness test plus deterministic exact-model chain run.
  - Status: verified
  - Evidence: `test_tp_top1` passed on CPU and ROCm0, including a cross-rank equal-logit tie resolved to the lower global ID; the full ROCm0 suite passed 13729/13729. Rank finite flags make selection emit a rejected NaN status on non-finite input. Three exact-model runs matched mirrored output and acceptance exactly, with host draft sampling at zero.
- R3: Positive `p_min` retains a correct distributed probability path.
  - Source: “При ненулевом p_min потребуется ещё distributed logsumexp”.
  - Acceptance: global max and normalized sum cover both vocabulary shards and preserve threshold behavior.
  - Primary evidence: focused two-rank reduction test and mirror/sharded `p_min>0` comparison.
  - Status: verified
  - Evidence: the focused probability-mode backend test passed, and an exact-model `p_min=0.1` mirror/sharded smoke returned HTTP 200 with identical 136-token output hash `9310d680...dced704` and identical acceptance 100/105.
- R4: The implementation is committed, pushed, and available as a pinned canonical image.
  - Source: “коммиты”.
  - Acceptance: canonical `master` and `origin/master` match the tested commit; image reports that commit.
  - Primary evidence: Git refs, immutable image ID, and `llama-server --version`.
  - Status: verified
  - Evidence: commits `0f7b06d7` and `888c6d43` are on canonical and `origin/master` at `888c6d43cbf71806aaeb155059c4d0604c51ce76`. Image `llama.cpp-gfx906:mtp-sharded-888c6d43` is `sha256:0b6250632992e19c8740c1351910172023658e3293f6f6d6d529a8d396773172` and reports build 10829 / commit `888c6d43`.
- R5: Identical before/after benchmarks quantify speed, memory, and correctness, then production is restored.
  - Source: “провести A/B сравнение бенчмарки и сделать замеры до после”.
  - Acceptance: same request and runtime settings report TG, draft time, prompt rate, acceptance, output hash, VRAM, RAM, swap/PSI, and final healthy production state.
  - Primary evidence: three-run mirror versus sharded result table and runtime checks.
  - Status: verified
  - Evidence: request SHA-256 `71cf5e2caa215167ff83fc081d5a6c8aad07a50896a1f6aa287a37aa471cbec4`, 28998 prompt tokens and 2048 generated tokens, three runs per mode on the same binary. Median TG was 42.28 -> 44.82 tok/s (+6.01%), draft time 7859.55 -> 6220.32 ms (-20.86%), warm wall 48.92 -> 46.13 s (-5.71%), and cold prompt rate 381.37 -> 382.02 tok/s (+0.17%). All six outputs and per-run acceptance counts matched. Swap and memory PSI stayed zero. Production was restored healthy on `gfx906-dpp-b641882e` with restart count zero.
- R6: Production runs the tested vocab-sharded image after explicit rollout approval.
  - Source: “образ смени на новый в прод композе”.
  - Acceptance: authoritative Compose uses the pinned image with sharded head enabled and output mirroring disabled; health and an authenticated smoke request pass.
  - Primary evidence: Compose state, container environment, health, smoke output, logs, and GPU state.
  - Status: verified
  - Evidence: production uses `mtp-sharded-888c6d43` with `LLAMA_SPEC_SHARDED_HEAD=1` and `LLAMA_META_MIRROR_OUTPUT=0`. Health and the authenticated 136-token smoke returned HTTP 200 with hash `9310d680...dced704`, acceptance 100/105, restart count zero, idle GPUs, zero swap, and zero memory PSI.

### Constraints
- C1: Preserve `dflash-tensor-b10808` exactly.
- C2: Keep current `n-max=3`, chain, SUB, model, KV/cache, and workload identical across A/B.
- C3: Output projection is Q6_K; no Q4_0-only implementation may be presented as active.
- C4: Check idle before every approved disruptive model run and restore production after testing.

### Non-goals
- Scheduler-pool, unrelated meta scheduling, DPP, KV, model, cache, or sampling-policy changes.

## Change Envelope
- Target: Qwen35 chained output projection, prefix tensor placement, two-rank maxloc/broadcast, and distributed logsumexp.
- Expected paths: model loading/tensor placement, `src/models/qwen35.cpp`, meta backend communication, narrowly required GGML backend op code, and focused tests.
- Allowed: one current-purpose internal primitive and exact-model candidate image.
- Forbidden: full output mirroring in the candidate, host round trips between chained rows, new dependency/service/state, or unrelated backend refactors.
- User or harness budget: iterate through implementation and benchmarks; report a before/after table.

## Current Checkpoint
- Closes: R1-R6.
- Smallest next action: none; closure check passed.
- Expected evidence: recorded above.
- Stop or replan if: not applicable.

## Current State
- Resolved: all required outcomes.
- Last relevant evidence: final image smoke returned HTTP 200 with the expected hash and 100/105 accepted drafts; production restoration is healthy.
- Blocker: none.
- Next: none.

## Material Decisions
- 2026-09-03: Treat the exact output head as Q6_K, not Q4_0.
- 2026-09-03: Full-vocabulary equal sharding is not an acceptable substitute for the configured 98304-token prefix.
- 2026-09-03: Use segmented full-head storage so each rank owns half of both the prefix and remainder without another persistent tensor.
- 2026-09-03: Compare mirror and sharded modes on the same candidate binary; keep production unchanged after testing.
- 2026-09-03: A later explicit user instruction approved production rollout of the tested image.

## Checkpoint History
- 2026-09-03: RECON proved output mirroring is currently required and identified the prefix-mapping and maxloc/logsumexp gaps.
- 2026-09-03: Added CPU/HIP rank-slotted top-1 statistics and selection; focused and full ROCm0 backend tests passed.
- 2026-09-03: Integrated segmented output-head placement, capture-safe SUM all-reduce, async target-logit reconstruction, and Qwen35 chaining; exact-model mirror/sharded and positive-`p_min` checks matched.
- 2026-09-03: Three-run A/B measured +6.01% median TG and about 495 MiB less peak VRAM per GPU; built and smoked the canonical pinned image, then restored production.
- 2026-09-03: Switched authoritative Compose to the pinned sharded-head image, disabled output mirroring, and passed production health and authenticated smoke checks.

## Completion
- Resolved outcomes: R1-R6 verified.
- Commands and artifacts: CPU Release build; focused CPU/ROCm0 top-1 tests; full ROCm0 backend suite 13729/13729; exact-model `p_min=0` and `p_min=0.1` comparisons; three-run A/B; canonical image and runtime smoke.
- Constraint and diff-scope check: `n-max=3`, SUB98304, model/KV/cache/workload stayed fixed; no scheduler, sampling-policy, KV, or production config change; `dflash-tensor-b10808` remains `3881d69861033cb1aa88fd6723b2f9537b6dcb53`.
- Final status: complete; tested image is deployed in production.
