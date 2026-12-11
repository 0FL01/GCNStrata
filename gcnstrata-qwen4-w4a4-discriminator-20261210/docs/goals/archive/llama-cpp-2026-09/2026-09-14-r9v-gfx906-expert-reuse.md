# Goal: Qualify R9V expert reuse and memory hypotheses on gfx906

Status: complete
Source: user's R9V → gfx906 / llama.cpp context pack and instruction to form a new goal, preserve the plan as a backup, and iteratively verify the hypotheses in practice
Last updated: 2026-09-15

## Objective

Iteratively determine, using the exact benchmark host Qwen3.8-Flash-Next MTP2 workload and guarded runtime changes, whether the explicitly scoped R9V-derived GPU expert-weight reuse hypothesis is eligible, correct, and materially beneficial, and whether the conditional host-memory diagnostics expose a concrete loading-lifetime issue. Preserve the accepted deployment contract, reject unsupported donor-port assumptions, archive evidence for every verdict, and finish with the pinned production runtime restored and verified.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes

- R1: Establish accepted A and donor/source identity, then perform non-invasive eligibility tracing for the target verify batch3 expert-reuse hypothesis.
  - Source: handoff §§1, 1.1, 3, 4, and 5.4.
  - Acceptance: `identity.json` and `eligibility.json` record actual source/image/config, donor identities, compiler/HIP/BDF facts, actual target calls 1–3, non-dummy repeat histograms, supported quant/projection/device eligibility, route identities, dependency timing, and a correctly denominated theoretical byte ceiling; diagnostic reads use actual producers and introduce no timing instrumentation into the timing binary. Close R1 without a kernel when eligible work is negligible or no critical-path opportunity is evidenced.
  - Primary evidence: guarded diagnostic artifacts under the remote backup directory and the exact commands/source identities used to produce them.
  - Status: verified
  - Evidence: `identity.json` records the live accepted A at source commit `62d3068d82683d9a6c966eb318af7669a70771f1`, master, pinned image `sha256:be4163bc3aa149f04ca66c95b207d159f1210f955d5878efd6e8f35a939c26d9`, two gfx906 devices, BDFs `0000:05:00.0` and `0000:08:00.0`, and donor pins from the supplied primary sources. The live service is loaded/healthy/idle with the accepted current `1536/1536` batch profile, cache112, inserts2, and split1.7,1. The handoff's b/ub1024 is stale relative to the explicit prior accepted runtime; no reset was made. Donor runtime was not installed or executed. The MMVQ source review confirms the live multi-token branch is the dedicated `mul_mat_vec_q_moe` path. The first exact 16k native diagnostic fixture captured 34,416 MMVQ records: 30,528 batch3 and 3,888 batch2, across q3_K/q5_1 on both devices; it recorded 717,546 non-dummy route occurrences and a conservative 27.57% requested packed-byte ceiling after dummy exclusion. The diagnostic output matched the historical pinned reference in its first run, but the same exact current A produced two reproducible state/order variants differing at generated token 64; `r1-16k-reproducibility.json` records the comparison matrix. Candidate and controls matched the fresh-current-A variant, so the old response cannot be used as the sole correctness oracle. The observed cache types are q3_K/q5_1 rather than the donor's ready IQ4_NL/IQ4_XS/Q8_0 dispatchers. The bounded canonical q3_K candidate was tested and archived as a separate correctness-failing outcome; no optimization is adopted.

  - Evidence addendum: `eligibility-16k.json` and the retained trace establish the required non-invasive eligibility barrier, with diagnostic readback explicitly excluded from timing evidence. The bounded q3_K candidate was tested only in the isolated image and is not adopted.

- R2: Implement and analyze the separate Normal-zone/ownership loading-memory diagnostic.
  - Source: handoff §6 and required return item 5.
  - Acceptance: a phase/timestamped memory timeline records the specified host Normal-zone, `/proc/meminfo`, swap/fault/PSI/cgroup, BDF-bound VRAM, and live pinned-owner/lifetime fields where available, with missing fields represented as missing data. Verdict is either a reproducible correlation of a loading step with pressure/lifetime peak or an evidence-backed absence of the proposed mechanism; no TG performance claim or host tuning is made.
  - Primary evidence: `memory-timeline.json`/ledger and its collection log under the remote backup directory, plus the final R2 verdict.
  - Status: verified
  - Evidence: `r2-memory-summary.json`, `memory-timeline.json`, `memory-timeline-v2.jsonl`, and `memory-ledger.json` record 946 one-second external samples across pre-stop, guarded reclaim, load allocation, shard read/materialization, first request, PP, warm, cancellation/restore, post-stop reclaim, and final restore. During shard materialization and final restore, Normal free fell to 153,829,376 and 140,910,592 bytes respectively, below the ~297 MiB Normal high watermark; MemAvailable fell to 2.82/2.92 GiB and Shmem reached ~95 GiB. Post-stop reclaim returned MemAvailable to ~118.5 GiB, Normal free to ~97 GiB, and Shmem to ~0.04 GiB. The corrected cycle had no GPU fault. This is a reproducible loading-pressure correlation only: no TG claim was made, and direct HIP pinned-owner/lifetime APIs were not exposed.

- R3: If and only if R2 identifies a concrete duplicate or rounded pinned allocation, qualify one narrow memory-only loading-lifetime change.
  - Source: handoff §7 and required return item 5.
  - Acceptance: trace selects the actual owning site; one isolated patch preserves bytes, outputs, DIO, canonical host-weight lifetime safety, asynchronous completion ordering, and warm behavior while meeting a predeclared peak-live/pinned or loading-pressure criterion. If R2 does not establish such a finding, close R3 `not_applicable` without changing code.
  - Primary evidence: ownership ledger, minimal source diff if attempted, load/restore correctness and memory evidence, and guarded rollback.
  - Status: not_applicable
  - Evidence: R2 recorded `VmPin=0`, `VmLck=0`, and system `Mlocked=0`; `/proc` smaps detail, cgroup memory fields, and a direct HIP pinned-owner/lifetime API were unavailable. The pressure event therefore does not prove a duplicate or rounded pinned allocation at an owning site. No R3 source patch was written; the condition for opening R3 was not met.

- R4: If R1 is eligible, qualify the bounded batch3 reuse candidate through exact numerical/runtime gates and preregistered ABBA; otherwise close it with the evidence-backed negative verdict required by the handoff.
  - Source: handoff §§5.5–5.8, 9, and 10.
  - Acceptance: any candidate is limited to the selected supported quant/projection and cache-marked `MUL_MAT_ID` boundary, preserves canonical GGML F32/wave64 arithmetic, falls back safely for all other cases, and passes required fixture/model/MTP/API/state/fusion gates before timing. The primary endpoint remains 16k warm TG with 64k as regression/secondary; accepted performance requires approximately +2% repeatable warm TG with correctness and resource safety. A failed or below-threshold candidate is archived, rolled back, and not expanded merely to seek a positive result.
  - Primary evidence: minimal source commit/diff, CPU coverage tests, HIP bit comparisons, candidate provenance, `blocks.json`, paired timing summary, route/upload/hit counts, VRAM/RAM/swap/resource statistics, and rollback proof.
  - Status: verified
  - Evidence: `r1-candidate-verdict.json`, `r1-abba-16k-comparison.json`, `blocks.json`, `r1-candidate-q3k.patch`, the nine-case CPU route-plan test, and candidate image provenance close the bounded candidate. A complete B1 candidate block matched pinned A2 exactly for cold, warm1, and warm2. A complete repeated B2 candidate block then mismatched pinned A3 at generated token index 18 for cold, warm1, and warm2 (`3442` versus `283`), while A2 and A3 matched exactly. A1 also exposed a pinned-A ROCm checkpoint-restore fault during warm2. Therefore the candidate is `CORRECTNESS-FAIL`; no timing qualification, expansion, or adoption is permitted. The pinned image was restored.

- R5: Return a complete verdict package and leave the accepted production service unchanged/restored.
  - Source: handoff §§9–10 and the user's request for iterative practical verification.
  - Acceptance: `identity.json`, `eligibility.json`, R1 candidate/coverage artifacts when applicable, `blocks.json`, R2/R3 memory artifacts, per-hypothesis verdicts with stop reasons, and the full verbatim plan backup are present; production is on the accepted pinned image/config, healthy, idle, and the canonical/protected source state is preserved.
  - Primary evidence: final runtime/health/config/VRAM checks, clean source/worktree checks, artifact listing/hashes, and this document's completion section.
  - Status: verified
  - Evidence: Final checks passed with pinned image `sha256:be4163bc3aa149f04ca66c95b207d159f1210f955d5878efd6e8f35a939c26d9`, health `{"status":"ok"}`, model `current=loaded`, slot `0` idle at `n_ctx=131072`, and both GPUs at 0% use. `docker compose config -q` passed; production preset retained batch/ubatch 1536/1536, cache112, and tensor-split 1.7,1. Canonical and isolated worktrees are clean; final logs contain no fault markers; required JSON artifacts parse.

### Constraints

- C1: Preserve the actual accepted benchmark host source/image/model/runtime identity; do not reset to stale donor metadata, alter model weights, or adopt R9V's vLLM/GGUF/HIP runtime.
- C2: Preserve 2×gfx906 16 GiB layer-split deployment, MTP2/draft, ctx131072, parallel1, q4_0 K/V, DIO/NVMe bind, ranked112/inserts2, dummy-skip, no-indexer-V, production fusions, and the accepted current batch/ubatch profile; do not mix this goal with the prior pwilkin packet.
- C3: Do not change ROCm/driver/runtime, host/NUMA/PCIe, reset/reboot, protected `dflash-tensor-b10808`, model weights, `.env`, or Docker daemon/containerd state. Never print, copy, or commit secrets.
- C4: Guard every disruptive source-image/runtime transition: verify no active requests, idle slot, GPU use 0%, and the required stop/reclaim memory conditions before deployment; tune one boundary at a time and restore production after each candidate.
- C5: Do not change admission, remap/upload policy, KV, MTP topology/depth, cache policy, DIO, graph mode, global fusion, or host memory policy to manufacture a result. Do not credit dummy/CPU misses or synthetic donor coefficients as reuse.
- C6: Correctness and timing use the exact supplied 16k/64k fixtures, MTP2, greedy/top_k1, seed4242, n_predict512, ignore_eos=true, cold and prefix-reuse routes, ABBA blocks, and the complete API/state/fusion contract. Timing binaries contain no profiler/per-step diagnostics/LD_PRELOAD.

### Non-goals

- Whole R9V source/runtime/image/overlay or any gfx1201/32 GiB/TP2/MTP4 port.
- Donor headline attribution, synthetic 100 tok/s claims, or comparison with the old no-MTP/F16-KV llama.cpp comparator.
- Group16 PP, static expert maps, asymmetric TP, async reserve slots, dense M3/Q8, GDN/HC/MTP4, SSD PLE, global allocator/DIO changes, or other deferred donor families unless the frozen plan explicitly opens them (it does not).
- Repeating already closed pwilkin hypotheses under a new name.

## Change Envelope

- Target: one narrowly selected R9V-derived expert-weight/decode reuse boundary in `ggml/src/ggml-cuda/mmvq.cu`, with private `vecdotq.cuh` support only if required, plus focused coverage tests; separate external memory diagnostics and, only after a concrete R2 finding, one local loading-lifetime patch.
- Expected remote source paths: canonical `/home/bench/src/mx-llama.cpp-b10808` or isolated worktrees under `/home/bench/src/`; preserve protected branch and use guarded candidate images.
- Expected runtime paths: read the exact `/home/bench/llama/docker-compose.yml`, `/home/bench/llama/models.ini`, and `.env` only through secret-safe mechanisms; never modify model weights or expose `.env`; store evidence under `/home/bench/llama-backups/20260914-r9v-gfx906-expert-reuse/`.
- Allowed: source review, donor metadata verification, non-invasive tracing, focused CPU/HIP tests, one candidate at a time, exact fixture runs, guarded deployment/rollback, resource and memory evidence, and source commits/pushes only when a completed source change is qualified by the contract.
- Forbidden: broad cherry-picks, donor runtime installation, protected-branch rewrite, global fusion/allocator changes, unsupported quant/shape claims, intrusive timing instrumentation, unrelated benchmark comparisons, and any new persistent owner or routing policy.
- Budget: use the handoff's exact workload and up to three repetitions per timing arm/block; use paired follow-up only for a documented borderline result. Stop a family on its prescribed negative result.

## Current Checkpoint

- Closes: R1 identity/source review, the first non-invasive 16k eligibility barrier, current-A reproducibility, R4 bounded candidate qualification, R2 memory diagnostics, and conditional R3 resolution.
- Smallest next action: none; all frozen outcomes are resolved.
- Expected evidence: final health/model/slot/config/VRAM checks, clean canonical and isolated worktree state, complete artifact listing/hashes, and completion fields recorded below.
- Stop or replan if: a later independent check contradicts the recorded final production state.

## Current State

- Resolved: the prior pwilkin goal is separate and complete; this R9V packet is preserved verbatim; accepted A identity and donor source pins are recorded; the exact 16k diagnostic route capture, current-A reproducibility check, paired A2/B1 block, repeated B2/A3 failure block, candidate stop decision, corrected R2 memory timeline, and R3 no-trigger decision are complete.
- Last relevant evidence: `/home/bench/llama-backups/20260914-r9v-gfx906-expert-reuse/identity.json`, `eligibility.json`, `eligibility-16k.json`, `r1-16k-correctness.json`, `r1-16k-reproducibility.json`, `r1-abba-16k-comparison.json`, `blocks.json`, `r1-candidate-verdict.json`, `a1-fault-server.log`, `r2-memory-summary.json`, `memory-timeline.json`, `memory-ledger.json`, exact response blocks, and live health/model/slot/GPU checks.
- Blocker: none.
- Next: none within this frozen objective.

## Material Decisions

- 2026-09-14: create a separate goal rather than reopening the completed pwilkin goal; preserve the entire user packet below verbatim.
- 2026-09-14: treat R1 reuse3v2 as a bounded hypothesis, not a ready optimization; donor performance numbers are motivation only.
- 2026-09-14: R3 remains closed unless R2 proves a concrete duplicate/rounded pinned allocation at an actual owning site.
- 2026-09-14: live A is `batch/ubatch=1536/1536`, not the stale handoff's `1024/1024`; the handoff explicitly says to record actual A and not revert later accepted changes.
- 2026-09-14: current source review confirms cache-chain multi-token calls use `mul_mat_vec_q_moe`; reuse grouping will use same-call/device/source-buffer/projection/real slot identity and exclude the explicit dummy slot.
- 2026-09-14: the exact 16k trace captured 34,416 cache-MMVQ records (30,528 batch3), with q3_K/q5_1 only, 717,546 non-dummy routes, extensive cross-token/cross-slot repeats, and a conservative 27.57% requested-byte ceiling. Native diagnostic output matched the pinned reference exactly; the observed q3_K/q5_1 types require a canonical q3_K implementation rather than a donor qtype port.
- 2026-09-14: the first candidate-on 16k response differed from the historical reference at generated token 64, but fresh pinned production A, same-image controls, route-only, and forced-fallback runs all produced the same alternate response. A repeated pinned A also alternated against the first A at token 64; `r1-16k-reproducibility.json` therefore requires paired current-A controls before attributing the mismatch to the candidate.
- 2026-09-15: paired A2/B1 cold+warm1+warm2 outputs matched exactly, but the repeated complete B2 candidate block differed from A3 at generated token 18 in all three requests while A2 and A3 matched. The q3_K candidate is closed `CORRECTNESS-FAIL`; no timing or adoption claim is allowed. A1's pinned-A ROCm checkpoint-restore fault is retained as baseline runtime evidence.
- 2026-09-15: corrected R2 external sampling completed in 946 one-second points. Shard materialization/final restore reproducibly drove Normal free below high and MemAvailable down to ~2.8 GiB while Shmem reached ~95 GiB; post-stop reclaim recovered the pressure. No concrete duplicate/rounded pinned owner was exposed, so R2 is `MEMORY-ONLY` and R3 is `not_applicable` with no code patch.

## Checkpoint History

- 2026-09-14: goal created from the supplied R9V context pack; no benchmark host runtime or source changes made for this goal.
- 2026-09-14: identity barrier completed; the pinned service remained healthy and idle, and the source worktree remained clean.
- 2026-09-14: first 16k diagnostic capture completed in an isolated image. An initial `/v1/completions` request returned HTTP 500 from the proxy and was excluded; the exact native `/completion` retry succeeded, matched reference output, and produced the retained route trace. Production was not left on the diagnostic image.
- 2026-09-14: bounded q3_K candidate built successfully (`sha256:4e89bd1b2f6d81c8dce237690ab22af59e7cad301d7268036eadf90e12e739b1`) and passed the nine-case CPU route-plan test. Its first 16k response was retained; candidate-vs-historical-reference failed at token 64, while same-session current A/control comparisons exposed the same A-level alternate response. No timing or adoption decision was made.
- 2026-09-15: A1 warm2 hit a pinned-A ROCm memory access fault during checkpoint restore and was safely recovered under guard. Clean A2/B1 blocks passed exact paired output comparison; B2/A3 completed but failed at token18 for every route, so R4 was closed `CORRECTNESS-FAIL` and candidate timing/expansion stopped. Pinned A3 was left healthy and idle.
- 2026-09-15: R2 v2 was collected with corrected Normal-zone free parsing, exact first-request/PP/warm/cancellation fixtures, and guarded final restore. The client cancellation timed out while the server completed the task; no new GPU fault occurred. The pinned image was left loaded and idle.
- 2026-09-15: final closure checks passed: production Compose/preset remained accepted, the pinned image was loaded and healthy with idle slot, final GPU use was 0%, canonical and isolated worktrees were clean, and all required JSON artifacts parsed with the recorded verdicts.

## Completion

- Resolved outcomes: R1 verified (identity and non-invasive eligibility), R2 verified with `MEMORY-ONLY` pressure finding, R3 `not_applicable` because no concrete duplicate/rounded pinned owner was proven, R4 verified with candidate verdict `CORRECTNESS-FAIL`, and R5 verified.
- Commands and artifacts: `docker compose config -q`; final health, loaded model, idle slot, and GPU checks; clean canonical/isolated worktree checks; and parsed artifacts under `/home/bench/llama-backups/20260914-r9v-gfx906-expert-reuse/`, including `identity.json`, `eligibility.json`, `blocks.json`, `r1-abba-16k-comparison.json`, `r1-candidate-verdict.json`, `memory-timeline.json`, `memory-ledger.json`, `r2-memory-summary.json`, and `final-r9v-vram.txt`.
- Constraint and diff-scope check: production is on the accepted pinned image/config with model weights, `.env`, DIO/NVMe bind, MTP2 topology, protected branch, canonical source, host/driver/ROCm/NUMA/PCIe/reset state unchanged. Candidate and diagnostic source changes were isolated, archived, reset, and never adopted; no R3 patch was created.
- Final status: complete

## Verbatim Handoff Backup

````text
# R9V → gfx906 / llama.cpp: отдельный контекст-пак проверяющему агенту

Дата исследования: 2026-09-14. Статус: source review и план проверки; на benchmark host в рамках этого исследования ничего не запускалось и не менялось.

## TL;DR

Главный новый кандидат — reuse packed/decode expert weights между одинаковыми expert IDs внутри target verify batch3. В R9V это семейство `reuse3v2`: первый routed occurrence вычисляет несколько независимых выходов, остальные не читают веса. В последнем предоставленном canonical `mul_mat_vec_q_moe` каждый token-warp выполняет dot независимо. Это отличается от dummy-skip и не требует менять admission, uploads, KV или MTP2.

Не переносить R9V целиком. Это vLLM/GGUF/PyTorch/HIP стек для двух 32 GiB gfx1201, с tensor parallelism, собственными BF16 границами и MTP4 в текущем релизном профиле. В benchmark host остаются две 16 GiB gfx906, layer split, F32 outputs существующих GGML операций, Q8_0 sidecar и MTP2. «100 tok/s» не является целевым или ожидаемым результатом порта.

Второе полезное направление — load-memory диагностика: Normal-zone watermarks и фактические lifetime/размеры pinned owners. R9V исправляет конкретный overhead PyTorch pinned allocator; это не доказательство такого же overhead у llama.cpp и не новый pinning-ускоритель.

Гипотезы из предыдущего pwilkin-пака уже проверяются отдельно. Не смешивать их с этим A/B.

## 1. Источники, фиксация версий и границы доверия

Все ссылки ниже — первичные источники. Ключевые source pins, выбранные файлы и типы хэшей также находятся в `source_manifest.json`.

- **S0 — Reddit:** https://www.reddit.com/r/LocalLLaMA/comments/1wfroih/r9v_update_now_100_toks_in_tg_on_qwen38_flash/ . Прочитаны сам пост и доступные комментарии. Headline — около 100 TG tok/s, IQ4_XS, две R9700, 128 GB RAM. Автор описывает исправления crashes/SSD n-gram streaming и отдельно говорит о PP порядка 1.5k. Это заявления автора, не наши измерения.
- **S1 — R9V README, закреплённый снимок:** https://github.com/Dyluhn/R9V/blob/c930b5926a61b582d678967bf0c2853a1d75d5e3/README.md
- **S2 — старый qualification/comparator:** https://github.com/Dyluhn/R9V/blob/c930b5926a61b582d678967bf0c2853a1d75d5e3/docs/qualification/qwen38-ud-iq4-xs-dual-r9700.md
- **S3 — kernel design:** https://github.com/Dyluhn/r9v-gfx1201-kernels/blob/7905d9e0a3323411ef5d6dfb2f356061a9a491e3/tiered_iq_moe_hip/CACHE_DESIGN.md
- **S4 — standalone tiered kernel:** https://github.com/Dyluhn/r9v-gfx1201-kernels/blob/7905d9e0a3323411ef5d6dfb2f356061a9a491e3/tiered_iq_moe_hip/tiered_iq_moe_hip.cu
- **S5 — retained overlay kernel:** https://github.com/Dyluhn/R9V/blob/c930b5926a61b582d678967bf0c2853a1d75d5e3/runtimes/qwen38-flash-next-gfx1201-v1/retained-mtp4/kernels/tiered_iq_moe_hip.cu
- **S6 — CPU route-plan tests:** https://github.com/Dyluhn/r9v-gfx1201-kernels/blob/7905d9e0a3323411ef5d6dfb2f356061a9a491e3/tiered_iq_moe_hip/test_reuse_plan.py
- **S7 — canonical MMVQ:** https://github.com/0FL01/mx-llama.cpp/blob/62d3068d82683d9a6c966eb318af7669a70771f1/ggml/src/ggml-cuda/mmvq.cu
- **S8 — host pressure:** https://github.com/Dyluhn/R9V/blob/c930b5926a61b582d678967bf0c2853a1d75d5e3/tools/host_pressure.py
- **S9 — exact cold owner:** https://github.com/Dyluhn/R9V/blob/c930b5926a61b582d678967bf0c2853a1d75d5e3/runtimes/qwen38-flash-next-gfx1201-v1/retained-mtp4/python/vllm_gguf_plugin/quantization/params.py
- **S10 — retained provenance:** https://github.com/Dyluhn/R9V/blob/c930b5926a61b582d678967bf0c2853a1d75d5e3/runtimes/qwen38-flash-next-gfx1201-v1/retained-mtp4/PROVENANCE.json
- **S11 — overlay assembly:** https://github.com/Dyluhn/R9V/blob/c930b5926a61b582d678967bf0c2853a1d75d5e3/docker/Dockerfile.retained-mtp4
- **S12 — exact-host image delta:** https://github.com/Dyluhn/R9V/blob/c930b5926a61b582d678967bf0c2853a1d75d5e3/docker/Dockerfile.exact-cold-host
- **S13 — legacy MTP2 profile:** https://github.com/Dyluhn/R9V/blob/c930b5926a61b582d678967bf0c2853a1d75d5e3/profiles/qwen38-flash-next/dual-r9700/profile.env
- **S14 — runtime descriptor:** https://github.com/Dyluhn/R9V/blob/c930b5926a61b582d678967bf0c2853a1d75d5e3/runtimes/qwen38-flash-next-gfx1201-mtp4-v2/runtime.json
- **S15 — GDN donor:** https://github.com/Dyluhn/r9v-gfx1201-kernels/blob/7905d9e0a3323411ef5d6dfb2f356061a9a491e3/fused_gdn_mtp_hip/fused_gdn_mtp_hip.cu
- **S16 — startup master/compaction lifetime:** https://github.com/Dyluhn/vllm-gguf-plugin/blob/d378a252e44fb6320642e2ef367173d2a0e98059/vllm_gguf_plugin/quantization/tiered_experts.py

### 1.1 Не смешивать четыре уровня source identity

R9V parent checkout: `c930b5926a61b582d678967bf0c2853a1d75d5e3`.

Gitlinks, прочитанные в этом parent:

```text
vendor/vllm
  Dyluhn/vllm
  9ec060c402ed15fbeb1dbd2714615261b63dda12
vendor/vllm-gguf-plugin
  Dyluhn/vllm-gguf-plugin
  d378a252e44fb6320642e2ef367173d2a0e98059
kernels/r9v-gfx1201
  Dyluhn/r9v-gfx1201-kernels
  7905d9e0a3323411ef5d6dfb2f356061a9a491e3
```

Однако `runtime.json` S14 записывает другие vLLM/plugin base revisions: `4b20917386dcdfb619ee62ff24c45efeae176fdf` и `09b1199015c6b45de5c13dc4b36857ce27d9b0cd`. Его qualification note также не совпадает по актуальности с поздним README. Это причина сохранять metadata отдельно, а не объявлять все перечисленные версии одним исполняемым build.

Dockerfile S11 собирает kernel overlay и копирует Python overlay поверх site-packages. Таким образом, submodule HEAD не описывает весь релизный runtime. Для этого исследования донор выбран явно: алгоритм S3/S4 и его более поздняя реализация S5; интеграционная среда не переносится.

У S5 Git blob SHA — `b23edd009e2e40b1c768474374fcb078eeaa3b59`. В S10 для curated tiered kernel записан SHA256 `844f29ea53c70d5db31a7db847b948e027a42869321e3f93390ba75141982b42`. Это разные типы идентичности; значение из manifest требует локального `sha256sum` перед использованием. В этом исследовании SHA256 скачанного файла не пересчитывался.

Последние указанные публичные image IDs из README: IQ4 image7 `sha256:46ab688af195643e61322a72b4e7b7fa0999c12299bffb2a4515f8363c59393c`; Q4 `sha256:2e50016cfcc9cd22f15d3f69ccf001e4877236e12ebb4ab458cc9c16caaef9e3`. Они нужны только для атрибуции отчёта, не для запуска на benchmark host.

Статус донора — fork/submodule/retained overlay. Upstream merged status и квалификация gfx906 не установлены. Наличие функции или env не означает, что она была активна во всех опубликованных timing samples.

## 2. Что означает публичная производительность

S1 отделяет headline от проверенных ячеек: IQ4 image7 fixed-prompt reference имеет median 89.45196 TG tok/s с MTP4 и static placement 71/450; Q4 measured ranked placement — 53.431. Это не matched A/B с нашим движком. Полный near-128k prompt 130941 tokens входит в отдельную qualification-проверку; 89.45 нельзя подписывать как TG на заполненных 128k.

В parent snapshot есть новые PP-данные от 2026-09-14: IQ4 989.3 / 982.0 / 968.2 tok/s для 8k/32k/64k; Q4 552.9 / 542.5 / 536.4. Старые PP около 1512 относятся к другой опубликованной конфигурации. Более низкие поздние числа не являются доказанным регрессом конкретного патча: placement и сравниваемые ячейки различаются.

S10 содержит `tg100_qualified: false`, а также fresh-control и rejected-candidate результаты. Поэтому нельзя превратить один ~99.43 control в квалифицированный «100 tok/s» эффект отдельно выбранного kernel.

S2 сравнивал R9V с llama.cpp без MTP, F16 KV, другим b/ub и размещением PLE. Не повторять этот comparator на benchmark host: MTP2 обязателен, а заявленные кратные выигрыши не относятся к текущему ranked112/DIO/q4_0 baseline.

Существенные различия конфигураций: R9700 имеет 32 GiB на карту против наших 16 GiB; R9V использует TP2 и asymmetric static hot/cold placement, наш deployment — layer split и динамический ranked cache. Донорский MTP checkpoint block-FP8 не тождествен нашему GGUF shared Q8_0 sidecar. В его expert kernels output BF16, у проверенного GGML MMVQ output F32. Нельзя снимать архитектурные guards и оставлять эти численные границы незамеченными.

## 3. Неизменяемый контракт benchmark host

Последний предоставленный accepted source — `/home/bench/src/mx-llama.cpp-b10808`, master `62d3068d82683d9a6c966eb318af7669a70771f1`; image `sha256:be4163bc3aa149f04ca66c95b207d159f1210f955d5878efd6e8f35a939c26d9`. Текущий live head мог измениться после новых проверок. Зафиксировать актуальный accepted A; не делать reset на старую точку без причины.

Сохранить:

- 2×gfx906 16 GiB; ROCm0 `0000:05:00.0`, ROCm1 `0000:08:00.0`; Xeon E5-2683 v4, одна NUMA.
- Target UD-Q3_K_XL, исходные три шарда, mixed IQ3_XXS/IQ4_NL/IQ4_XS/Q8_0; shared Q8_0 sidecar.
- MTP2 / draft-mtp, draft ROCm1. Не отключать draft, не менять speculative depth, не отдавать его VRAM cache.
- ctx=131072, parallel=1, layer split, tensor-split=1,1, b/ub=1024, threads=16, FA on.
- q4_0 target/draft K/V, cache-ram=0, DIO/NVMe bind, ranked112/inserts2, dummy-skip и no-indexer-V.
- Graphs-off, production fusion on. Не переносить R9V graph machinery, global fusion-off, static expert catalog или coherence env.

Защищённую dflash-tensor-b10808 не менять. Никаких host reboot, GPU reset и driver/runtime upgrades. Переходы только guarded controller: separate stop, processes gone, Shmem<1GiB, MemAvailable>100GiB, idle GPU и VRAM<512MiB на каждой карте до загрузки следующего image.

Уже известные отрицательные результаты не повторять: frequency admission, inserts4, no-MTP, uniform cache expansion, старые FA/TOP_K/pooling гипотезы без новых данных. Этот пакет не пересматривает pwilkin-пак.

## 4. Ранжированные задания

**R1 — единственная первоочередная GPU-гипотеза:** intra-verify expert weight/decode reuse для GPU-cache MMVQ batch3, F32/wave64.

**R2 — диагностическое дополнение:** host Normal-zone/lifetime ledger для загрузки и пининга. Не throughput-патч.

**R3 — условное memory-only направление:** только при выявленном двойном временном владении/избыточном округлении — один локальный loading-lifetime patch. Не перенос PyTorch allocator и не смена DIO.

Остальные семейства донора — в разделе «Отложить». Не превращать эти три задания в заявление о трёх готовых ускорителях.

## 5. R1: reuse одинакового GPU-cache expert внутри batch3

### 5.1 Доказанное отличие от canonical

S7, примерно строки 785–915:

- `mul_mat_vec_q_moe`: `token_idx = threadIdx.y`;
- `channel_x = ids[channel_dst + token_idx * ids_stride]`;
- отдельный quantized dot и warp reduction для каждого token-warp;
- источник activation включает `channel_y * stride_channel_y + token_idx * stride_col_y`;
- dummy уже пропускает weight loads/dots и сохраняет записи нулей.

S7, около строки1000: при `has_ids && ncols_dst > 1` действительно выбирается dedicated MoE kernel, а не обычный dense `mul_mat_vec_q<..., ncols_dst>`.

Следовательно, в просмотренном исходнике нет явного first-owner reuse между routed occurrences разных токенов. При этом аппаратные L1/L2 могут уже обслуживать повторные чтения. Отсутствие программного reuse не доказывает измеримого HBM-выигрыша.

### 5.2 Механизм R9V

S3/S4: 3 target tokens × top10 = 30 routed occurrences. Для каждого expert первый occurrence становится owner; он вычисляет до трёх отдельных dot outputs с независимыми accumulator/reduction. Остальные owners для этого expert не читают weights. Destination route order сохраняется.

`reuse3` сначала копирует packed block в LDS и ставит две barriers на каждый quant block. `reuse3v2` оставляет decoded lane-owned values в регистрах, без packed-weight LDS и K-loop barriers. Для нашего GPU-cache пути донором считать именно v2, а не повторять заведомо более широкую LDS-версию.

S5 расширяет шаблон параметром `reuse_matches`; `try_launch_tiered_reuse_v2_rows` различает intermediate widths 192/224/320/416/448/640. Поэтому имя reuse3v2 не гарантирует фиксированную тройку в позднем overlay. Для benchmark host всё равно ограничить первую гипотезу batch3.

У standalone design reuse3v2 обозначен default-off; профиль S13 явно выбирает `R9V_TIERED_IQ_MOE_VARIANT=reuse3v2`. Не путать library default, профиль и исполнение конкретного релизного запроса. Индивидуальный доказанный gain v2 на gfx906 отсутствует.

### 5.3 Числа донора — только мотив для измерения

S3: 383 complete MTP2 events, 18384 layer calls, 30 routes → в среднем 21.8347 unique experts; расчёт packed-weight bytes 1.62399 → 1.18423 GiB/pass, около27.08% меньше. Автор прямо называет bandwidth ceilings проекциями, а не measured kernel results.

У нас считать заново и только по реальным GPU-cache routes. CPU misses, mapped dummy и неподдержанные quants нельзя включать в прогноз. H2D/admission bytes от такой оптимизации вообще не должны уменьшаться: policy и uploads сохраняются.

### 5.4 Первый измерительный барьер — до написания kernel

В отдельном диагностическом прогоне снять actual target calls1–3 для fixed16k/64k, включая normal MTP. Для каждого eligible MMVQ сохранить:

```text
call_id, target_or_draft, layer, BDF/device, op_name, quant,
batch, n_used, nrows, ncols, ne[], nb[], ids_stride,
weight-buffer identity, cache generation/snapshot identity,
post-remap IDs per token/slot, original global IDs при наличии,
cache_dummy_id, per-expert packed byte size,
actual selected kernel, duration/dependency endpoints.
```

Идентификаторы брать после actual producer; не повторять прежнюю ошибку раннего readback с другого stream. Любое синхронизирующее чтение — только в диагностике, не в timing.

Одна группа для возможного reuse = тот же MMVQ call, устройство, weight buffer/generation, projection и real expert. Не объединять одинаковые числовые slot IDs из разных слоёв, устройств, поколений cache или calls.

Из расчётов сначала удалить dummy. У него уже нет полезных weight loads. Особенно нельзя получить огромный «reuse gain» из того, что все CPU misses отображены одним dummy ID.

Для calls, где multiplicity expert <=3, theoretical saved bytes равны сумме `(multiplicity-1)*packed_expert_bytes` по реально поддержанным GPU-cache experts. При multiplicity>3 консервативный fallback; не кредитовать такие cases без реализации. Это requested-weight/decode-work upper bound, не измеренный PCIe/HBM трафик.

Нужны: histogram repeat1/2/3/>3, slot permutation across tokens, eligible fraction по quant/projection/device, batch3 частота, kernel/whole-FFN dependency time, upload counters и CPU work. Если доля исчезающе мала — закончить без kernel patch.

Для ориентира: +2% TG при неизменном числе outputs означает около −1.96% времени. Даже идеальное удаление eligible участка меньше этой доли — достаточное основание не запускать большой TG A/B. Не складывать перекрывающиеся event/API суммы как этот участок.

### 5.5 Минимальная граница кода

```text
ggml/src/ggml-cuda/mmvq.cu
  mul_mat_vec_q_moe / mul_mat_vec_q_moe_launch
  или новый private kernel, выбранный рядом с этим dispatcher

ggml/src/ggml-cuda/vecdotq.cuh
  только при необходимости private split «decode once / dot many»
  для одного выбранного quant; не переписывать общий путь

tests/test-dummy-mmvq.cpp
  расширение или отдельный tests/test-moe-route-reuse.cpp
```

Начать с одного quant/projection, выбранного по eligibility/critical-path диагнозу до timing. Практические донорские пересечения — IQ4_NL/IQ4_XS/Q8_0. **IQ3_S из R9V не равен IQ3_XXS из нашего target.** У этих донорских reuse dispatchers нет готовой IQ3_XXS реализации. Неподдержанные quants остаются на A. Не копировать numeric qtype IDs21/23/20/8 вместо собственных `GGML_TYPE_*`.

Предпочтительная узкая специализация: only cache-marked `MUL_MAT_ID`, batch3, known target projection/type, F32 output, прежняя wave64 topology. Сохранить original q8_1 activation quantization, K-loop lane assignment, per-output FP32 accumulation и reduction tree.

Алгоритмический sketch, не готовый код:

```text
for each logical (token, selected-slot) route:
    if cache dummy:
        preserve existing zero writes; never include it in reuse set
    else:
        find same-real-expert routes in this call
        if >3 matches or unsupported layout/fusion/type:
            original per-route implementation
        elif not first owner:
            no weight read; its output is written by first owner
        else:
            decode the same quant-weight chunk once
            update separate original-order accumulator for each matched route
            perform original reduction separately for every output
            write every original destination exactly once
```

Не менять `src/llama-moecache.*` admission/remap/upload sequence. Не делать global expert sorting, merged gate/up storage, new persistent routing cache, reserve slot, direct cold-UVA execution или change of backend assignment.

R9V block layout нельзя перенести удалением gfx guard. У него Wave32, subgroup reductions, BF16 output и PyTorch shape conventions. Портировать механизм, сохраняя GGML arithmetic contract. Где producer/consumer alias или фузия не доказаны, отказать в новом пути, а не отключать fusion глобально.

### 5.6 Две критические адресные ошибки, которых нужно избежать

**Expert может переместиться между top-k slots соседних токенов.** Сравнение только `ids[same_slot, token0..2]` теряет большую часть смысла first-owner plan. Поиск должен покрывать все live routes данного вызова, либо более узкое покрытие явно фиксируется как граница гипотезы.

**Down-projection activation зависит не только от номера token.** Сохранить оригинальные `channel_y`, `stride_channel_y` и `stride_col_y` отдельно для каждого match. Донорское `group/top_k` работает в его разных W13/W2 представлениях; у нас нельзя повторно использовать activation первого owner для других down routes. На одинаковых/нулевых activations этот баг может быть невидим.

Дополнительно: `nrows=640` у R9V W13 может означать склеенные gate/up TP-срезы. У нас число640 само по себе не доказывает эквивалентной projection/stride семантики.

### 5.7 Correctness gates

До модели — exact coverage proof: каждый legal output element записан ровно раз, нет неинициализированных outputs и OOB. Тесты S6 подходят как донор идеи; их Python float parity не квалифицирует HIP kernel.

Обязательные случаи:

- batches1/2 — unchanged fallback; batch3 optimized; PP1024/1020 и final4 — fallback;
- no repeats / all repeats / mixed; повторы между разными slot positions; >3 duplicates с безопасным fallback;
- отдельные непохожие down activations на каждом route;
- strided/неплотные IDs, padding, offsets; odd rows641/2559 в fixture наряду с реальными640/2560;
- dummy ID не последний; all dummy/mixed; genuine ID не должен ошибочно стать dummy;
- legal range проверки; invalid-ID поведение должно соответствовать canonical validation/fallback, не импортировать молча donor «invalid→zero»;
- реальные IQ4_NL/IQ4_XS/Q8_0; IQ3_XXS и F32 как unchanged fallback; настоящий quant decoder и block layout;
- обе gfx906, несколько cache generations с одинаковыми slot numbers; всё в пределах одного call.

При intended exact optimization требовать F32 bit equality intermediate outputs на захваченных fixtures. Нельзя заменить это donor BF16 parity или близким текстом.

Затем: full cold/reuse outputs, routing/upload/hit counters, target calls1–3, MTP accept/reject/all-reject и rollback accepted prefixes0/1/2, prefix reuse, state save/erase/restore, streaming/cancel/tools/retrieval. Проверить прежние fusion signatures, особенно слои19–23, и h_nextn/последующие router outputs при первом mismatch.

### 5.8 Память, синхронизация, performance gate

По замыслу нет новых постоянных VRAM/pinned owners, H2D/D2H или host-side route wait. Регистров и arithmetic live state становится больше, а полезных owner warps меньше: occupancy и spills могут ухудшиться. Собирать VGPR/LDS/scratch, actual global reads при доступности counters, full kernel/FFN latency и per-device peaks.

Заранее выбранный primary endpoint для R1: **16k warm TG**. 64k — обязательный regression/secondary endpoint. Принятие: примерно +2% повторяемого warm TG, сохраняющаяся корректность, механизм подтверждён. Если gain пограничный или пары разнонаправленные — дополнительные парные блоки. Не переименовывать endpoint после просмотра timing результатов.

Опровержение: низкое real non-dummy overlap; исходные кэши уже скрывают чтения; search/register pressure съели экономию; eligible quants редки; улучшился isolated kernel, но не critical path/TG; любой correctness mismatch.

При отрицательном результате сохранить telemetry, pair/block data, hashes, resource stats и stop reason. Не расширять до CPU misses, другой cache policy, другого MTP depth или нового quant только ради положительного результата.

## 6. R2: Normal-zone и ownership ledger — диагностика без ускорительного клейма

S8 читает `/proc/zoneinfo` и для Normal zones сохраняет free/min/low/high в bytes с системным page size. Дополнительно `/proc/meminfo`: MemFree, MemAvailable, Unevictable, Mlocked, SwapFree/Total. В S1 reference есть low Normal-zone values и запись неидеального cleanup check; это полезная модель доказательств, но не диагноз benchmark host.

Добавить в существующий внешний диагностический сбор, не в decode hot path:

```text
monotonic timestamp + phase/load step + source/image ID
MemAvailable/MemFree/Unevictable/Mlocked/Shmem/SwapFree
Normal free/min/low/high по node; единицы bytes и pages
pswpin/pswpout deltas; faults; memory PSI, если доступна
cgroup memory.current/peak/events при наличии
BDF-bound VRAM used/free на обоих устройствах
live pinned allocation owners/bytes из отдельного load trace
```

Фазы: pre-stop, post-stop guard, load allocation, each-shard read/pin/materialization, first request, PP, warm, cancellation/restore, post-stop reclaim. Уже наблюдавшийся полный swap при загрузке не исключать из отчёта.

Не переносить чужие memory thresholds. В donor `exhausted()` использует `all(zones)` и требует две successive observations на стороне caller; в другом helper preflight проверяет `any(zone below high)`. Это разные политики. Missing zone fields должны быть «нет данных», а не «здорово». Normal free>high само по себе не доказывает достаточной памяти для следующей HIP allocation.

Для нашей одной NUMA-ноды это наблюдение, не NUMA tuning. Не менять sysctl/min_free_kbytes, swap, overcommit, hugepages или host pin coherence в рамках R2. Новая телеметрия сама не лечит загрузку. Интрузивные allocation hooks/LD_PRELOAD — только отдельный диагностический запуск.

Результат R2: либо воспроизводимая корреляция конкретного loading step с pressure/lifetime peak, либо честное «данных за proposed mechanism нет». TG acceptance не применяется.

## 7. R3: точные pinned owners / streaming lifetime — только после R2

S9 `allocate_tiered_cold_host_empty` специально обходит PyTorch rounded pinned pool. В комментарии автора: около7GiB overhead при его IQ4 placement71/450; вместо этого вызывается HIP host allocation по фактическому размеру с прежним coherence mode и lifetime ownership.

S12 меняет только Python loading/ownership files поверх существующего image, не модели или kernels. S16 отдельно описывает pageable masters, которые существуют для initial loading, затем освобождаются по слоям после hot/cold materialization; они не должны без причины удваивать pinned startup peak.

**Это не означает, что у нас тоже освобождаются7GiB.** У llama.cpp нет этого PyTorch pinned-pool пути, а DIO уже использует ROCm_Host. Сначала составить ledger actual requested/allocated/live bytes и lifetimes по buffer owner, включая transient staging и авторитетные CPU weights. Одно имя pinned flag не показывает отсутствие или наличие overhead.

Только если ledger обнаружил конкретный temporary duplicate/rounded allocation, предложить один локальный loading fix в actual owning site: `src/llama-model-loader.*` или host-buffer allocator либо выбранный staging owner. Название файла — область аудита, не уже установленное место бага. Финальная граница выбирается из trace.

Не освобождать canonical host expert weights из-за того, что expert сейчас в VRAM: ranked eviction/CPU misses должны продолжать читать авторитетные веса. Не глобально depin, не менять DIO остальных tensors, не переупаковывать quants, не менять mmap/PLE strategy под тем же флагом. Чтение и pinning могут завершаться асинхронно: free только после доказанного last reader/transfer completion.

Memory-only acceptance: заранее определённое сокращение peak live/pinned bytes или воспроизводимое устранение loading-pressure события при неизменных bytes/outputs и без скрытого warm regression. Загрузки сравнивать отдельно от warm ABBA. При отсутствии реального duplicate/rounding overhead — R3 закрыть, код не трогать.

## 8. Отложить и не переносить как готовую оптимизацию

### Group16 prefill

S4 `tiered_moe_prefill_grouped4<group_size>` обслуживает expert-grouped routed occurrences и переиспользует packed decode для нескольких Q8_1 activations из hot/cache/cold UVA; имя grouped4 не ограничивает актуальные instantiations четырьмя. S13 выбирает group16.

Наш PP уже исполняет repacked MMQ, а selected experts копируются на GPU до compute. Следовательно, убрать повторные direct-UVA reads — не тот же механизм, что сократить наши256899H2D copies. До нового патча нужны доказанные повторные same-expert loads/packing в нынешнем MMQ path при неизменном b/ub1024. Старый trace444650950144B сам по себе такого доказательства не даёт. Не заменять MMQ на donor grouped GEMV без отдельного cost comparison.

### Static maps и asymmetric TP

Частоты всех512 experts/48layers, held-out routing и packed costs — полезный формат для будущей per-layer cost model. Но static counts71/450 или76/451 на TP ranks не переводятся в layer-split cache112. Не использовать donor hot list как наш admission policy и не повторять frequency-gated admission. Byte-neutral redistribution — только после собственной измеренной cost model; не этой итерацией.

### Async cache / reserve slot

S3 содержит staging/publication protocol, но default same-stream путь и async second-touch policy — разные режимы. Async добавляет physical slot, события и assumptions о последнем слое; совместимость с ranked LRU не задана. У нас queued uploads/readers/remap publication уже существуют, reserve-slot overlap отложен. Донор полезен тестами (не публиковать до bytes ready, не overwrite live victim), не доказанным новым overlap gain.

### Dense M3/Q8, HC, fused GDN, MTP4

Dense multi-row reuse не считать отсутствующим у llama.cpp: здесь действительно есть обычные ncols_dst specializations, и это не тот же путь, что dedicated MoE kernel R1. Q8 attention projection не путать с типом KV-cache.

S15 GDN жёстко описывает TP2 H=8/HV=24, Wave32, BF16 mixed_qkv/out и vLLM state_indices/accepted-slot contract. Это не narrow patch поверх нашего FP32 GDN/snapshot пути. F32 HC и PP GDN уже обсуждаются в pwilkin-паке; не дублировать их под новым именем. Никакого MTP4, draft FP8, изменения shared Q8_0 sidecar или приписывания TG преимуществ отсутствию MTP в старом llama comparator.

### SSD PLE

R9V SSD residency/trim/read-ahead — отдельный ownership/cache design. Это не замена принятому PLE history index. Lazy PLE reader уже условно исследуется в pwilkin-паке; сюда его не добавлять второй раз. Не переносить mmap trimming на live pinned buffers.

### Runtime и готовые образы

Не устанавливать R9V runtime, не менять Docker daemon/containerd store, не re-enable graphs и не переносить R4D. Не подменять gfx906 на gfx1201 через HSA override. Исполняемые R9V helpers имеют другие host contracts и не являются нашим guarded controller.

## 9. Timing и общий correctness контракт

Входы — существующие exact token arrays:

```text
16k SHA256: 37d19eae0827d9babe030a4fb2aac7f834f3f45195784a82f844ff57f9353ee2
64k SHA256: eaf198bbcfe5255c9ff0e721d7a8ab1f1835daf12e2a8f39ac0fd5ef42b23372
```

greedy/top_k1, seed4242, n_predict512, ignore_eos=true, return_tokens=true. Полный PP cache_prompt=false + два warm prefix-reuse запроса cache_prompt=true; expected4 re-eval и16380/65532 cached. A/B/B/A целыми блоками. Независимая единица — блок, не токен. Warm TG harmonic mean, PP и полный wall отдельно. Не суммировать gains разных серий.

Timing binary без profiler/per-step diagnostics/LD_PRELOAD. Каждая retained variant проверяется и same-binary toggle, когда это безопасно, и по image/source provenance. Нельзя переключать shape/alloc-affecting параметры после graph reserve.

Набор API/state gates не сокращать: normal MTP, acceptance/rejection/all-reject, rollback0–2, prefix reuse, state save/erase/restore со старой совместимостью форматов, streaming/cancel/tools/retrieval. Независимо от ожидаемого memory-only эффекта сохранять model/output hashes и неизменность pointer lifetimes.

## 10. Что агент должен вернуть

1. `identity.json`: accepted A source/image/config, donor root/submodule/overlay SHA, compiler/HIP, фактические BDF, перечень touched files и flags.
2. `eligibility.json`: реальные batch/quant/projection/device counts, non-dummy reuse histogram, rough byte ceiling с правильным denominator, actual kernel/dependency timings; никаких синтетических коэффициентов от R9700.
3. Для R1 — minimal diff, CPU coverage tests, HIP bit comparisons, fallback/stride/down-route/dummy/odd-row cases, model+MTP/API qualification.
4. `blocks.json` и сводка пар: prompt/cache/output IDs, acceptance и target-shape counts, warm TG/PP/wall, uploads/hits/routes, VRAM0/1, RAM/swap.
5. Для R2/R3 — memory timeline/ownership ledger и отдельный вывод о load peak; не TG-клейм.
6. Короткий verdict по каждому: QUALIFIED / NO-ELIGIBLE-WORK / CORRECTNESS-FAIL / BELOW-THRESHOLD / INCONCLUSIVE / MEMORY-ONLY. При отрицательном результате — stop reason и сохранённые артефакты, без расширения patch scope.

**Порядок:** identity → non-invasive eligibility → R1 bounded fixture → numerical/runtime gates → ABBA. R2 собирается отдельной диагностикой. R3 открывается только из конкретного R2 finding. При малом R1 eligibility пакет всё равно закрывается полезным отрицательным результатом, без замены проверенной конфигурации чужим стеком.
````
