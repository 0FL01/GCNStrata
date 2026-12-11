# Goal: Qualify portable Strix Halo optimizations on 2×gfx906

Status: complete
Source: latest user handoff in conversation, dated 2026-09-13, with the user's instruction to test its hypotheses iteratively in practice
Last updated: 2026-09-14

## Objective

Iteratively qualify the explicitly listed `pwilkin/strix-halo` optimization hypotheses against the accepted Qwen3.8-Flash-Next MTP2 deployment on `benchmark host`, preserving the live deployment contract and ending each atomic experiment with an evidence-backed `adopt`, `reject`, `not_applicable`, or `extra paired blocks` decision. A full verbatim copy of the user handoff is retained below so the work can resume without conversation context.

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes

- R1: Record the factual accepted A baseline and a dependency/eligibility manifest before any optimization patch.
  - Source: handoff §1 and §4: first record the actual accepted source/image and answer the four eligibility/dependency-trace questions using existing diagnostics where possible.
  - Acceptance: one manifest records source/image/model/config, and for GDN convolution, HC combine+norm, GDN recurrence, and PLE it records eligible shapes/devices/kernels, calls, inputs/outputs, lifetimes and dependent timing or an evidence-backed `already_present`/`unreachable`/`insufficient_critical_path` result.
  - Primary evidence: diagnostic manifest plus existing trace artifacts and the exact commands used to obtain missing fields.
  - Status: verified
  - Evidence: `baseline-environment.json`, `baseline-trace-summary.json`, `dispatch-trace-summary.json`, `debug-dispatch-16384.log`, and the backend `/proc`/`smaps` snapshots record the accepted source/image/config and the four runtime answers. The graph has 36 recurrent trunk layers; each eligible recurrent path uses F32 state `[3,10240,1]`, transposed contiguous F32 input, `[T+3,10240]` concat, F32 4-tap SSM_CONV, existing SSM_CONV→SiLU fusion, and a last-three-column view→CONT→CPY state tail. Actual dispatch trace recorded 8568 GDN calls: `S_v=128,H=48,K=1,KDA=0,keep_rs=0,n_seqs=1`, with PP `n_tokens=1024/1532/1536` on the existing chunked path and TG `n_tokens=1..4` on the generic path, across both gfx906 devices with physical wave64. HC remains generic graph arithmetic: no `GGML_OP_DSV4_HC_*` executions were emitted; existing RMS_NORM/MUL and other generic fusions are present. PLE is layer1 with a CPU-only lazy/mmap Q4_0 table and CPU `GET_ROWS` path; no canonical pread reader or VRAM shard exists. End-to-end diagnostic timing was 97.378 s PP + 39.958 s decode for the exact 16k request; no per-kernel waits or intrusive timing were introduced. R5 later quantified the PLE-specific cost.

- R2: Qualify direct 4-tap GDN convolution as the smallest PP-only experiment.
  - Source: handoff §5.
  - Acceptance: extract only the required direct-GDN boundary, run the specified correctness and end-to-end A/B gates if eligible, and record the required result format with `adopt`, `reject`, or `not_applicable`; do not claim TG benefit from this PP-only path.
  - Primary evidence: exact diff/source commit, production-shape correctness artifacts, repeated PP timing at the preregistered threshold, and rollback/guard evidence.
  - Status: verified
  - Evidence: R1 proved the direct `CONCAT(state, TRANSPOSE(x)) → SSM_CONV → SiLU` shape is eligible in the 36 recurrent layers. Attempt 1 built and deployed, but its CONCAT hook returned `1` and skipped the following SSM_CONV; exact 16k output diverged at generated token index18 (candidate3442 vs pinned baseline283), while the same candidate with `LLAMA_GDN_CONV=0` matched the baseline 512/512 tokens. The direct-at-SSM v2/v3 attempts retained full CONCAT and changed the kernel to the canonical 128-thread/32-token shared-memory arithmetic shape, but still diverged at token18; candidate-off controls matched the pinned baseline. v4 added an immediate-topology guard and produced an exact 512/512 match, but the actual CONCAT→SSM_CONV topology was non-adjacent, so v4 was a correct fallback/no-op with no performance claim. v6 scheduled direct work at CONCAT with a handled-set and matched 16k but diverged at 64k index15; v7 showed that moving even the canonical SSM_CONV execution early at CONCAT is unsafe; v8 retained full CONCAT and added dependency-only state/x sources while using the custom direct kernel at the original SSM position, but still diverged at 64k index15. v9 retained canonical full CONCAT and custom direct at the original SSM position, matched 16k, but diverged at 64k index15 (`base=198`, `candidate=271`) with 1944 direct executions. The v9 64k primary timing was PP 136.552 t/s versus base 135.550 (+0.74%), TG 8.869 versus 8.012 (+10.69%), and wall 537.70 s versus 547.52 s; these are not performance claims because correctness failed and no 3-repetition A/B was run. Decision: reject the direct-GDN candidate; the source diff is preserved under `r2-rejected-v9-source/`, the candidate was never adopted, and pinned production was restored.

- R3: Qualify F32-only HC combine + residual + RMS norm.
  - Source: handoff §6.
  - Acceptance: first establish eligible real TG/PP executions; if eligible, test only the F32 path on gfx906 with all listed output/state/fusion correctness gates and record `adopt`, `reject`, or `not_applicable` with separate PP, warm TG, wall, and memory evidence.
  - Primary evidence: dependency trace, exact extracted diff, correctness artifact with first mismatch if any, repeated timing, and rollback/guard evidence.
  - Status: verified
  - Evidence: R1 proved 47 normal generic HC sequences on the real PP graph, so the path was eligible. v1 failed during 16k decode because its custom gfx906 wave64 reduction returned zero to waves 1–15; v2 fixed that and matched the pinned 16k response exactly, but its 64k response diverged at generated token index15 (`base=198`, `candidate=271`) after 350 HC matches. v3 replaced the custom reduction with canonical `block_reduce<SUM,1024>`; it still matched 16k exactly (357 matches) but diverged at 64k index15 after 707 matches. The same v3 image with `LLAMA_HC_CN=0` matched the pinned cold 64k response exactly, isolating the mismatch to the HC candidate; the pinned cold/warm pair has a separate known index15 difference but does not rescue candidate-vs-cold correctness. v2/v3 had no decode/runtime errors, but the strict exact-output gate failed, so no timing/A/B adoption was permitted. Decision: reject the F32 HC candidate; all candidate source/image changes were rolled back and pinned production was restored under guard.

- R4: Conditionally qualify native-wave64 tiled GDN recurrence.
  - Source: handoff §7.
  - Acceptance: inspect actual dispatch first; only if generic GDN is eligible and materially critical-path, test a native gfx906 wave64 path without replacing an already-active chunked path or changing TG shapes; otherwise close as `not_applicable` or `insufficient_critical_path` with evidence.
  - Primary evidence: dispatch manifest, exact extracted diff if attempted, K/keep_rs/snapshot correctness gates, PP timing, occupancy/spill evidence, and rollback/guard evidence.
  - Status: not_applicable
  - Evidence: dispatch trace shows the actual gfx906 PP path is already `gated_delta_net_chunked_cuda<128,false,64,Tc=2>` for `n_tokens=1024/1532/1536`; TG calls `n_tokens=1..4` are generic by design. The donor tiled dispatcher is RDNA3.5/wave32-specific and would either be unreachable on gfx906 or replace the already-active canonical chunked path, which the handoff forbids. No tiled-GDN patch was attempted.

- R5: Conditionally investigate lazy PLE row reading only after PLE placement and cost are established.
  - Source: handoff §10.
  - Acceptance: determine whether the PLE table is resident/pinned or lazy/mmap and quantify reads/faults/bytes/time; stop as `not_applicable` when it is not a critical-path cost, or run the isolated reader experiment and record its required decision without changing DIO or model topology.
  - Primary evidence: placement/read/fault manifest, isolated A/B artifacts, memory/swap evidence, correctness for duplicate/order rows, and rollback/guard evidence.
  - Status: not_applicable
  - Evidence: `r5-ple-summary.json` and `r5-ple-trace-v4-16384.log` prove the table is CPU-only lazy/mmap Q4_0 (`per_layer_token_embd.weight`, `[160,320001536]`), not a CUDA GET_ROWS path. The exact 16k trace had 240 PLE CPU row gathers totaling 174,489,600 output bytes (166.40625 MiB); their measured single-thread elapsed sum was 31.830 ms (median 19 us, max 3817 us), about 0.034% of the accepted release baseline's 93,447.161 ms PP time. Backend request deltas were preserved (`+64,054` major faults and `+29,835,264` read bytes), but those full-process deltas do not establish a reader-sized end-to-end opportunity. The trace response exactly matched the pinned baseline tokens/content, and no DIO/topology change or reader A/B was justified. Decision: `not_applicable` / insufficient critical path; no lazy-pread candidate was written or adopted.

- R6: Preserve the complete source handoff in this goal document.
  - Source: latest user instruction: "советую сделать бекап данного текста в цель (на случай утери контекста)".
  - Acceptance: the complete handoff appears below under `Verbatim Handoff Backup` and is not replaced by a summary.
  - Primary evidence: this document's handoff section.
  - Status: verified
  - Evidence: copied in full below.

### Constraints

- C1: Accepted runtime A is factual, not assumed: source repository `/home/bench/src/mx-llama.cpp-b10808`, branch `master`, source commit `62d3068d82683d9a6c966eb318af7669a70771f1`; pinned image `sha256:be4163bc3aa149f04ca66c95b207d159f1210f955d5878efd6e8f35a939c26d9`; current model/config values are recorded by R1.
- C2: Target remains the live Qwen3.8-Flash-Next Uncensored mixed-quant target and shared Q8_0 MTP2 draft with q4_0 KV, context 131072, parallel 1, `tensor-split=1.7,1`, cache112, and the adopted `batch/ubatch=1536/1536`; do not replace weights or silently revert the accepted 1536 profile.
- C3: `benchmark host` is 2×gfx906 16 GiB on ROCm0/ROCm1; do not change ROCm runtime, driver, NUMA/PCIe, GPU reset, host reboot, or protected `dflash-tensor-b10808` branch.
- C4: Disruptive recreate/image actions require idle slot, GPU use 0%, and the handoff's guarded controller conditions; never expose or copy `.env`, and preserve DIO/NVMe read-only model bind and pinned image.
- C5: Tune one controlled variable/boundary at a time; do not add per-kernel waits, intrusive telemetry, unrelated fusion, MMB/BF16, retained PM4, QSA/TOP_K, or other excluded concepts.
- C6: All timing uses exact user fixtures and settings, not synthetic llama-bench prompts; correctness includes MTP target/draft, state, rollback, prefix reuse, streaming/cancel, tool round-trip, long retrieval, backend/fusion inventory, and equal routes/hits/admissions/uploads where applicable.

### Non-goals

- Whole donor configuration, branch, runtime, installer, model/quant, or image migration.
- Previous FA/TOP_K/QSA-pooling/placement concepts already reported as unhelpful.
- MMB/BF16 WMMA/shadow-cache stream pipeline, retained PM4/UMA ring, HSA override, QSA package changes, and unrelated GET_ROWS/PLE graph changes.
- Any model-weight, `.env`, DIO, NVMe bind, MTP topology, driver/runtime, host, NUMA/PCIe, reset, or reboot changes.

## Change Envelope

- Target: `pwilkin/strix-halo` donor concepts that can be isolated and qualified on the canonical gfx906 llama.cpp source for the live Qwen3.8-Flash-Next MTP2 workload.
- Expected local paths: this goal document and any small goal-local notes/scripts needed to preserve evidence.
- Expected remote source paths: only the canonical worktree or an isolated worktree under `/home/bench/src/`; candidate changes limited to the handoff's named CUDA files, matcher/dispatch/lifetime hooks, build registration, and tests.
- Expected runtime paths: `/home/bench/llama/models.ini` only when deploying a qualified candidate; artifacts under `/home/bench/llama-backups/20260914-pwilkin-strix-halo-qwen38/`.
- Allowed: diagnostics, isolated source worktrees/branches, donor-source inspection, exact fixture/runner reuse, one candidate build/image at a time, guarded deployment, correctness/timing/memory measurements, and rollback.
- Forbidden: changing the canonical protected runtime branch, installing donor scripts, changing image/runtime/weights/host configuration, printing secrets, broad cherry-picks, or claiming donor numbers as local performance.
- Test budget: use the handoff's exact workload and up to 3 repetitions per arm/block unless a required borderline result explicitly calls for paired follow-up; no unrelated benchmark comparisons.

## Current Checkpoint

- Closes: R5
- Smallest next action: none; all frozen outcomes are resolved.
- Expected evidence: `r5-ple-summary.json`, PLE trace/log/sampler artifacts, diagnostic source patch archive, and final pinned health/config/VRAM checks.
- Stop or replan if: a final closure check finds the pinned runtime or source worktree is not restored.

## Current State

- Resolved: the prior goal adopted `batch/ubatch=1536/1536` by explicit user decision; R1 diagnostic eligibility, R2 direct-GDN rejection, R3 HC rejection, R4 non-applicability, and R5 insufficient-ple-critical-path decision are closed. The rejected R2/R3 sources were reset in isolated worktrees and their exact diffs were preserved in the artifact directory. The pinned service was restored after R5; final preset snapshot hash is `b19d7ae47bc02fce7d91d855a95bfd4bfb99b627a8407b7e6aeac4150a6cee45`.
- Baseline facts observed 2026-09-14: live preset has target `/models/Qwen3.8-Flash-Next-Uncensored-Q3_K_L/...-00001-of-00003.gguf`, draft MTP file in the same directory, cache112, cache inserts2, `tensor-split=1.7,1`, context131072, parallel1, q4_0 K/V, draft device ROCm1, draft n-max2; compose and running image use the pinned digest; canonical source is clean at commit `62d3068d82683d9a6c966eb318af7669a70771f1` on `master`.
- Blocker: none; R2 has a terminal correctness failure and is closed without adoption.
- Next: none within this frozen objective.

## Material Decisions

- 2026-09-14: preserve the full user handoff in this document before experiments.
- 2026-09-14: use the actual accepted source/image/config as A; do not reset later accepted runtime changes to match an older donor description.
- 2026-09-14: begin with dependency/eligibility tracing; do not write optimization code before the first barrier answers whether the path executes and has sufficient critical-path share.
- 2026-09-14: R1 diagnostic barrier completed. Actual gfx906 dispatch is wave64 with canonical chunked GDN for PP and generic GDN for TG; HC is generic, PLE is CPU-only lazy/mmap, and no donor tiled-GDN port is applicable.
- 2026-09-14: R2 attempt 1 was rejected as an implementation failure: returning `1` from the CONCAT hook skipped the next graph node. The candidate-on exact 16k response diverged at token18, while the candidate-off control matched the pinned baseline; no performance claim was made.
- 2026-09-14: R2 was narrowed for safety to direct replacement at SSM_CONV with the original full CONCAT retained; the direct kernel was then changed to the canonical 128-thread/32-token shared-memory arithmetic shape to remove an observed exact-output mismatch before any 64k benchmark.
- 2026-09-14: the direct-at-SSM v3 control still diverged at token18 with full CONCAT retained, while candidate-off matched baseline; the remaining unresolved safety hypothesis is allocator lifetime/state-x reuse, so no timing result was accepted.
- 2026-09-14: v4 was scoped to enqueue direct compute and the required three-column tail at CONCAT time, guarded by immediate `CONCAT → SSM_CONV → SiLU` topology, with both original compute nodes skipped together.
- 2026-09-14: v4 exact 16k output matched baseline, but the immediate-topology guard made the candidate unreachable on the actual graph; this is a correctness-only fallback result, not an optimization result.
- 2026-09-14: v6/v7/v8/v9 isolated the remaining direct-GDN scheduling, lifetime, and arithmetic hypotheses. v6 matched 16k but failed 64k; v7 failed with canonical early execution; v8 failed despite dependency-only state/x sources; v9 matched 16k but failed 64k at token15 with 1944 direct calls. R2 was rejected on exact correctness before timing qualification; the final rejected source is preserved and the pinned runtime restored.
- 2026-09-14: R3 HC v1 failed at decode from an incomplete wave64 reduction; v2 fixed the reduction and passed 16k but failed 64k exact output; v3 used canonical reduction ordering and failed the same 64k index15 gate. Candidate-off matched the pinned cold control, so R3 was rejected without timing qualification and pinned production was restored.
- 2026-09-14: R5 trace established CPU-only lazy/mmap PLE placement with 240 row gathers and 31.830 ms summed gather time versus 93.447 s accepted release PP; full-process faults/read bytes were recorded but did not prove sufficient critical-path cost. No pread reader A/B was justified; R5 was closed `not_applicable` and pinned production restored.

## Checkpoint History

- 2026-09-14: live source, image, model preset, service status, source branch/commit, and pinned image were read before starting; no runtime change made for this goal.
- 2026-09-14: R1/R4 closed from the isolated debug dispatch trace; the pinned production service was restored healthy after guarded diagnostic image rollback.
- 2026-09-14: R2 v1 source built and guarded candidate deployment completed; exact 16k control exposed the CONCAT skip bug. Candidate was rolled back to the pinned image under the guarded controller.
- 2026-09-14: v3 source built and guarded deployment completed; exact 16k control still failed correctness, and the pinned production image was restored.
- 2026-09-14: v4 source built and guarded deployment completed; candidate-on exact 16k matched the pinned baseline 512/512 tokens but emitted no direct trace, so it was rolled back without a performance claim.
- 2026-09-14: v6/v7/v8/v9 builds and guarded deployments completed. v9 64k readback succeeded after a transient SSH channel failure, proved the index15 mismatch, and was rolled back under guard; pinned production health/config gates passed.
- 2026-09-14: HC v1/v2/v3 builds and guarded deployments completed. v3 candidate-off isolation confirmed the HC path caused the 64k mismatch; the candidate was rejected and the exact pinned Compose snapshot was restored under guard.
- 2026-09-14: R5 diagnostic builds/deployment completed; CPU GET_ROWS trace and backend sampler proved insufficient critical-path cost, the diagnostic source was archived/reset, and pinned production final gates passed.

## Completion

- Resolved outcomes: R1 verified, R2 verified with decision `reject`, R3 verified with decision `reject`, R4 not_applicable, R5 not_applicable (insufficient critical path), and R6 verified.
- Commands and artifacts: diagnostic, R2, R3, and R5 build/trace artifacts are under `/home/bench/llama-backups/20260914-pwilkin-strix-halo-qwen38/`; R5 evidence is `r5-ple-summary.json`, `r5-ple-trace-v4-16384.json`, `r5-ple-trace-v4-16384.log`, `r5-ple-trace-v4-sampler.log`, `r5-ple-trace-v4-16384.wall`, and `r5-diagnostic-source.patch`.
- Constraint and diff-scope check: pinned production image/config was restored after diagnostic rollback; accepted 1536 profile, model weights, DIO/NVMe bind, MTP topology, and protected source branch were unchanged. Both optimization worktrees and the diagnostic worktree are clean at the canonical base; no unqualified source change is deployed.
- Final status: complete

## Verbatim Handoff Backup

# Handoff: pwilkin/strix-halo → 2×gfx906 + Qwen3.8-Flash-Next

Дата проверки источников: 2026-09-13.
Назначение: исходные данные и узкие задания агенту, который имеет доступ к benchmark host. Это не готовый патч и не результат локального бенчмарка.

## 0. Решение

Не переносить конфигурацию, ветку или runtime целиком. «1.2k t/s» — prefill на gfx1151, а не TG и не контролируемый результат для нашего MTP2.

В порядке минимальности вмешательства:
1. Direct 4-tap GDN convolution + материализация только нужного хвоста — PP-only; наиболее переносимый участок.
2. Только F32 HC combine + residual + RMS norm — новый кандидат для TG и PP, но требует wave64-квалификации и отделения от MMB/BF16.
3. Tiled GDN recurrence для wave64 — только если текущий PP действительно выполняет медленную recurrent/snapshot-ветвь и её измеренная стоимость оправдывает порт. Не заменять уже работающий chunked-path автоматически.

Lazy PLE pread рассмотреть только после установления размещения PLE и его фактической стоимости. Не возвращаться к прежним FA/TOP_K/QSA-pooling/placement гипотезам: пользователь сообщил, что они уже проверены без существенной пользы.

## 1. Источники и версии

Исходники указанного сайта находятся в `pwilkin/strix-halo`, не в `pwilkin/pwilkin.github.io`.

- Сайт: https://pwilkin.github.io/strix-halo/
- Исходник отчёта: https://github.com/pwilkin/strix-halo/blob/main/journey.html
- Исходник установщика: https://github.com/pwilkin/strix-halo/blob/main/install.sh
- Flash-Next wrapper: https://github.com/pwilkin/strix-halo/blob/main/install-flash-next.sh
- Запрошенный Reddit: https://www.reddit.com/r/StrixHalo/comments/1weo5s3/qwen38_flash_next_the_optimized_config_12k_ts/

Сам Reddit-пост и его комментарии через доступный веб-доступ не прочитались. Выводы ниже основаны на исходниках сайта, установщика и кода, а не на предположениях о содержимом комментариев Reddit.

Установщик на момент чтения фиксирует:

```
llama repository: pwilkin/llama.cpp
branch: strix-halo
installer pin: f5daaa3cfa6358e5dd398911ec741813745a5440

ROCm repository: pwilkin/rocm-systems
branch: ilintar-experiments
installer pin: 7dda3ac6cfe6bbe0b7f08c23a67cfa118d8641a1
```

Тогдашний head `strix-halo` уже был `31b38632ceb300ee54229d7e7c5e76516ab054cc`, от 13 сентября; его parent — installer pin. Это отдельный fix для `spec-draft-n-max=0`, не оптимизация MTP2. Его не включать.

Просмотренный canonical пользователя:

```
repository: 0FL01/mx-llama.cpp
commit: 62d3068d82683d9a6c966eb318af7669a70771f1
image: sha256:be4163bc3aa149f04ca66c95b207d159f1210f955d5878efd6e8f35a939c26d9
source path: /home/bench/src/mx-llama.cpp-b10808
```

ВАЖНО: это последняя предоставленная пользователем версия, не подтверждение текущего live head после новых тестов. Сначала записать фактический accepted source/image и взять его за A. Не откатывать последующие принятые изменения ради совпадения с этим документом. Не менять защищённую ветку `dflash-tensor-b10808`.

## 2. Что измерено у донора — и чего это не доказывает

Кампания из `journey.html` использует:

```
-p 16384 -n 128 -d 0,40000 -b 24576 -ub 24576 -r 3
-dev ROCm0 -ngl 999 -fa on -ctk f16 -ctv f16
-lm none -lzm on-direct
```

Одна gfx1151, 128 GB UMA, IQ4_NL, кастомные HIP/ROCr. Автор отдельно пишет, что этот llama-bench не запускает draft model. Серверный launcher включает MTP2, но это не превращает предыдущую kernel-кампанию в server MTP2-квалификацию.

На завершённом стеке отдельно опубликовано 1204.31 ± 2.31 PP t/s при ub=16384 и 1199.63 ± 7.12 при ub=24576. Автор отмечает дрейф скорости между сессиями и не предлагает смешивать эти числа с более ранней кампанией.

Наиболее крупный шаг кампании: `964c6f2f0`, tiled GDN, PP 499.52 → 1181.77 t/s. Но его dispatcher принимает только RDNA3.5, S_v=128, H=48, одну sequence и 16 ≤ n_tokens ≤ 32768. Он не исполняется на наших TG calls 1–3. Сопутствующая разница TG в таблице не доказывает прямого ускорения этих calls.

Кампания меняет и аппаратный путь, и quant-инвентарь, и батчи относительно нашего deployment. Её коэффициенты нельзя использовать как ожидаемый процент для benchmark host.

## 3. Неизменяемый deployment-контракт

- benchmark host: 2×gfx906 16 GiB, ROCm0/ROCm1; Xeon E5-2683 v4, 16 threads, одна NUMA-нода.
- Target: Qwen3.8-Flash-Next UD-Q3_K_XL, реальные смешанные IQ3_XXS/IQ4_NL/IQ4_XS/Q8_0 веса. Не заменять на donor IQ4_NL-PROJFIX.
- Shared Q8_0 draft; MTP2 включён, draft на ROCm1.
- ctx=131072, parallel=1, layer split 1,1; b=ub=1024.
- q4_0 K/V и у target, и у draft; FA on, cache-ram=0.
- ranked LRU112, 2 inserts/layer/decode call; dummy-skip/no-V/PLE history остаются.
- `GGML_CUDA_DISABLE_GRAPHS=1` остаётся. Наличие переменной отключает graphs даже при значении 0.
- Production fusion остаётся включённым.
- DIO, NVMe bind `/home/bench/models-nvme:/models:ro` не менять.
- Не менять ROCm runtime, driver, NUMA/PCIe, GPU reset, host reboot.

Переключение образов — только существующим guarded controller: отдельный stop, исчезновение процессов, Shmem<1 GiB, MemAvailable>100 GiB, GPU idle и VRAM<512 MiB на каждой карте.

## 4. Общий первый барьер: eligibility + dependency trace

До написания оптимизации собрать один отдельный диагностический manifest текущего A. Использовать существующие диагностические артефакты, когда они содержат нужные данные; не повторять старые концепции ради новой телеметрии.

Для каждого участка: tensor name/layer, target или draft, backend/device, ne/nb/type, actual kernel/dispatch, число вызовов, inputs/outputs, allocation/lifetime, зависимые интервалы времени.

Нужны четыре конкретных ответа:

1. GDN conv: встречается ли точный CONCAT(state, TRANSPOSE(x)) → SSM_CONV → SiLU pattern, T/C, существующие fusion, хвостовые потребители и сохранение state/x до direct compute.
2. HC: сколько реальных combine→norm границ подходит, какие intermediate tensors остаются внешними outputs/consumers, какие fusion уже активны.
3. GDN recurrence: S_v, H, K, keep_rs, KDA, n_seqs, T и выбранный generic/chunked/fused-cache kernel для каждого PP/TG shape. MTP2 сам по себе не доказывает K>1.
4. PLE: размещение и тип самой таблицы, lazy/mmap или resident/pinned; GET_ROWS backend, faults/syscalls/read bytes и длительность получения данных.

Не складывать API-суммы Memcpy/Launch/Synchronize как critical path. Не ставить per-kernel waits в timing A/B. Дополнительные выводы промежуточных тензоров могут блокировать fusion; такая диагностика не должна подменять production execution path.

Ранний отсев: если даже устранение всей измеренной зависимой стоимости участка не даёт необходимого end-to-end масштаба, не переходить к полной timing-серии.

## 5. Задание A — direct GDN convolution (PP-only)

### Первоисточник

Fork commit, не заявляется как merged upstream PR:

`0540c694877fddbde72d1b591918487137669c6c`

https://github.com/pwilkin/llama.cpp/commit/0540c694877fddbde72d1b591918487137669c6c

Коммит смешивает GDN convolution, PLE convolution и GET_ROWS. Не cherry-pick целиком. Опубликованный выигрыш этого шага нельзя приписывать одной GDN convolution.

### Минимальная граница

- `ggml/src/ggml-cuda/gdn-conv.cu`
- `ggml/src/ggml-cuda/gdn-conv.cuh`
- Только необходимые dispatch/matcher/lifetime hooks в `ggml/src/ggml-cuda/ggml-cuda.cu`.
- Регистрация compilation unit по существующему механизму сборки, если требуется.
- Тестовый fixture отдельно.

Символы донора:

```
gdn_conv_check
```

Gate донора `LLAMA_GDN_CONV`; для локального эксперимента разрешён отдельный однозначный switch, значение которого фиксируется до reserve. Не подмешивать PLE_CONV, GET_ROWS/mean4 или QSA.

### Что именно меняется

Вместо полной материализации `[T+3,C]` direct kernel читает старое окно `[3,C]` и исходный contiguous `[C,T]`, делает ту же 4-tap convolution и SiLU. В concat buffer пишет только диапазон, который нужен существующим tail/state consumers.

В просмотренном canonical `build_conv_state_at` действительно создаёт concat и tail copy. Однако существующая SSM_CONV+SiLU fusion уже может убирать отдельный SiLU launch: считать новым только реально устранённую работу.

### Фактические guards

F32 inputs/output/weights, single sequence; x contiguous; state `[3,C]`; weights `[4,C]`; concat axis0; T>=256; C%256==0; exact strides and consumer checks. Kernel использует ordinary F32/channel threads, без обязательной WMMA/DPP/wave32 инструкции.

Таким образом b/ub1024 и bulk tail1020 потенциально подходят. TG1–3 и warm re-eval4 не подходят и должны оставаться неизменными.

### Нельзя пропустить при адаптации

1. Полный use-def/alias анализ, не только 64-node lookahead из donor matcher.
2. После исключения CONCAT inputs state/x могут понадобиться позже, чем в исходном графе. Продлить allocator lifetime либо отказать в fusion.
3. Tail CPY в исходном graph может идти перед SSM_CONV. Доказать, что этот CPY не перезаписывает старый state, который direct kernel теперь читает позднее. Это риск для проверки, не утверждение о найденном баге донора.
4. Сохранить все реально читаемые хвосты и snapshot planes, не только последний хвост.
5. Не исключать tensor с output flag или внешним consumer. Unsupported layouts → прежний путь.
6. Сохранить вычислительный порядок/FMA policy и существующую SiLU-функцию.

### Тесты до A/B

Production-shape fixtures; T=255/256/257,1020/1024, короткие1–4 как negative dispatch controls; C valid/invalid guards; непустой, несимметричный state; tail correctness и views; допустимое/недопустимое aliasing; state save/restore и MTP rollback после PP. Poison-fill неиспользуемых буферов, чтобы чтение нематериализованных областей не скрывалось нулями.

Затем exact PP outputs/state и весь end-to-end набор из раздела8. Отсутствие нового состояния не заменяет state gates.

### Память и принятие

По конструкции не нужен постоянный кэш весов или дополнительный H2D. Сначала можно оставить существующие arena allocations, измеряя только execution. Уменьшение traffic не равно освобождению VRAM peak.

Primary endpoint: PP time64k при b/ub1024. Предлагаемый рабочий порог: повторяемое сокращение PP time не менее3%, без подтверждённой TG-регрессии и нарушения correctness; полный wall отдельно. Это PP-only результат, не TG-ускорение. Порог является предложением для этой серии и фиксируется до запусков.

STOP: pattern не исполняется; savings слишком малы; state/lifetime gate требует широкого изменения scheduler; outputs расходятся; PP не воспроизводится. Сохранить manifest/trace/mismatch и остановить этот патч.

## 6. Задание B — F32-only HC combine + norm (TG-кандидат)

### Первоисточник

`90aba037c86be8b3a101d0897d835d8cfd8ef1ca`

https://github.com/pwilkin/llama.cpp/commit/90aba037c86be8b3a101d0897d835d8cfd8ef1ca
https://github.com/pwilkin/llama.cpp/blob/f5daaa3cfa6358e5dd398911ec741813745a5440/ggml/src/ggml-cuda/hc-cn.cu

Это fork-код с RDNA3.5/wave32 guards и примесью MMB/BF16, не готовый gfx906 patch.

### Минимальная граница

`hc-cn.cu/.cuh`, `ggml-cuda.cu` matcher/dispatch/lifetime, отдельные tests. Не переносить `mmb.cu`, BF16 marks, shadow cache, BF16 stream graph pass.

Символы:

```
ggml_cuda_match_hc_combine_norm
hc_combine_norm_f32
```

Паттерн: SCALE→SIGMOID→SCALE→RESHAPE/REPEAT→MUL→ADD→RMS_NORM→gamma MUL. Сохраняются ДВА outputs: новый residual и normalized stream. Полная проверка всех промежуточных consumers и memory ranges обязательна.

### Отделение от донора

Только F32. `store_xn_f32=true`, никакого BF16 input/output, никаких shadow buffers. Обычные mixed-quant матмулы до/после остаются прежними. Сохранить точные нелинейности и отдельное округление multiply/add в residual, которое донор сам явно обеспечивает.

`ggml_cuda_hc_combine_norm_supported` сейчас требует warp_size32. Нельзя просто снять этот guard: сверить block_reduce, ширину wave, shared scratch и порядок суммирования RMS с фактическим gfx906 baseline. Donor b256 variant меняет распределение элементов и суммирование; чистый F32 не означает bit-exact автоматически.

Не менять модельный graph, PLE/history, MTP h_nextn export, mean/collapse streams. Не включать gate-GEMM+mix из другого коммита одновременно.

### Первый барьер и gates

Сначала диагностически доказать, что нужные HC-паттерны реально исполняются в calls1–3 и не уже fused; измерить их зависимую долю. Нет eligible executions → не писать широкий matcher ради совпадения графа.

Fixtures: n_embd/HC из реальных graph, tokens1/2/3 и PP1020/1024, contiguous/noncontiguous fallback, output consumers, allowed in-place residual и опасное aliasing. Сравнить оба outputs, RMS stats, следующий router, h_nextn и target/draft logits.

Особенно проверить, что остальные fusion decisions в слоях19–23 не изменились — предыдущий pooled-cache prototype у пользователя уже показал такой побочный эффект.

Полный exact greedy/MTP/state/API набор обязателен. Если даже с F32-only меняется output stream — кандидат не квалифицирован по существующему контракту. Не объявлять это допустимым лишь потому, что test-backend-ops укладывается в NMSE.

### Память и принятие

Никакого нового постоянного KV или weight cache. Для первого прохода оставить arena/расположение прочих tensors, не совмещать execution fusion с memory compaction. Измерить register/LDS/occupancy и per-device peaks.

Primary endpoint: warm TG16k, secondary64k и полный PP/wall. Принятие примерно+2% TG с повторяемостью, механизмом и отсутствием подтверждённой регрессии вторичного endpoint; borderline → дополнительные парные блоки.

STOP: маленькая critical-path доля; matcher не подходит без расширения графа; численный gate не проходит; сохранённый graph меняет сторонние fusion; TG не воспроизводится. Не спасать эксперимент включением BF16/MMB.

## 7. Задание C — tiled GDN wave64, только после измерения dispatch

### Первоисточник

`964c6f2f0b66008243883298f3f535bc99f5998c`

https://github.com/pwilkin/llama.cpp/commit/964c6f2f0b66008243883298f3f535bc99f5998c
https://github.com/pwilkin/llama.cpp/blob/f5daaa3cfa6358e5dd398911ec741813745a5440/ggml/src/ggml-cuda/gated_delta_net.cu

Файл правки: `ggml/src/ggml-cuda/gated_delta_net.cu` и tests. Не заменять файл целиком: canonical содержит собственный chunked path и gfx906 tuning.

### Критическое отличие baseline

В canonical generic GDN `s_shard` загружается до цикла по всем токенам и сохраняется через этот цикл. Код НЕ предусматривает обязательное чтение/запись полного state на каждом токене, за исключением нужных snapshots. Возможные register spills проверяются отдельно.

Canonical также содержит:

```
keep_rs = K > 1
CS = KDA ? 16 : 64
if (!keep_rs_t && n_tokens >= 2*CS && S_v <= 128)
    launch_gated_delta_net_chunk(...)
```

Нельзя считать наличие chunked-файла доказательством его исполнения: K/keep_rs устанавливаются runtime op parameters. Но нельзя и повторно «вводить chunked GDN» как отсутствующую оптимизацию.

### Что реально новое у донора

Cooperative загрузка Q/K/V/g/beta блоком из16 токенов в LDS, несколько state columns на wave, и RDNA-specific32-lane reduction. Последовательность обновлений по токенам сохраняется; это не BF16 WMMA chunked rewrite.

Kernel hardcodes32 в lane indexing, rows_per_lane, launchbounds. RDNA DPP/permlanex16 helper также32-wide. Снятие RDNA guard при64-wide launch неверно.

### Допустимая адаптация

Только после доказанной PP critical-path доли generic GDN:

- Native wave64 layout; согласовать launchbounds, block dims, row/column mapping и grid.
- Первоначально оставить baseline64-wide reduction и FP32 arithmetic contract, не портировать RDNA permlanex16 helper.
- Сохранить K, keep_rs_t, newest-first target_slot, state_slot_stride и существующий fused-cache destination.
- Ограничить новый dispatcher реально квалифицированными PP shapes на gfx906; TG1–3 и re-eval4 оставить прежними.
- Не отключать snapshots/MTP, чтобы разрешить более быстрый путь.
- Не заменять автоматически уже активный chunked-path.

Для оценки LDS:

```
LDS_bytes = 4 * TOKEN_TILE * (2*S_v + NUM_WARPS*COLS + 2)
state scalars/thread = COLS * (S_v / physical_wave_size)
```

Это только описанная scratch-геометрия, не итоговая оценка compiler registers/occupancy. Проверить VGPR spills/scratch и occupancy, особенно при малом количестве blocks.

### Gates и принятие

K=1 и K>1, обе ветви keep_rs, TT-1/TT/TT+1,1020/1024, непустой state, snapshots0..K-1, условие n_tokens<K и невписанные caller-owned slots, fused/unfused-cache destinations без production fusion-off. Сравнить не только GDN output, но ВСЕ записываемые state planes. KDA/unsupported shapes — fallback.

Primary PP64k, тот же предложенный PP time threshold3%; no TG claim по guard. Если исходный active chunked-path уже быстрее либо GDN несущественен относительно остального critical path — STOP без порта.

## 8. Общий протокол квалификации

Exact token prompts и настройки пользователя не заменять llama-bench synthetic prompt:

```
16k SHA256: 37d19eae0827d9babe030a4fb2aac7f834f3f45195784a82f844ff57f9353ee2
64k SHA256: eaf198bbcfe5255c9ff0e721d7a8ab1f1835daf12e2a8f39ac0fd5ef42b23372
seed=4242, greedy, top_k=1, n_predict=512
ignore_eos=true, return_tokens=true
```

Блок: full PP с cache_prompt=false + два warm prefix-reuse запроса, каждый с4 reevaluated и16380/65532 cached tokens. ABBA целыми блоками. Токены не независимые наблюдения. Сравнивать harmonic warm TG, PP time, полный wall отдельно.

Атомарные branches/images; каждый кандидат сначала против текущего accepted A, не против уже изменённого эксперимента. Один switch/одна граница. До timing убрать profiler, per-step telemetry, LD_PRELOAD и intrusive synchronizations.

Обязательные correctness gates:

- реальные mixed quants IQ3_XXS/IQ4_NL/IQ4_XS/Q8_0 и q4_0 target/draft KV;
- target calls1–3; PP1024/1020 и tail4; strided/duplicate IDs, dummy и inactive маршруты там, где применимо;
- exact output IDs, target/draft logits и релевантные intermediate/state tensors;
- normal acceptance, reject, all-reject, rollback и prefix reuse;
- same-mode state save/erase/restore; неизменные правила отклонения несовместимого restore;
- streaming/cancel, tool round-trip, long retrieval;
- execution/backend assignment, остальной fusion inventory, особенно layers19–23;
- routes/hits/admissions/upload count+bytes одинаковы для чисто вычислительных кандидатов при одинаковых inputs/output trajectory.

PP-only патч может изменить initial recurrent state и тем самым весь дальнейший decode. Поэтому «в TG он не исполняется» НЕ освобождает от MTP/TG correctness.

Память и эксплуатация: per-device current/peak VRAM при load/PP/warm/restore, arena/scratch/pool growth, host MemAvailable/RSS/pinned/unevictable/Shmem, swap in/out по фазам. Загрузочные swap-пики сохранять, не скрывать исключением cold-run из отчёта. Завершение кандидата — корректное освобождение памяти и обычный guarded rollback, без reset.

## 9. Что не переносить

### MMB / BF16 WMMA / BF16 HC stream pipeline

Код содержит `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`. Это не путь для gfx906, и HSA_OVERRIDE_GFX_VERSION не добавляет поддержку инструкции.

`ggml_cuda_mmb_supported_mmid` в прочитанном donor pin допускает только IQ4_NL expert weights, а не весь наш IQ3_XXS/IQ4_NL/IQ4_XS/Q8_0 inventory. Dense support другого состава не следует путать с MUL_MAT_ID support.

MMB вводит BF16 activation caches и shadow weights. Shadow cap по умолчанию6144 MiB — лимит, не неизбежная allocation. Это всё равно другая модель памяти, не бесплатная настройка на2×16GiB.

Commit `f5daaa3...` исправляет ложное принятие Q6_K без BF16 shadow и освобождение shadow allocations. Это исправления нового donor subsystem, не отсутствующие fixes в нашем baseline.

Свежий первичный report: https://github.com/pwilkin/llama.cpp/issues/24
Windows/TheRock10.1/gfx1151, другой quant: full flags давали corrupted output; отключение только LLAMA_MMB_HC16 устраняло наблюдавшуюся порчу. Это report, не доказательство такого бага на Linux/gfx906. Полезен как regression case для сочетаний флагов и подтверждение необходимости изоляции.

### Retained PM4 runtime / UMA ring

ROCm donor commit:

https://github.com/pwilkin/rocm-systems/commit/91155796e8e1fbcb5f1d6d694f9392c78dd035ca

Он добавляет GFX11/GFX12 encoders и retained HIP graph submission. Готовый gfx906 encoder не подтверждён этим кодом. При наших graphs-off этот путь не выполняется.

Это НЕ тот же механизм, что старый hipGraphExecUpdate PR: здесь ускоряется replay/submission, а не только update. Тем не менее архитектурная поддержка и требование graphs-on исключают его как простой патч нынешней итерации.

Ловушка wrapper: ENABLE_RETAINED_PM4=0 одновременно выставляет GGML_CUDA_DISABLE_GRAPHS=1; его сравнение ON/OFF меняет не один retained-PM4 режим. Также donor `GraphExecSegmented::EnqueueSegment` отключает retained path при включённом dispatch profiling. Поэтому profiler может исследовать fallback, а не timing execution path.

Не запускать install.sh/install-flash-next.sh на benchmark host. Они меняют окружение запуска, runtime prefixes, модель, KV, batch, device и graphs. Не экспортировать HSA_OVERRIDE_GFX_VERSION=11.5.1 или UMA flags на gfx906.

### QSA/TOP_K/GET_ROWS из пакета

Не повторять уже проверенные пользователем концепции из предыдущего обсуждения. Sparse graph требует собственного kernel/packed layout; donor сам сообщает о break-even всего sparse path против своего dense WMMA пути. Отключение модельной sparse selection не является гарантированно точной оптимизацией текущего графа. Не заимствовать это как bypass indexer.

GET_ROWS/mean4 из convolution bundle не включать в заданиеA. TOP_K tie fixes использовать лишь для regression corpus, если возникает новый конкретный mismatch; не обещать новый TG из флага.

## 10. Условное исследование: lazy PLE reader

Источник:

https://github.com/pwilkin/llama.cpp/blob/f5daaa3cfa6358e5dd398911ec741813745a5440/src/llama-lazy-reader.h

В reader: сортировка `(row_id, destination_slot)`, dedup в диапазоне worker, pread квантованной строки, штатный CPU to_float, scatter в исходный порядок. Prefetch использует POSIX_FADV_WILLNEED. В этой реализации std::thread создаются на gather/prefetch, это не постоянный worker pool.

Это чтение PLE-строк, не PLE predecessor-history index и не общий DIO loader. Название on-direct не означает эквивалент нашему load-mode=dio.

Барьер: определить, находится ли конкретная PLE table уже в resident/pinned памяти или отдельно lazy/mmap, сколько стоят reads/faults и в какой фазе. Если таблица resident либо faults не на критическом пути — STOP. Если стоимость существенна, выделять reader/input-materialization отдельно, не cherry-pick `ddaf5214b` со всем QSA graph.

Не менять DIO для остальных весов, NVMe bind, hash arithmetic, indexed history, MTP topology или CPU thread count в том же A/B. Проверять cold/warm read counts, page-cache footprint, host swap и корректность дубликатов/порядка rows. Это может быть задача memory/loading/PP, а не TG.

## 11. Формат результата агента

Для каждого кандидата вернуть:

```
candidate_id:
base_source / base_image:
donor_commit / exact extracted diff:
eligibility: eligible / already_present / unreachable / insufficient_critical_path
actual shapes / devices / kernels:
correctness: pass/fail + first mismatch artifact
primary endpoint and preregistered threshold:
ABBA block values + paired effect:
PP / warm TG / full wall (separately):
acceptance / target call shapes / uploads:
per-device and host memory peaks / swap by phase:
mechanism evidence:
decision: adopt / reject / extra paired blocks
rollback image and guard outcome:
```

Отрицательный результат завершает атомарный эксперимент. Сохранять метрики и причину; не расширять patch scope ради нахождения выигрыша.
