# Qwen4 gfx906 Prefill Frontier — public journal

Status: active R&D; native, HTTP, vision and actual production qualification
complete. R1 is the new qualified baseline. The full owner journal and operational evidence
remain private. This public copy preserves the original goal verbatim and
records only public technical decisions, policy and aggregate measurements.

## Request (verbatim)

# Goal: Qwen4 gfx906 Prefill Frontier. Agressive Optimization, be brutal

## Цель

Максимально поднять реальный single-stream prefill в GCNStrata на Qwen4-35B-A3B UD-Q4_K_M, 4×gfx906 16 GiB.

Мягкий ориентир: sustained 4000 PP на 32–64K cold context, далее исследовать 5000+ PP. Это направление исследования, не критерий остановки и не требование получить цифру любой ценой.

Decode не является целью этой итерации, но не допускай его существенной регрессии.

## Контекст

Изучи последние коммиты, актуальный runtime, AGENTS.md, goal map, hypothesis ledger и предыдущие R&D receipts.

На момент постановки цели main — `2a8a0972c1e86223309b088d11ec6aef7b48ec1f`.

Текущий QSA prototype: 2000,5 PP на 32K и 2293,5 PP на 64K. Оптимизация opt-in, production qualification открыта. Установи актуальный baseline самостоятельно.

Геометрия Qwen4: 40 trunk layers, hidden 2048, 256 experts top-8, FF512, HC4 rank256, 30 GDN / 10 QSA, GQA8.

Реальные routed quant pairs:
- 24 слоя Q4_K/Q5_K.
- 8 слоёв IQ4_XS/Q5_K.
- 8 слоёв Q5_K/Q6_K.

Все 10240 экспертов резидентны. INT8 KV, 350K context capacity. Между GPU PCIe.

## Начальный вектор P1: Native GCN GEMM

Исследуй специализированные kernels под реальные Qwen4 shapes:

- Native SDOT4, K-quant tile-8, resident grouped MoE.
- FP16 GEMM, rocBLAS/Tensile, собственные GCN kernels.
- HC down+inject, fusion, устранение лишних materialization/conversion.
- LDS, VGPR pressure, occupancy, spills, memory traffic, wave64.

Это мягкий вектор, а не предписанная реализация.

Учитывай, что webzone использует другой bulk MoE backend (`STRATA_PREFILL_MMQ=OFF`). Перенос переключателей сам по себе не доказывает dispatch или performance gain. Глобальный `STRATA_HIP_PROMPT_F16=1` у донора приводил к нарушению качества Qwen4.

Если Native GCN GEMM не даёт достаточного E2E профита, выясняй причины и свободно переходи к другим векторам: GDN, QSA, scheduling, owner balance, pipeline bubbles, phase-adaptive execution или собственным находкам. PP4/PP2 и способы распределения вычислений выбирай по измерениям.

## RECON и планирование

Приступай к реальному профилированию.

Во время планирования пиши временные benchmarks, probes и прототипы, чтобы на уровне отдельных kernels и их зависимостей обнаружить, где теряется производительность.

Изучение кода и доноров — только часть RECON. Основной профит должен идти из собственных измерений на текущей реализации, фактических весах, shapes и routing distribution.

Исследуй критический путь PP, достижимый roofline, compute/memory efficiency, GPU idle, межстадийные ожидания и причины недозагрузки железа. Не принимай сумму перекрывающихся GPU intervals за wall time.

Итеративно углубляй исследование: измерение → гипотеза → эксперимент → рефлексия → уточнение гипотезы.

По результатам сформируй план и переходи к реализации без ожидания отдельного подтверждения.

## Исполнение

Работай автономно длинными циклами:

Профилирование → гипотеза → временный прототип/benchmark → измерение → анализ → реализация → E2E qualification.

План — GPS, а не рельсы. План мнём как глину. Свободно меняй приоритеты, если новые доказательства показывают более перспективный путь.

Не зацикливайся на одном направлении. При неудаче выясняй механизм, из-за которого ожидания не подтвердились, и исследуй следующий вектор.

Детерминированно подтверждённые E2E улучшения интегрируй в main, commit/push, квалифицируй production binary по действующему operational contract. Закрепляй результат как новый baseline для следующих итераций.

После существенных улучшений перепрофилируй бинарник: bottleneck может переместиться.

## Критерии результата

- Воспроизводимый прирост реального cold PP и append prefill на одинаковых входных token IDs; clean E2E измерения без profiler overhead.
- Проверка коротких, средних и длинных контекстов, включая реальные AgentOps workloads.
- Сохранение модели, квантования, полной expert residency, 350K context capacity и численных/runtime-инвариантов. Qualification согласно AGENTS.md.
- Каждый принятый результат подтверждён измерениями, привязанными к source commit, ELF и resolved configuration.

## Источники

GCNStrata:
- https://github.com/0FL01/GCNStrata/tree/main
- https://github.com/0FL01/GCNStrata/blob/main/docs/goals/2026-12-08-qwen4-35b-a3b-gfx906.md
- https://github.com/0FL01/GCNStrata/tree/main/bench/results/2026-12-08-qwen4-pp-pattn-gfx906
- https://github.com/0FL01/GCNStrata/blob/main/docs/goals/ledger.md

Основной донор:
- https://github.com/webzone/strata-gfx906/blob/57471502fcea7db6c958c67e86915ee92ab50b7d/docs/GFX906.md
- https://github.com/webzone/strata-gfx906/tree/57471502fcea7db6c958c67e86915ee92ab50b7d/engine

Дополнительные доноры:
- https://github.com/Niko1221/Strata
- https://github.com/ggml-org/llama.cpp

Самостоятельно ищи новые доноры, включая специализированные GCN GEMM, quantized MoE и gfx906 kernels. Используй nc-lab для RECON с открытым egress, amude для аппаратных измерений. После RECON очищай созданные временные артефакты, сохраняя значимые доказательства.

## Goal journal

Сделай копию этого промпта и начального плана в отдельную цель в `docs/goals/`.

Документ цели — глина. Мни её по ходу исследований. Записывай гипотезы, измерения, удачи, неудачи, причины решений и актуальный baseline.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы.

В финале покажи накопительный PP gain, результаты каждого принятого изменения, отвергнутые подходы, оставшиеся bottlenecks, commit identities и квалифицированную сборку бинарника.


---

## Initial plan and decision rules (public copy)

1. Establish source/ELF/model identity and the actual logical execution policy.
2. Freeze inputs; measure cold short/medium/32K/64K and append requests without
   performance observers. Keep request elapsed time separate from GPU intervals.
3. Profile the critical path and probe actual shapes, quantization and routing.
4. Evaluate exact native MMQ/GDN/HC and scheduling hypotheses with component
   oracles, then matched clean E2E and lifecycle qualification.
5. Accept only reproducible model-preserving E2E gains. Record failures, publish
   appropriate compact evidence and re-profile after an improvement.
6. Preserve model/quantization/residency/context and decode policy. Qualified
   production releases become the baseline for subsequent research; lifecycle
   and recovery guards remain mandatory.

## Public research progression

The initial QSA prototype numbers were not treated as a clean production
baseline. Matched clean controls established the reference used for later
screens. Code inspection and donor comparisons were followed by actual-weight,
activation and shape probes; a backend switch alone was not dispatch evidence.

Native resident MMQ and measured full-group scheduling, exact GDN head
recurrence and exact HC down/injection survived component and E2E checks.
Global fixed tile selection, compact launch grids and several direct/fused HC
variants did not justify inclusion. Donor SDOT4/I8 or global prompt-FP16 paths
cannot be substituted without their own representation and numerical proof.
The model, routed quant pairs, all-expert residency and INT8 KV remain unchanged.

Prefill-only MTP grouping8 was separated from decode spec4/max_t4. The prototype
keeps the original skip frontier and written KV cells. It passed the separate
legacy raw-MTP observer comparison on 36 comparable cases. One partial-prefill
STOP has no state frame; its reset/continuation followups remain covered.

Qualification exposed two observer defects: stdout DONE and the ordered stderr
summary can arrive in either transport order, and a legacy 48-layer diagnostic
admission skipped the 40-layer trunk. The fixes require both completion
boundaries and admit the exact target geometry while retaining every readback
comparison. No numerical gate was relaxed.

## Native R1 checkpoint

Canonical runtime source: `20f1deab2a8a4a180417363cc766913a901f1d10`. Qualified native ELF SHA256:
`5884471adc7c97cd26f26bbf8cde046ffcb5ad921cd4d569b21f1783d81523ce`.

The matched native A/B/B/A suite passes 96 requests. At 32K, PP changes from
1953.83 to 2326.91 (+19.10%);
at 64K, 2214.78 to 2628.44 (+18.68%).
Each cold case produces 512 exactly matched output tokens. The separate long
suite passes through 349000 input tokens: 2031.18 to 2295.81 PP
(+13.03%), with exact 128-token trajectories, full expert residency
and context capacity 350000. These long decode cases are screens.

The 17 recorded append requests per sequence aggregate to
808.01 → 994.46 fresh-token PP
(+23.08%) across two repetitions. Raw AgentOps-derived identities
and inputs are retained privately. This evidence is fixed-input replay and
does not establish live agent task-completion time.

The diagnostic suite separately passes 111 requests, four-owner committed
state/readback gates, park/restore, PP4 disk-snapshot refusal and STOP recovery.
No complete-physical-state or first-logit claim is inferred from observer hashes.
The [public native receipt](../../bench/results/2026-12-08-qwen4-prefill-frontier/public-r1/README.md)
contains per-length PP/TG, control values, aggregation rules and claim limits.

## Policy and remaining release boundary

The native comparison fixes startup prefill-pipe at 512 and omits the request
override. This is a pipeline cost ratio, not a fixed 512-token chunk. It uses
the qualification cache profile. The production-policy comparison must account
for the prior implicit pipe0/cache0 profile explicitly; native matched-policy
gains are not automatically HTTP production gains.

An all-one-token HTTP fixture proposal was rejected before measurements because
it would concentrate MoE routing. Service comparison uses varied public source
and documentation, the actual renderer/tokenizer, fixed IDs across variants and
only a small calibration tail. HTTP policy inheritance/reset and a real image
request are distinct pending service gates. Publication does not imply they ran.

After those gates, the qualified gain is to be deployed and verified against
the exact live binary and logical policy, then used as the new recovery and
research baseline. The operational admission and rollback contract is retained
privately and remains unchanged. A laboratory result is not a deployment claim.

## Next hypotheses and deferred AgentOps milestone

The 4000 PP direction is not yet demonstrated and remains active. Investigate
independent GU/down tiles, resident launch grouping, dense projections,
pipeline fill/drain and prefill-only MTP scheduling with new measurements.
Do not trade model invariants or decode policy for an arbitrary speed target.

After the first qualified release, a permanent `tools/agentops/` harness remains
planned: bounded isolated live agent tasks, independent correctness oracles,
time-to-correct-result plus supporting PP/TG/TTFT, and a separate exact replay
mode. It does not postpone this prefill release. Historical private harness
locations and operational details are intentionally absent from this copy.


## Subsequent service qualification and new baseline

The isolated HTTP comparison passes with the actual prior pipe0/cache0 policy
and R1 explicit512/cache0. The two-observation PP medians are
1819.5 → 2269.1 at 32K
(+24.71%) and 2217.8 → 2629.8
at 64K (+18.58%). These service results combine executable
and startup-policy changes; the earlier native comparison isolates the fixed
policy. Varied public corpus inputs, response/usage and draft counters match.
The separate decode guard actually completes 1024 tokens in each variant.

R1 then passes the actual production gates against its isolated reference:
eight HTTP requests, the 512→0→512 policy controls and one real synthetic-image
request. The live primary PP medians are 2279.4 at 32K and
2628.1 at 64K. All paired responses and draft counters match;
the 1024-token decode guard passes. Full expert residency, INT8 KV and capacity
350000 remain verified, with zero streamed expert blobs in the measured suite.

The running executable matches the qualified source 20f1 and ELF already named
above. R1 is selected as the new production/research baseline; the previous
qualified Qwen4 baseline remains retained for explicit recovery. The earlier
pending entries describe the historical native checkpoint, now superseded by
the [completed service and production result](../../bench/results/2026-12-08-qwen4-prefill-frontier/public-r1/HTTP_VISION.md).
The 4000 PP direction remains active and requires further measured work.
