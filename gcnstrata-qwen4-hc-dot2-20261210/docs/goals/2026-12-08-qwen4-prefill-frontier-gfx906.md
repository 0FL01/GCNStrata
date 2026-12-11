# Qwen4 gfx906 Prefill Frontier — aggressive optimization

Status: active R&D, started 2026-12-08. Source baseline: `2a8a0972c1e86223309b088d11ec6aef7b48ec1f`.
This journal is mutable. Measurements below distinguish clean E2E, instrumented
diagnostics and component probes. Production identity is verified separately.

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

## Initial plan and decision rules

1. Reconcile published source, installed operational contract, actual selected
   config/ELF and real hardware. Bind an isolated lease to the present Qwen4
   selection; recover that selection, never an old Flash-Next profile.
2. Freeze actual input token IDs and establish clean no-prefix-reuse E2E
   baselines at short/medium/32K/64K lengths, reverse-order controls and append
   requests. Existing PP receipts had `STRATA_PREFILL_TIMING=1`; remove the
   variable entirely for speed evidence (even value 0 enables it).
3. Profile owner/chunk critical paths and capture real MoE routing/activations
   and HC shapes. Distinguish compute, padding, staging, host waits and pipeline
   fill/drain. Event sums across GPUs are not request wall time.
4. In parallel, probe actual MMQ products/tile widths/grouping, HC BF16 GEMM
   exact alternatives, and pipeline/owner balance. Donor tile8 is not the
   installed MMQ backend. A fast approximate component is not an accepted
   model-preserving E2E improvement.
5. For each falsifiable hypothesis: component oracle/timing -> isolated
   source prototype -> matched clean E2E -> full lifecycle/long/append/AgentOps
   qualification. Commit accepted defaults and compact reproduction receipts
   to main; record negative evidence. Re-profile after a meaningful gain.
6. Keep decode policy and model/quantization/residency/context capacity fixed.
   Track sustained decode as a regression guard, not this campaign's target.
   Keep unsuccessful prototypes isolated and remove disposable RECON artifacts.

## Initial identity observation

Actual installed service remains healthy Qwen4 with zero queued/in-flight
requests at the preflight snapshot. User's continuing hardware research
authorization and prior client pause apply; the snapshot alone is not a lease.

- Selected native ELF SHA256:
  `719875aa6cc6cd7362173806a2e0b2b77ad5a83516fb3973fecb23f8b44b7ecd`.
- Config SHA256:
  `c4a1815b745ddeab23b749d97bcb72f00a1a4c5cd3b0da38e6e153674cb78d09`.
- Compose SHA256:
  `d13cd5372b39ff8dff4cf21467b4b8edaf22a7040b39bcfd10f31ea6c831ebfb`.
- Existing QSA candidate ELF SHA256:
  `851e6c071694cee16a885dbb3a605cae927341b0d5a0ceedfb10e68da6d41995`.
- Fresh isolated source worktree starts directly at published main
  `2a8a0972c1e86223309b088d11ec6aef7b48ec1f`.
- Benchmark derivatives use the previously verified NVMe mirror. Full
  expert residency and KV capacity must be rechecked in every launch.

## Initial source findings (not performance claims)

- All three real quant pairs take the native grouped MMQ path in this build.
  Legacy direct/ring-direct guards exclude FF512 K-quants.
- Host grouping uses groups of 16 experts and maximum-row padding; existing
  exact group sorting and per-product tile hints are measurable hypotheses.
- HC BF16 fallback and existing exact clones need Qwen4 shape qualification;
  old geometry gates exclude the current model.
- Prior QSA speed numbers include event instrumentation. Establish a clean
  baseline before adding them to a cumulative performance claim.

## Measured frontier: rounds 01–03

The clean QSA ABBA baseline is now **2037.7 PP at 32K and 2332.5 PP at 64K**
(two observations/arm); same-ELF QSA-off is 1952.1/2211.7. Short context spread
does not justify a small-length gain claim. Exact output IDs and draft counters
match. This is a research baseline, not a newly selected production release.

Actual-weight and activation probes support three runtime candidates: resident
MMQ pointers/group scheduling, exact GDN head recurrence, and exact HC down plus
split-three LDS injection. The runtime defaults remain off. The complete compact
[receipt](../../bench/results/2026-12-08-qwen4-prefill-frontier/README.md) records
ELFs, source identities, measurements, negative findings and recovery.

Decisions after measurement:

- Native K-quant arithmetic stays unchanged. Resident alone saves 4.9–6.6% in
  the measured MoE chains; routing/order can matter more. Initial descending
  sorting is not the runtime's ascending full-group policy; measure that exact
  policy and tails next.
- Reject global fixed-J, not routing-adaptive J. Unsorted Q4_K J16 improves,
  while sorted/default J is still fastest in the initial captures.
- GDN recurrence roughly halves its component time with bitwise y/state parity.
  Enable the actual head dispatch in E2E; leave convolution unchanged.
- HC down and injection have useful exact candidates; up does not yet justify
  replacement. Larger LDS tiles and naive direct narrow GEMM lost.
- PP4 owner service imbalance is only about 5–6%. Fill/drain and a 2.4–2.6 s
  last-owner MTP prefill callback are distinct critical-path opportunities.
  MTP_STAGE0 is not active under the current PW0 contract.
- Donor SDOT4/I8 paths use a different bulk backend/activation representation.
  No global prompt FP16 conversion or weight requantization is admitted.

Round 04 compares isolated and combined runtime changes in clean E2E, following
component parity on actual captured inputs. The 19 real AgentOps inputs have
been rerendered through the current Qwen4 frontend; all 17 within-task transitions
retain exact prefix identity. Lifecycle/append and long-context gates follow.
The next MTP hypothesis is prefill-only grouping with unchanged draft policy and
the same written KV cells, not a decode/MTP model redesign.

