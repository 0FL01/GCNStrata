Ускоряй завершение текущего тестирования, не закапывайся в бесконечные qualification cycles.

Доведи текущий LOOP T2 candidate до рабочего состояния, зафиксируй доказанные оптимизации, собери бинарник, проведи необходимые финальные проверки и переходи к следующему архитектурному R&D.

Не нужно повторно прогонять все уже пройденные gates без конкретных оснований. Используй накопленные receipts, проверяй только изменившиеся execution paths и необходимые release invariants.

Цель — существенно ускорить LOOP T2 на наших gfx906 ×4 16 GiB, а не получить ещё +1–2% после нескольких часов тестирования.

# Новый R&D: Parallel Execution & Weight-Stationary Prefill

## Objective

Пересмотреть execution architecture с целью максимально эффективного использования всех четырёх GPU для одного агентного workload.

Сейчас карты преимущественно используются как распределённое хранилище модели с последовательным layer execution. Необходимо исследовать возможность их параллельного использования для вычисления текущего target window и prefill, а не только speculative future windows.

Основной KPI — Agent Task Execution Time (TTFT + Prefill + Decode + Cache overhead).

Research targets:

- Bulk PP: 1000–1400+ t/s.
- Sustained TG: 55–70+ t/s.
- Hot append TTFT: субсекундный на типичных agent turns.

Это исследовательские ориентиры, не ограничения на выбор подхода.

## P0. Завершение текущего R&D

- Закончи текущий AgentOps ABBA.
- Выбери победителя на основании matched task wall, correctness и measured TG.
- Используй уже пройденные 64K/sustained/state gates.
- Проведи необходимый full-context gate для выбранного кандидата.
- Закрепи результат в main и собери release ELF.
- Заверши текущую цель, не расширяя её бесконечно.
- Переходи к новому R&D от полученного baseline.

## P1. Weight-Stationary Prefill

Это основной кандидат на существенное ускорение PP.

Текущий chunk-major execution многократно загружает одни и те же expert weights для разных chunks.

Исторические hardware receipts:

- Chunk2048: 123840 expert blob submissions на 16K.
- Chunk4096: 61920 submissions.
- Приблизительный эквивалент объёма весов на один 4096 chunk — 42.8 GB.
- GPU2 — около 15.7 GB на chunk.
- Увеличение chunk4096→8192 уже давало +11.3% PP, но уменьшало доступную expert residency.

Нужно разделить compute tile size и weight-reuse superbatch.

Исследуй архитектуру:

```text
Compute tile: 2048/4096
Weight-reuse group: 8192/16384/32768

Load expert weights
→ execute ready tile A
→ execute ready tile B
→ execute ready tile C
→ release weight group
```

Не увеличивай пропорционально весь GPU scratch.

Используй отдельные residual/activation banks, persistent staging, shared expert weights и bounded compute workspace.

Атомизируй исследование:

1. Реальный физический B3 layer, настоящие weights и routing.
2. Baseline: несколько независимых MMQ tiles.
3. Prototype: один weight load, несколько ready tiles.
4. Измерить H2D bytes, staging, gate/up/down, dequant, combine, peak HBM.
5. Проверить numerical correctness.
6. Измерить полный layer wall.
7. Интегрировать минимальный execution path.
8. Проверить влияние на существующий PP4/K4 и TTFT.
9. Перепрофилировать.

Не вводи обязательное ожидание всех tiles. Предыдущий forced mixed-depth batching уже показал, что rendezvous может уничтожить весь профит.

Исследуй opportunistic weight reuse и layer-local scheduling.

Доноры:

https://github.com/FMInference/FlexGen

https://arxiv.org/abs/2411.11217

https://github.com/kvcache-ai/ktransformers

https://github.com/alesha-pro/Strata

Изучи implementations и применимость конкретных механизмов к нашему gfx906 runtime, а не просто README.

## P2. PP4 + Opportunistic Expert Parallelism

Использовать GPU0/GPU3 как дополнительные expert compute owners для recurrent core на GPU1/GPU2.

Не дублировать модель целиком.

Идея:

```text
GPU0: Prelude + remote expert cache for GPU1
GPU1: Core A + local state
GPU2: Core B + local state
GPU3: Coda + remote expert cache for GPU2
```

Когда внешний GPU свободен, он может вычислять часть routed experts текущего target window.

Вместо передачи expert weights через PCIe или CPU execution передавать activations и возвращать computed expert contributions.

Внутренние доноры уже есть:

- `include/strata/core/remote_experts.hpp`
- `src/core/remote_experts.cpp`
- `src/core/remote_expert_opt.cu`
- `src/core/peer_experts.cpp`
- `PeerPrefill`
- `Prefill::set_stage_helper()`

Текущий LOOP запрещает совмещение remote experts с layer split. Выясни реальные архитектурные ограничения, адаптируй существующую реализацию, не пиши всё с нуля.

### RECON evidence

На actual T2 routing tape:

`benchmark host:~/strata-rd/qwen38-looped-20261201/mtp-serve-run-20261203-035632/capture/routes.bin`

194560 route entries, 152 verifier windows.

На первых 96 windows выбран hot CPU-miss complement, на оставшихся 56 измерена потенциальная coverage.

GPU1 / GPU2:

- 128 remote slots: 33.6% / 22.1% CPU jobs.
- 256 slots: 49.3% / 34.8%.
- 512 slots: 64.7% / 51.3%.

512 slots на каждом helper GPU требуют примерно 1350 MiB HBM на карту и потенциально снимают 57.4% distinct CPU jobs двух центральных owners.

Это offline routing replay одной траектории, не measured E2E gain.

### Execution

Начни с standalone component replay:

- Реальный CPU expert path.
- Local GPU experts.
- Remote GPU experts через mapped host.
- Remote GPU experts через P2P.
- Compact activations / partial contributions.
- W1/W2/W4.
- Реальные routing patterns.

Измерь:

- Dispatch latency.
- Transfer latency.
- GPU execution.
- Return/combine.
- CPU wait reduction.
- Actual exposed critical path.
- HBM cost.

Затем bounded integration в существующий reentrant scheduler.

Исследуй 128/256/512 slots, используй helper только если он действительно свободен и remote execution экономически выгоднее CPU path.

Не задерживай senior window ради helper work младшей ветви.

Проверь interaction с speculative credits, promotion, rollback, shared expert residency и pass-specific state.

Приниай решения по measured task wall, а не GPU utilization.

Внешние доноры:

https://github.com/efeslab/fiddler

https://github.com/sgl-project/sglang

https://github.com/iamwavecut/ninfer-all

## P3. Selective TP2 / Hybrid PP-EP-TP

Не возвращайся к полному TP4 без новой архитектурной гипотезы.

Предыдущий TP4 проигрывал из-за коммуникаций, Hyper-Connections и replicated operations.

Но selective TP2 только для дорогих recurrent core operations может иметь другую экономику.

Исторические измерения нашего стенда:

- P2P bandwidth: 5.0–5.2 GB/s.
- TP2 graph hop 10 KB: 9 us.
- TP4 graph hop 10 KB: 28.2 us.
- TP2 graph hop 20 KB: 15.5 us.
- TP4 graph hop 20 KB: 51.3 us.

Изучи гибридную архитектуру:

- GDN/QSA state owner-local.
- HC по возможности не шардировать.
- MoE experts распределять целиком.
- Большие dense projections — selective TP2.
- Маленькие операции — local owner.
- Shared physical weights между recurrent passes.

Сначала отдельные операции, затем полный recurrent layer с actual communication cost.

Не выдавай ускорение отдельного GEMV за ускорение inference.

## P4. Partial Speculative Child Reuse

Текущий scheduler требует корректного полного следующего W2 input для переиспользования speculative visits.

На реальной AgentOps tape:

- Первый predicted input совпал в 71/145 случаях.
- Полный W2 input совпал в 52/145.

Исследуй возможность сохранить корректную первую строку при неправильной второй.

Row-granular promotion, state journals, partial child commit, достроение следующей строки после target verdict.

Проверь W1/W2 numerical semantics, causal histories, QSA state, GDN recurrence и MTP.

Не допускай неподтверждённых токенов в output.

Доноры:

https://github.com/kaist-flexml-lab/loopspec

https://arxiv.org/abs/2609.17184

https://arxiv.org/abs/2611.19649

Изучи progressive verification, branch ownership и opportunistic lane scheduling.

## P5. Hot Append / AgentOps TTFT

Не забывай про уже полученные результаты K3 known-token prefill:

- 10K +32: 1834→650 ms.
- 32K +32: 1670→812 ms.
- 64K +32: 1417→499 ms.

Сейчас этот path не выбран автоматически из-за различий numerical arithmetic и дальнейшей генерации.

Действуем агрессивно, принимая контролируемые численные риски.

Не требуй обязательного bitwise совпадения между математически корректными, но разными execution paths, если качество, state correctness и реальные результаты задач сохраняются.

Исследуй quality-aware admission для short append, crossover W2/W4/W6 и K3/K4.

Не теряй уже доказанные преимущества incremental prefix snapshots.

## Execution Methodology

План работ — GPS навигатор, а не рельсы.

Используй текущий план как карту гипотез. Начинай с наиболее перспективного направления по measured critical path.

Работай автономно длинными итеративными циклами:

```text
Profile
→ Hypothesis
→ Donor research
→ Minimal prototype
→ Component benchmark
→ Real GPU A/B
→ Analysis
→ Integration
→ Reprofile
→ Next iteration
```

Атомизируй задачи.

Не делай огромный patch stack без промежуточных измерений.

Если гипотеза не подтверждается, выясняй почему, пересматривай архитектурные предположения и пробуй другие подходы.

Не зацикливайся на одной оптимизации.

Не трать часы на qualification заведомо слабого кандидата. Используй короткие discriminating experiments. Длинные тесты оставляй для реально перспективных комбинаций.

Если профит детерминированно получен — коммит и пуш в main после необходимых проверок. Далее это новый baseline для последующих правок.

После существенных изменений перепрофилируй бинарник, bottleneck может переместиться.

Используй general subagent для ревью критичных архитектурных изменений, memory ownership, concurrency и rollback.

Создай новую цель и скопируй туда план и мою подсказку.

Помни, что документ с целью — глина, её можно мять как угодно по ходу работ. В эту глину записывай удачи, неудачи, измерения, опровергнутые гипотезы и следующие решения.

Сохраняй полный 393216 context, YaRN, LOOP T2, native MTP и качество модели. Не ослабляй watchdog и memory guards.

Соблюдай GPU lease и rollback protocol.

После RECON и экспериментов делай cleanup временного мусора, сохраняя необходимые research artifacts.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы.

В финале нужен рабочий быстрый бинарник, измеренные PP/TG/TTFT, AgentOps task wall, реальные аппаратные gains, неудачные подходы и оставшиеся ограничения.

Не заканчивай на составлении плана. Переходи к реализации.
