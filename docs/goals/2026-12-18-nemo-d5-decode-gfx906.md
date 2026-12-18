# D5 — NemoChonk single-stream decode on four gfx906: map and routes

Status: **opened 2026-12-18 UTC**, RECON. Production: D4 `nemo-mc-71ae2d18-20261218-d4` (ELF `71ae2d18…`, serving `29fa7be6`, native `b99f2bfe`). Parent goals: [Nemo gfx906](2026-12-17-nemo-gfx906.md), [cold prefill](2026-12-18-nemo-cold-prefill-gfx906.md). Works like GPS, not rails: every probe updates the position and re-ranks routes.

## Assignment (owner, 2026-12-18, verbatim)

> Начинаем D5 — исследование и радикальное ускорение single-stream decode NemoChonk Nano на наших 4×MI50 gfx906.
>
> Основная цель — минимальный TTCR реальных агентских задач High reasoning/code с инструментами. Ориентир — устойчивые 150–180 t/s decode, исследовательская цель 200+ t/s. Сохраняем достигнутый D4 prefill порядка 1800+ t/s на 8–16K, полноценные 350K, качество модели и warm continuation.
>
> Архитектуру менять рекомендуется. PP4, текущее распределение банков, порядок исполнения графа, MTP pipeline, представление данных, арифметика, границы ядер и взаимодействие CPU/GPU не являются обязательствами совместимости.
>
> Выбираем наиболее выгодную для gfx906 арифметику и архитектуру исполнения, затем обеспечиваем детерминированность собственных вычислений. Не оптимизируем исторически сложившиеся ограничения только ради совпадения со старым движком.
>
> Стартовые гипотезы (не ограничиваться ими): amortized/producer-side activation encoding и специализированный W8A8 GEMV n=1/2 (вкл. GDP/DSA); критический путь `Session::decode` (hit/miss, draft, front, tail, head, sampling, backoff, обмены, ожидания) — D3 упирался в ~6.4 мс на hit, для 200 t/s нужно выйти за пределы такой архитектуры; более эффективное speculative execution с обученным MTP; распределение вычислений между GPU (PP/TP/EP, размещение dense/MoE/MTP/head) — сначала измерить транспорт и синхронизацию; более дешёвая арифметика MXFP4 MoE с сохранением качества.
>
> Проверять скорость на одинаковой работе и реальных задачах: фиксированные траектории (target-only и MTP), High AgentOps, API defaults, Advanced, новые независимые задачи, reasoning length, TTCR, acceptance, TTFT, стоимость неудач; расширить выборку относительно четырёх задач D4. Не выдавать сокращение reasoning, изменение sampling или снижение решаемости за ускорение движка. При изменении арифметики — качество против независимого референса и реальная решаемость; согласованность prefill/decode, speculation, prefix reuse, cancellation и rollback. Подтверждённые end-to-end улучшения последовательно интегрировать в main, квалифицировать и деплоить; закреплённый результат — baseline следующего цикла.

## Fixed constraints

- Clock table 1350 MHz / 1000 mV on all four cards (host policy). HBM ~1 TB/s nominal, **~830 GB/s practical streaming** per card.
- All expert banks in HBM, real 350K, warm continuation, D4 prefill ≥ ~1800 t/s at 8–16K.
- Any arithmetic is allowed if it is one coherent target for prefill, decode, MTP, replay and rollback, and real task quality holds.

## D4 discrepancy (resolved)

D4 README "decode per generated token 8.17 ms (High)" comes from lab run `pp_q8jhigh` (tree q8j: 74.1 s / 9066 tokens). `tasks.jsonl` records `pp_q8dhigh` under the same D4 label (tree q8d: 72.146 s / 9066 → 7.96 ms). Same trajectory, two different intermediate trees, neither the release ELF. API 8.60 ms is `pp_q8japi` (q8j). **Neither number was measured on the release ELF**; D5 re-baselines on `71ae2d18` below.

## Current position (D4 release ELF `71ae2d18`, lab `amude:~/strata-rd/d5-20261218/`, prod stopped)

Fixed-trajectory decode (`dec.py`, seed 1234, T .6/p .95/k 32/min-p .02 unless noted; 512 tokens; per-step latency split by MTP outcome):

| Prompt | Mode | t/s | ms/token | hit ms | miss ms | acceptance |
|---|---|---:|---:|---:|---:|---:|
| 42 (LRU code) | MTP | 126.9 | 7.88 | 6.18 | 10.95 | 0.646 |
| 42 | MTP greedy | 138.3 | 7.23 | 6.11 | 10.85 | 0.76 |
| 42 | target only | 94.3 | 10.61 | — | — | — |
| 8192 | MTP | 117.3 | 8.52 | 6.69 | 11.96 | 0.654 |
| 8192 | target only | 87.0 | 11.49 | — | — | — |
| 16384 | MTP | 97.8 | 10.23 | 6.88 | 12.38 | 0.51 (backoff 129 steps) |
| 16384 | target only | 83.8 | 11.93 | — | — | — |

`NEMO_CHAIN_TIMES` (42 tokens): hit n=664: predict 1.06, front done 5.93, tail done 5.83, head 0.43, total **6.27 ms**. Miss n=377: predict 1.22, front 7.78, tail 10.88, total **11.31 ms**.

### Where the time goes (rocprofv3, 42-token prompt)

Per-token weight bytes (GGUF census): target blocks **4.67 GB** (stages 1.18/1.16/1.16/1.18 GB), output head 0.86 GB, MTP layer 0.12 GB; the draft also reads the full head. Bandwidth floor per stage ≈ 1.4 ms.

Target-only: each stage is GPU-busy (kernel union) **2.50–2.63 ms per token**; sequential sum ≈ 10.2 of 11.1 ms. Inter-kernel gaps < 20 µs sum to only ~0.1–0.14 ms per stage. Host bounce copies ~8–10 µs each. **The stage is kernel-bound, not launch-gap- or transport-bound: ~1.8× over its bandwidth floor.**

One MoE+GDP block on GPU2 (critical stream q0, fork stream q1 runs the route concurrently): 288 µs vs 165 µs floor (137 MB). Serial small kernels on q0 alone: wide_norm 8 + prepare 5 + recur 21 + gate_norm 11.5 + update 10 + wide_norm 8.5 + activate 4 + add_route 3 + update 5 ≈ **85 µs**. GDP-only block: 114 µs vs 79 µs floor.

Inefficient GEMVs (n=1, achieved bandwidth): compress 3072→768 (24 CTAs) 26–34 µs ≈ 100 GB/s; GDP out 1536→3072 ~13–26 µs; shared up 3072→4096 26 µs alone / 57 µs while the route runs; expand 768→3072 9–12 µs; router `gate_logits` FP32 6.3 MB 22–34 µs + `select_experts` 11–21 µs (single CTA). Fused GDP input projection 74–92 µs (≈ 660–800 GB/s) and MX experts 31–40 µs (420–530 GB/s) are closer to the floor. Split head `streamed` 214 MB per GPU in 265–310 µs, **twice per token on every GPU** (target and draft), contending with stage work.

## Routes (ranked by measured lever; update as probes land)

1. **Stage efficiency toward the bandwidth floor** (2.5 → ~1.6 ms/stage would give hit ≈ 4 ms, miss ≈ 7 ms). Producer-side activation encoding; fuse residual update + next norm + encode; GEMV shapes that keep all 60 CUs streaming; router GEMV + fused top-k; GDP prepare/recur/gate_norm fusion; avoid shared-up / route bandwidth collisions.
2. **Draft cost and placement.** Full-vocab draft head on all four GPUs costs ~0.3 ms on each card per token and 1.06 ms of predict latency. Reduced-vocabulary draft head local to the MTP GPU; check coverage of generated tokens.
3. **Speculation depth / pipeline.** After 1–2, re-measure: deeper chained MTP (depth 3–4 over PP4), batched verify, miss recovery cost.
4. **Distribution.** Transport/sync costs (probe X) decide whether TP/EP for parts of the block can shorten the serial chain.
5. **MoE arithmetic.** Decode MX experts are bandwidth-bound (420–530 GB/s); cheaper VALU only matters if it raises achieved bandwidth.

## Probe log

- 2026-12-18 R0 baseline and traces above (`runs/b1`, `runs/tr`).
