# Goal: Qwen3.8 Flash Next LOOP T2 — Unified Reentrant Execution & Speculative Wavefront

Переходим к архитектурному R&D для LOOP T2. Наша цель — устранить root cause падения производительности, а не продолжать бесконечно оптимизировать отдельные kernels текущего serial Loop runtime. Действуем агрессивно, допускаем архитектурные изменения и контролируемые численные риски, если получаем реальный performance gain. При этом сохраняем корректность state management, MTP, качество модели и полный context. Изучи контекст, предыдущие goals, исходники, remote и сохранённые receipts. Не начинай RECON с нуля.

## Context / Baseline

`/home/bench/ai/llama-mi50-lain`; GCNStrata последний Loop research main `be4e0c3b`, benchmark host: 4× gfx906 16 GiB, Xeon E5-2698B v3 / AVX2, 128 GB RAM; Qwen3.8 Flash Next B3 Abliterated Q4_0, 393216 / YaRN 1.5. LOOP T2, native MTP mandatory. Production обычный T1 `58aea813`, не последний Loop candidate. Сохраняй рабочий production вне GPU maintenance windows.

Изучи `docs/goals/2026-12-01-qwen38-looped-full-context-gfx906.md`, `docs/goals/2026-12-02-loop-t2-decode-{profile,implementation}-gfx906.md`, `artifacts/loop-decode-impl-20261202/p3/`, `artifacts/qwen38-looped-recon-20261201/`, `artifacts/qwen38-decode-recon-20261128/`, предыдущие V3/V4/V6/V7/V8 goals. Последний квалифицированный Loop: 64K cold PP ~612, 384K ~553 t/s; 64K pooled TG 36.16, +32 34.29, +512 35.04. Zero-copy CPU expert role view, Project4, GDN_SEG + NO_PCIE_GROUP, 4096/K4 prefill, serial native MTP W2. Проверь актуальный source, ELF, configuration и receipts, не принимай числа из плана за свежие измерения.

## Root cause / Objective

64 logical вместо 48 физических, падение больше цены дополнительной глубины. Потерян stock speculative pipeline, serial verifier шесть visits, repeated GPU1/GPU2; dispatch, state и handoff не рассчитаны на несколько окон, отключены stock fast paths, статическая residency и отдельный memory management. Перестать рассматривать LOOP как отдельный serial inference engine. Построить shared-weight pass-aware execution, переиспользовать logical layers, reentrant pipeline, speculative windows, state journals, async verifier, expert cache, known-token prefill, prefix state management. KPI — time-to-successful-agent-task. 45–50+, далее 55–70+ sustained TG, bulk PP 1000+, reused TTFT — research targets. Не подгоняй workload и quality budget.

## P0 — Reproduce & Price

Собрать финальный Loop baseline из main или проверенного release source. Подтвердить оптимизации реальными dispatch receipts, воспроизвести C04 и retained 10K/29K/64K; отдельно W1/W2, PP/TG, target/draft/commit, CPU wait, owner visits. Добавить bounded sustained generation test. Зафиксировать baseline для A/B. Сначала discriminating tests, qualification только перспективных кандидатов.

## P1 — Logical DAG & Reentrant Scheduler

Изучи `include/strata/core/loop_plan.hpp`, `Verifier::{pl_launch,service,done,pl_finish,pl_commit_async,wait_commit,prelaunch}`. Не пиши весь verifier с нуля. P1.1: раздели PhysicalLayerId, LogicalLayerId, OwnerId, PassId, WindowId, BranchId, GenerationId, StateSlot. Physical weight ownership не зависит от числа passes, state — по logical layer и branch. Определи dependencies, lifetimes, anchor/message ownership, credit lifecycle, commit/discard/drain, reuse после GPU/CPU completion.

P1.2: standalone host-side prototype с настоящим LoopPlan. 64K+32 из `p3/fast64/metrics.json`: визиты 0/1/2/1/2/3: 6.950, 8.897, 6.419, 5.697, 10.796, 9.954 ms; other 3.500 ms; useful 1.7902/window. Уже 16215 placements passed, mixed-depth toy 35/35, partial commit 136/136. Fit по двум K2 hardware traces: K3/K4 −0.54%/+2.31%. Не GPU parity. Перенеси полезные invariants в реальные tests.

P1.3: сначала known-token native async, не speculation. Один workspace на owner в момент времени, repeated 1/2, live windows, независимые pass-specific histories, ordered commit, GDN/QSA/PLE/MTP parity, STOP/drain/cancellation. K1/K2/K3/K4 на одинаковом arithmetic path. Локализуй bottleneck, если не работает или overlap не окупается.

## P2 — Speculative Window Availability

Изучи stock coupled MTP, fresh/promoted windows, forced chains, penalty-aware sampling, rollback и old-C. Не приравнивай acceptance одного draft к valid promotion окна. P2.1: не запускать target B, только предполагаемое B. Регистрировать earliest B ready, correct input rows, ancestry, predicted/actual commit length, full-window promotion, real lead, lookahead cost и GPU idle intervals. Раздельно greedy и sampled+penalties, reasoning/code/AgentOps, не только C04. P2.2: discrete-event model с реальными P2.1. Для 64K+32 при ready 8 ms: serial 34.29, 40/60/80/100% promotion → 40.74/44.96/49.07/52.68 t/s; с 2 ms/round и 80% — 46.69. Это simulation, не GPU throughput. Break-even с actual lead, waste, journal, CPU pool contention, HBM. Если не окупается — изменить drafter/chain до тяжёлой интеграции.

## P3 — Reentrant Speculative PW2

Только после P1/P2. Two live windows, независимо владеющие ресурсами. Не использовать общий mutable `loop_drive->d` без изоляции. Per-window ExpertDispatch, mapped handoffs, immutable first-pass message, anchor slots, branch-specific GDN/QSA, versioned residency, sampler/penalty history, MTP KV. Минимизировать duplication scratch и не дублировать physical weights. B до verdict A если окупается; не задерживать senior A, reuse выполненных визитов при promotion. Discard/drain, точное восстановление. Forced reject на каждой позиции, partial acceptance, EOS/cap/STOP, cache restore, long continuation. Ни одного неподтверждённого full-depth target токена в output. Сравнить serial W2 vs reentrant PW2 на том же model/placement/profile/fixtures/sampler: warm uninstrumented ABBA, useful TG, actual promotion, waste, CPU wait, target critical path, GPU occupancy, memory, p95/p99 и agent wall. При проигрыше выяснить источник и сменить подход, не косметический tuning.

## P4 — Adaptive MTP Width

W2/W3/W4 поверх победившего пути. `https://github.com/iamwavecut/ninfer-all` pin `6a5a4feb122c05b9b5a110ab67bb88d744c48240`, `src/runtime/contract/mtp_adaptive.h`. Expected committed tokens / full round cost, survival, latency, depth. T2 ≠ W ≠ credits. Сначала фиксированные widths, затем controller если нужен.

## P5 — Opportunistic Mixed-depth Batching

Не начинать с mandatory fusion. Предыдущая component probe на benchmark host: реальные B3 Q4_0/Q4_1 GGUF, current linked ExpertPool, два W2 vs W4, 16 пар/комбинацию, bitwise, 0 major faults, 2 cores. При overlap 0/50/100% gains Q4_0 +0.6/+6.5/+0.5%, Q4_1 −0.7/+6.8/+1.5%. 342 близкие W2 пары T1 all-hit L16–31 дают ~20% экономии expert bytes при union; proxy, не T2 evidence. Модель 32K/K4: unmerged 58.047 s; forced, 0/10/20/25/30% reduction → 72.771/67.032/61.818/58.861/55.555 s. Mandatory rendezvous NO-GO без крупного component gain. P5.1 actual paired pass0/pass1 route/activation tape, overlap/shapes/traffic/opportunities. P5.2 один leased GPU: W2+W2 vs grouped W4, same physical/different passes, pass-specific LoRA, independent recurrent state, price prepare/execute/combine. P5.3 opportunistic ready-only, bounded waiting; если fusion не окупается, сохранить scheduler и двигаться дальше.

## P6 — Donor Research / Self-Speculation

`https://github.com/kaist-flexml-lab/loopspec` pin `41aa710ed7c9ce908cffa03597be5d1df19d7b56`: `sglang_recurrent/loopspec/{pipeline.py,executor.py,cuda_graph.py,batch_pool.py,metadata.py,branching/manager.py,branching/decode_slots.py,sampling/rejection.py}`. `https://arxiv.org/abs/2609.17184`, `https://arxiv.org/abs/2611.19649`, `https://arxiv.org/abs/2610.21594`, `https://github.com/alesha-pro/Strata`, `https://github.com/jasontitus/loopedqwen-next`. Не переносить SGLang/CUDA напрямую. L31 не полноценный T1 final residual. Учесть цену Coda/readout и точность. Сначала existing MTP chains, early residual readout, lightweight learned readout если оправдан, suffix/ngram для AgentOps, DFlash2. Не обучать новый drafter без экономики на real task wall.

## P7 — Memory Hierarchy & Placement

После рабочего scheduler перепрофилировать HBM/CPU waits. Loop-aware expert profiles, adaptive placement, zero-copy roles, VRAM borrowing, shared weights, weighted stages. Проверить cuts 10/23/36, 12/24/34, 16/24/32 и иные по measured cost. Для 16/24/32 две центральные карты по 8 физических core, 16 logical; повысить core residency, не перегрузив Prelude/Coda. Не считать capacity/hit-rate доказанными. Не начинать с physical unroll (~21 GiB копия core experts), full TP4 проигрывал — не повторять без новой гипотезы.

## P8 — Prefill / TTFT

Known-token prefill на победившем scheduler. Short append 32/64/128/256/512; reused contexts 10K/32K/64K; bulk 4096/8192; persistent slabs, pass-aware MTP catch-up, prefix restore, incremental checkpoints. Восстановить stock fast paths где можно; не переделывать глобально prompt path, пока critical path в decode.

## Execution Methodology / Finish Line

План — GPS навигатор, а не рельсы. Работай автономно длинными циклами: RECON → measured baseline → hypothesis → minimal prototype → component test → real A/B → parity → analyze → reprofile → next iteration. Атомизируй задачи, не делай огромный patch stack без промежуточных измерений. Каждое успешное изменение должно иметь отдельный измеряемый результат. При неудаче выясняй почему гипотеза не подтвердилась, фиксируй negative result, меняй направление. Не зацикливайся на одном kernel или одном варианте scheduler. Используй general subagent для review критичных изменений state ownership, memory lifetime, scheduler dependencies и rollback. Основной R&D и реализацию веди самостоятельно.

Создай отдельный goal, скопируй туда этот план и пользовательскую подсказку. Документ цели — глина, его можно мять как угодно по ходу работ. Фиксируй туда удачи, неудачи, изменения гипотез и следующие решения. Работай в isolated worktree. Соблюдай GPU lease, memory guards и watchdog. Не ослабляй защитные механизмы для получения красивых t/s. Допускай контролируемое изменение numerical path при сохранении математической корректности и качества. Не требуй ненужного bitwise parity между принципиально разными корректными вычислительными путями, но сохраняй exact state/rollback contract.

Успешные оптимизации после qualification закрепляй отдельными commits и push в main как новый baseline для последующего R&D. Не выкатывай экспериментальный Loop поверх рабочего T1 автоматически. После экспериментов восстанавливай production и делай cleanup мусора, сохраняя воспроизводимые receipts и полезные artifacts.

Нужен реально работающий быстрый LOOP T2, а не очередной архитектурный proposal. Продолжай, пока остаются перспективные проверяемые гипотезы. В финале покажи исходный и финальный PP/TG/TTFT, sustained throughput, AgentOps task wall, measured promotion rate, реальные аппаратные gains, memory cost, correctness evidence, неудачные направления, оставшиеся bottlenecks, source commits, build receipts и ELF SHA, состояние production, reproducible rollback. Не заканчивай на составлении плана. Переходи к реализации и измерениям. Коммиты/пуши делать.

Дополнение пользователя: использовать согласованный канал доступа к стенду. Остановка сервиса и ручная выкладка LOOP T2 были разрешены для этого исторического окна.
