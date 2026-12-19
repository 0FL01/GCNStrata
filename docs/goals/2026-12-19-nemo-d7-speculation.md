# D7 — decode speedup through speculative-execution architecture (selective Top-2, cheaper restart)

Status: opened 2026-12-19 15:00 UTC. Baseline: production D6c (`839cd26a`, ELF `f680ffc3`). Branch `research/nemo-d7`.

## Assignment (verbatim)

Следующий раунд R&D — D7. Цель: существенно ускорить decode через изменение архитектуры спекулятивного исполнения. Основные направления — selective Top-2 и удешевление restart. Рассматривай их совместно, архитектуру движка менять можно и рекомендуется.

Baseline — продовый D6c. Используй накопленные измерения D6, AC/census, архивы экспериментов и записанную сессию OpenCode из 32 запросов.

Что уже знаем:
- Reasoning на 90–138K, T=1: acceptance 62,4%, fresh MTP 69%, target argmax 86,2%, Top-2 coverage 74,4%, Top-4 84,2%.
- Второй кандидат при margin < 1 примерно на 25% позиций потенциально даёт +5,8 п.п. acceptance.
- Исторически на длинном контексте hit ~4,4 мс, restart ~10,3 мс. При этих предпосылках бюджет дополнительной работы Top-2 до безубыточности ~0,34 мс/токен в среднем, или ~1,36 мс на активированную позицию. Перемерь на D6c.
- В текущем конвейере остаются незанятые вычислительные и временные ресурсы GPU из-за зависимостей между стадиями. Исследуй возможность использовать их для полезной спекулятивной работы.
- D6c на идентичном OpenCode replay: 328,9 с, 36990 generated, 166,4 t/s, acceptance 67,28%.

Selective Top-2. Выясни, где и когда вторая ветка экономически оправдана. Исследуй совместное вычисление кандидатов, частичное продвижение альтернативной ветки, переиспользование загрузок весов и промежуточных вычислений, размещение альтернативной работы в свободных слотах конвейера. Не ограничивайся фиксированным margin, глубиной и числом кандидатов. Учитывай совместную работу с Copy12. Оптимизируй ожидаемую стоимость получения подтверждённого токена.

Restart. Разбери на уровне GPU timeline, зависимостей и состояния, какая работа при промахе действительно неизбежна, какая выбрасывается и какую можно сохранить, выполнить заранее или перекрыть. Исследуй другую организацию committed/speculative state, частичный restart, раннее продвижение правильной ветки, изменение границ стадий и глубины конвейера. Если фундаментальное ограничение заложено в текущей архитектуре — перепроектируй её.

Особенно интересна композиция этих направлений: насколько далеко нужно продвинуть альтернативного кандидата, чтобы при попадании в него существенно удешевить промах, не оплачивая полную вторую ветку. Это гипотеза, не предписание реализации.

При планировании уже проводи эксперименты: временные прототипы, микробенчмарки, counterfactual replay на реальных трассах, измерение критического пути без искажений профайлера. Установи экспериментально достижимые пределы и стоимость механизмов. Не отбрасывай архитектурную гипотезу по результатам одной неудачной реализации.

Привлеки @general для независимого исследования архитектурных альтернатив, Gravedigger-аудита отклонённых гипотез и ревью. Если мешает VRAM, пересмотри ранее исследованные способы её освобождения под конкретную выигрышную архитектуру.

Ориентиры: устойчивые 180–190+ t/s на длинном OpenCode reasoning, 205–220+ на High, дальнейшее сокращение 328,9 с на идентичном replay. Не останавливайся при достижении ориентиров, если остаются перспективные проверяемые гипотезы.

Главный критерий — измеренный E2E выигрыш на одинаковой полезной работе. Проверяй отдельно hit, miss, alternative hit, стоимость неудачной спекуляции, acceptance, ms/token, TTCR и VRAM. Добавь независимые траектории, чтобы не оптимизироваться под одну запись. Не считай ускорение на reasoning-петлях репрезентативным результатом.

Сохрани точную семантику target sampling и seeded replay, детерминизм состояния, 350K, качество, warm reuse, prefill и API. Не меняй параметры генерации ради ускорения. Полный набор квалификационных проверок перед выкладкой.

Работай автономно длинными исследовательскими циклами. План — GPS, а не рельсы. Меняй приоритеты по результатам измерений, после каждого существенного выигрыша перепрофилируй новый baseline. Создай goal D7, сохрани туда исходную постановку, веди ledger удачных и неудачных экспериментов с доказательствами.

Коммиты, push в main/master, остановка продакшена для лабораторных окон и выкладка квалифицированных победителей разрешены. Чужие изменения не трогай.

Я ушёл спать. Вопросов не задавай, принимай инженерные решения самостоятельно. Не заканчивай на RECON, плане или первом успешном ускорении. Продолжай исследование и реализацию, пока остаются содержательные гипотезы. В финале оставь лучший проверенный healthy прод, воспроизводимые измерения, артефакты и оценку оставшихся фундаментальных ограничений.

## Recovery pointers

- Lab: `amude:~/strata-rd/d5-20261218/` (build.sh, abdec.sh, dec.py with `cap:` prompts and `APIMODE=1`, gpujob, stop.sh/restore.sh, rel*/switch), D6 data `~/strata-rd/d6-20261219/` (captures `cap/run1..3`, AC census `AC/census/probe.jsonl(.eng)` with per-position records, analyzer `AC/analyze.py`, replay harness `AB/replay/` with the 32-request capture `AB/cap_d5h`). D7 lab dir `~/strata-rd/d7-20261219/`.
- Replay A/B method: seed from SHA-256 of the stripped request body (lab-only `NEMO_LAB_SEED` patch in `eng/ab_*` adapter copies); all replies must match the capture.

## Log

### B0 — D6c baseline (2026-12-19 15:00–15:19 UTC, prod stopped, `~/strata-rd/d7-20261219/base/`)

Real OpenCode prompts from three independent sessions, API sampling (T=1), 1024 tokens each, `NEMO_CHAIN_TIMES=1`:

| prompt | ctx | t/s | acceptance | steady total (A / B / C) ms | restart ms (S0 / S1 / S2 / S3 / head cumulative) |
|---|---:|---:|---:|---|---|
| run1/0010 | 90287 | 161.9 | .648 | 4.04 (4.02 / 3.72 / 3.46) | 9.67 (2.28 / 4.61 / 6.91 / 9.25 / 9.66) |
| run1/0013 | 137886 | 160.1 | .659 | 4.13 (4.11 / 3.77 / 3.88) | 9.86 |
| run2/0008 | 117607 | 159.1 | .634 | 4.05 (4.04 / 3.72 / 3.75) | 9.73 |
| run3/0030 | 125061 | 155.9 | .617 | 4.09 (4.07 / 3.76 / 3.76) | 9.75 |
| run3/0093 | 89218 | 158.7 | .628 | 4.06 (4.04 / 3.72 / 3.63) | 9.66 |

Cost model `acc·4.07 + (1−acc)·9.75` ≈ 6.1 ms/token at .64 (matches ~164 t/s). Per steady cycle GPU 0 is busy ≈4.0 of 4.07 ms (MTP 1.1–1.4 + S0 2.3–2.5 + head share), GPUs 1–3 idle ≈1.3 ms; during a restart each GPU is busy ≈2.3 of ≈9.7 ms. An alternative hit priced like a hit saves ≈5.7 ms; +5.8 points at 25% activation ⇒ ≈0.33 ms/token gain, ≈1.3 ms budget per activation.

### R1 — restart anatomy (agent RS, `~/strata-rd/d7-20261219/RS/`)

- Host-timestamped restart at 90K (instrumented 160.45 vs 161.86 t/s, same digest): corrected token S0 0→2.37, S1 →4.70, S2 →7.02, S3 →9.38, head →9.79 ms; B′ MTP+pick 2.40→3.60, B′ S0/S1/S2-prefix →5.88/8.16/9.31; C′ chain 5.92→7.19, C′ S0 →9.55; joined 9.80 ms. Occupied spans per GPU 9.47 / 4.61 / 3.46 / 3.67 ms (GPU 0 saturated by MTP + S0; GPUs 1–3 idle 5–6 ms). Failed steady speculation 4.08 ms discards ≈6.0 GPU-ms of B/C work, failed restart speculation ≈8.1 GPU-ms — mostly overlapped, not recoverable wall time. Nothing after the divergence is reusable (embeddings, GDP state, queries, KV are token dependent); ring flush is metadata only.
- **Oracle recovery by alternative progress** (corrected token pre-run through a prefix, then recovery timed; 138K, 350 restarts, identical digests): none 10.01 ms, S0 7.59, S0+S1 7.59, S0+S1+half S2 7.67. Past S0 the descendants' refill is critical (C′ in 87/87 at depth 2, B′ in 87/87 at depth 3). ⇒ an alternative advanced through S0 saves ≈2.4 ms, not the 5.7 ms hit/miss difference; break-even ≈0.54 ms per activation at margin<1 (202 alternative hits in 894 activations, census) or 0.136 ms/token; even a free S0 alternative gives ≈164 t/s. Larger gains need the alternative's descendant pre-advanced too (a second branch), while GPU 0 is already saturated.
- State mechanics for an S0 sibling: own GDP bank from the committed parent (≈0.94 MiB/block, ≈7.5 MiB for stage 0), own residual/edge, shadow DSA KV/index rows (1.3 KB/layer); the three-bank ring needs a fourth bank or to recycle C.
- Rejected prototypes (API, 1024 tokens, identical digests): restart-aware Copy8 90K 161.86 → 161.42, 138K 160.22 → 160.34; elastic stage-2 frontier 90K 161.86 → 161.33 (restart 9.67 → 9.71).
- **Pipe tail at long context (negative):** stage-2 split 4/5/6 blocks, API 512 tokens, identical digests: 89K 158.8 / 162.7 / 158.4 t/s, 90K 172.2 / 176.9 / 170.9, 118K 162.1 / 166.3 / 161.7 — five stays, although slot A is nominally the critical slot.
