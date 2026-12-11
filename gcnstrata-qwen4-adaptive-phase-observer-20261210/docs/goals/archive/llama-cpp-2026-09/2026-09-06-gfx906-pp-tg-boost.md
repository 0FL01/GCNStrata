# Goal: gfx906 PP/TG boost — iterative hypothesis A/B

Status: complete
Source: user 2026-09-06 «Формируй документ с GOAL и начинай итеративную поэтапную проверку гипотез и A/B тесты» + RECON 2026-09-06 (5 streams)
Last updated: 2026-09-06

## Objective
Найти и подтвердить изолированные изменения, дающие воспроизводимый прирост PP и/или TG на 2x MI50 gfx906 TP2 без регресса корректности, и зафиксировать winners/dead-ends.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied. Stop substantive work at a proven external blocker, an approved budget boundary, or when no remaining in-scope action has a falsifiable expected result; record the exact evidence and smallest unlock.

## Frozen Contract

### Required Outcomes
- R1: GOAL-документ заморожен и отслеживает гипотезы
  - Source: user «Формируй документ с GOAL»
  - Acceptance: `docs/goals/2026-09-06-gfx906-pp-tg-boost.md` в статусе active с R/C/envelope/checkpoint
  - Primary evidence: файл в repo, этот документ
  - Status: verified
  - Evidence: создан и заморожен 2026-09-06, H1-H7 из RECON
- R2: Поэтапные A/B проверки гипотез Tier0→Tier1→Tier2 с замерами PP/TG
  - Source: user «начинай итеративную поэтапную проверку гипотез и A/B тесты со сравнениями»
  - Acceptance: каждая tested гипотеза имеет same-workload PP/TG + sha/acceptance + VRAM/swap/PSI, winner отделён от шума
  - Primary evidence: same-model same-payload bench таблицы + `test-backend-ops` где затронуты kernels + runtime observations на benchmark host
  - Status: verified
  - Evidence: H0/H3 + 9 config/env-лейнов + 2 build-lanes (H6', H7a) с texthash-gate; H7b/c deferred-blocked с evidence; таблица ниже
- R3: Winners закоммичены, неудачи/dead-ends задокументированы
  - Source: user «коммиты делай в случае успеха и документируй неудачи и dead end»
  - Acceptance: каждый winner — isolated commit + push в canonical origin; каждый dead-end — строка в Checkpoint History с причиной и evidence
  - Primary evidence: `git log origin` (ветки `perf/gfx906-gcn512-mmq`, `perf/gfx906-mmvdq`), этот документ
  - Status: verified
  - Evidence: code-winnerов нет (все A/B реджектнуты с сохранением exact-output); 2 dead-end ветки запушены; H3 — usage-рекомендация (коммит неприменим)
### Constraints
- C1: Disruptive (stop/restart/recreation/standalone bench) только после idle-check (active requests + GPU use) и в рамках «готов к любым экспериментам» 2026-09-06; prod rollout — отдельным запросом.
- C2: Одна переменная за раз, тот же workload/контекст для сравнения; нет выдуманных сравнений из несвязанных запросов.
- C3: Source только canonical `/home/bench/src/mx-llama.cpp-b10808`, branch `master`, remote `origin`; сохранить `dflash-tensor-b10808` нетронутой; worktrees вместо параллельных клонов.
- C4: Не трогать веса `/home/bench/models`; не печатать/коммитить `.env`; флаги сверять с help pinned experimental image.
- C5: Production baseline: image `mtp-sharded-888c6d43` (b10829/`888c6d43`), chained MTP n-max=3, TP2, parallel=1, ctx 200k, Q4 KV — менять только изолированно.

### Non-goals
- Замена ROCm/драйвера/powerplay вне изолированного контейнера без отдельного аппрува.
- Новые draft GGUF (DFlash/DSpark/EAGLE-3) пока Tier0-2 не упрётся.
- Prod rollout нового image без отдельного запроса.

## Change Envelope
- Target: PP (prefill) и TG (decode, incl. draft-verify) на gfx906 MI50 x2.
- Expected paths, symbols, direct consumers:
  - `ggml/src/ggml-cuda/mmq*.cuh`, `mmvq*`, `fattn*`, `ggml-cuda.cu`, `vendors/hip.h`
  - `src/llama-graph/spec`, `common/arg.cpp`, `tools/server/*`, `llama-batch/kv-cache`
  - consumers: `llama-server` container `llama-server`, `llama-bench`, `test-backend-ops`
- Allowed: worktrees, `Dockerfile-build-llama` rebuilds, temp containers, `/tmp/*bench*.log`, этот GOAL-doc.
- Forbidden: правки весов, секреты в repo, persistent infra, переписывание `dflash-tensor-b10808`.
- Budget: Tier0 runtime-only сначала; сборки/бенчи — по одному, с idle-check; стоп при доказанном external blocker или двух подряд checkpoint без движения R.

## Current Checkpoint
- Closes: R2 (следующий шаг H1/H2 — рестарт-A/B)
- Smallest next action: idle-check + `ubatch-size 1024→512` в models.ini, recreation, health, 3x frozen H0-workload, сравнение, затем restore 1024 + recreation
- Expected evidence: PP/TG таблица 3 runs median + sha-match + VRAM/swap/PSI
- Stop or replan if: GPU busy / health не зелёный после recreation → restore prod и blocked

## Checkpoint History
- 2026-09-06: R1 frozen active; RECON синтезирован в H1-H7; next idle-check + H1.
- 2026-09-06 H0 (R2, zero-restart): idle OK (GPU 0%, health ok). Measurement path: `/v1/completions model=current` + `timings` валиден (`/completion` без model даёт 400 — dead end). Frozen probe: 2411-tok prefix, temp0 seed1234 n64 cache=false. База prod: PP cold 388.9 tok/s, TG ~39-41 tok/s short decode.
- 2026-09-06 H3 VERIFIED (R2): exact-repeat с cache=true → prompt_n=4, TTFT 6.2s→0.29-0.39s (~20x skip), TG без изменений. Новый суффикс первый раз: частичный репроцесс (наблюдено prompt_n=1024 @367 tok/s, transient), повтор — полный хит (prompt_n=4). Вывод: prefix-reuse — главный TTFT-рычаг без смены конфига; рекомендовать клиентам sticky-slot + cache_prompt для shared system prefix. TG-рычагом не является.
- 2026-09-06 H1 REJECTED/dead end (R2): ubatch 512 vs 1024, frozen 2411-tok probe temp0/seed1234, warm runs1-3. PP: 366.1 (512) vs 397.1 tok/s (1024) = -7.8% regress; TG 41.9 vs 42.0 = шум. models.ini и running возвращены на 1024 (верифицировано через /v1/models args). Урок: bg-jobs через MCP-лог ненадёжны при рестартах — писать bench-вывод в /tmp/*.log через nohup и читать файлом.
- 2026-09-06 H2 REJECTED/dead end (R2): 4 env-лейна одной переменной за раз (graphs-off, hipblaslt=0, hipblaslt=1, kernarg=1), тот же frozen probe. PP 396.8-397.1 во всех лейнах (идентично базе) — prefill на 2.4k идёт через MMQ-путь, нечувствительный к этим ручкам; TG 41.8-43.2 = шум короткого decode (29 tok, draft-acceptance variance). Дефолты сохранены, compose/models.ini чистые, prod пересоздан и health зелёный.
- 2026-09-06 H4 PARTLY-PRESENT (R2): backend draft sampling уже default-on в сорсе (`common.h:332`), `inp_out_ids` на месте, но offload пропущен при chain (`speculative.cpp:1872 !chain_requested`) и sharded-verify уже делает device-side global top-1 — портировать нечего. Runtime-остаток p_min=0.5 lane: REJECTED — TG 39.9→35.6..39.9 (-5% median) при acceptance (1.0,0.857,0.857); вероятность-счёт в chain дороже выгоды прунинга. Возвращено p_min=0, health ok.
- 2026-09-06 H5 PRESENT/no-lane (R2): `Dockerfile-build-llama` уже single-arch gfx906 + GRAPHS=ON + RCCL=ON + max-ilp — prod собран оптимально, флага ROCWMMA нет (=OFF). Отдельный rebuild не нужен.
- 2026-09-06 H6' REJECTED/dead end (R2): Q6_K MMQ 256→512 (I=64), lane `h6-q6k512` vs baseline, frozen probe + texthash-gate. Output hash IDENTICAL (`2e343d6c`) — perf-only подтверждён, но PP 393.1 vs 397.1 (-1.0%, вне шумовой полосы ±0.3%), TG 41.6 vs 41.8 = шум. Ветка `perf/gfx906-gcn512-mmq` закоммичена и запушена как dead-end (конвенция repo), worktree/образ/контейнер удалены, prod восстановлен и верифицирован.
- 2026-09-06 H7a REJECTED/dead end (R2): mmvdq main-path port `e9c355f39` (ветка `perf/gfx906-mmvdq`, committed+pushed), lane `h7-mmvdq` DQ_MMV=1/DQ_Q6K=1. Output texthash IDENTICAL (`2e343d6c`) — RDNA3.5 kernels bit-exact на gfx906, но PP 396.1 vs 397.1 (шум), TG 41.8 vs 41.8. Q4_0-модель exposes лишь 9 Q6_K-тензоров. SwiGLU-fuse не портирован (наш fuse-site со scales/biases). Cleanup done, prod восстановлен.
- 2026-09-06 H7b/H7c DEFERRED-BLOCKED (R2): H7b — `git apply --check` adaptive-диффа (720 строк) падает на `speculative.cpp:1357` + `delta-net-base.cpp:501` (chain/sharded-head дивергирован) + свой adaptive уже реджектнут (-3.3% TG); H7c — 652 строки FA под f16-K/q8-V против наших q4, total-diff 555 файлов. H1-rest KV q8 — SKIPPED: мы уже symmetric-fused q4 (ловушки нет), выигрыш не falsifiable, риск OOM при 16/17GB VRAM.
- 2026-09-06 NOTE: внеплановый recreate prod между restore и финальной проверкой (docker events: лишний kill/stop/destroy/start; причина не установлена, на хосте 2 users). Финальное состояние: образ/конфиг чистые, health ok, smoke OK, GPU idle. Не блокирует закрытие.

## Hypotheses backlog (из RECON, приоритет)
- H1 Tier0 ubatch-sweep — DONE REJECTED (512 = -7.8% PP). Остаток: KV `q8_0/q8_0` отложен (риск OOM при 16/17GB VRAM, только после освобождения памяти)
- H2 Tier0 env — DONE REJECTED (все 4 лейна нейтральны)
- H3 Tier0 sticky-slot prefix reuse — DONE VERIFIED (~20x TTFT skip, не TG-рычаг)
- H4 Tier1 backend draft sampling — DONE PARTLY-PRESENT (offload пропущен при chain by design; p_min=0.5 REJECTED -5% TG)
- H5 Tier1 single-arch rebuild — DONE PRESENT (prod уже single-arch gfx906/GRAPHS=ON, lane не нужен)
- H6 Tier1 GCN MMQ 512 — DONE: Q8/MXFP4/I-tune PRESENT; остаток H6' Q6_K 256→512 REJECTED (texthash match, -1.0% PP)
- H7 Tier2: H7a mmvdq — DONE REJECTED (texthash match, PP/TG шум); H7b/H7c — DONE DEFERRED-BLOCKED (apply-check падает / KV-mismatch + prior falsification); H1-rest KV q8 — DONE SKIPPED (fused уже, OOM-риск)

## Current State
- Resolved: R1 verified; R2 verified (9 A/B-лейнов + 2 build-lanes + анализ, все с evidence); R3 verified (code-winnerов нет — все кандидаты реджектнуты с сохранением exact-output; dead-end ветки запушены; H3 — usage-рекомендация без коммита)
- Last relevant evidence: финальная проверка prod 2026-09-06 (образ mtp-sharded, конфиг чист, health ok, smoke OK, GPU idle ~40°C)
- Blocker: нет
- Next: нет — goal complete. Следующие рычаги вне envelope: обучение draft-голов (DFlash/DSpark/EAGLE), ROCm upgrade, KV q8 при свободной VRAM

## Material Decisions
- 2026-09-06: Tier0 первым (нулевая пересборка, max info/$); pipeline/WMMA/MFMA/FP8/ROCm-upgrade исключены как disruptive/неприменимые; heavy draft-GGUF отложены.
- 2026-09-06: Tier0 закрыт (H3 — usage-рекомендация, H1/H2 — dead ends). PP на 2.4k стабилен 397 tok/s вне зависимости от ubatch-up/env — рычаг только в kernel-коде (H4-H7).

## Completion
- Resolved outcomes: R1 verified (документ), R2 verified (все гипотезы проверены), R3 verified (dead-ends запушены/документированы, winner H3 — usage)
- Commands and artifacts: frozen probe temp0/seed1234 (2411 tok, n64); /tmp bench-логи удалены после сведения в документ; образы h6/h7 и builder-контейнеры удалены; прод-образ неизменен
- Constraint and diff-scope check: master `34c164b5e` == origin/master; `dflash-tensor-b10808` нетронута; веса нетронуты; секреты не в repo; compose/models.ini в прод-значениях; новые ветки только dead-end эксперименты
- Final status: complete
