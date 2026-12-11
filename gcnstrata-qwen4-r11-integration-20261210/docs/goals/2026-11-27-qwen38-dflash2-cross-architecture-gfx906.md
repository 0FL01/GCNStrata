# Цель: Qwen3.8-Flash-Next — Native DFlash2 & Cross-Architecture Optimization V1 (gfx906 16 GB ×4)

Статус: RECON (итерация 0). Дата: 2026-11-27. Исходники: `0FL01/GCNStrata:main` `940962c5`, рабочая ветка `q38-v1`.
Лаборатория: `benchmark host:/home/bench/strata-rd/qwen38-v1-20261127/`; артефакты: `artifacts/qwen38-v1-20261127/`.
Прод на старте: Inkling-2-Mini V8-R3 `bd13ef75` (не трогаем веса и релизы Inkling; откат — compose `compose.yaml.before-*`).

Документ — «глина»: журнал решений ниже имеет приоритет над исходной картой гипотез.

## 0. Задание пользователя (сжатая копия)

Переключить исследовательский фокус с Inkling на Qwen3.8-Flash-Next (engine `strata`, `src/program/`, `src/core/`).
Восстановить воспроизводимый baseline на актуальном `main` и проверить отсутствие регрессий относительно
`453e60db`; перепрофилировать на четырёх MI50; провести аудит переносимости механизмов Inkling V3–V8; реализовать
нативный DFlash2 (`incoai/Qwen3.8-Flash-Next-DFlash2`, taps `[5,15,25,35,45]` — среднее 4 HC-потоков после
физического слоя) и width-invariant верификатор; исследовать HC/GDN/QSA/MoE row-shared исполнение,
phase-adaptive multi-GPU, AgentOps-состояние и CPU/GPU co-design. Ориентиры (не обязательства): 2000+ PP ток/с на
64K и ~100 TG ток/с на реальных sampled-нагрузках без потери качества. Каждая итерация: профиль → гипотеза →
стенд/микробенч → измерение → рефлексия. Подтверждённое — коммит/пуш в `GCNStrata:main` и ручной деплой по runbook.

## 1. Baseline `453e60db` (последний квалифицированный Qwen)

| Что | Значение |
|---|---|
| ELF | `/home/bench/strata/releases/gfx906-prefill-453e60db-20261122/strata`, SHA256 `b73ce7bc…de97` |
| JSON | `configs/orcarouter-qwen38-b3-abliterated-q4_0-nvme-prod-pp3000-hs-ringdirect-20261122.json` (`a6a24c6a…`) |
| Compose | `compose.yaml.before-inkling2-20261123` (`e2986e31…`), веса `/home/bench/models-nvme/orcarouter-Qwen3.8-Flash-Next-B3-Abliterated-Q4_0` → `/b3` |
| Ключевые флаги | `--layer-split auto` (→ 10/23/36), `--prefill 8192 --prefill-pipe 3000 --adapt-every 4 --kv int8 --kv-resident 32768 --pipeline-windows 2 --mtp-max-t 2 --spec 6 --spec-min-p 0.5 --expert-cache 9900`, `STRATA_GFX906_HEAD_SPLIT=0,1,2`, `STRATA_Q4_0_MMQ/MMQ_DIRECT/MMQ_RING_DIRECT=1` |

Исторические замеры (`ShRG`, `2026-11-22-*`): TTFT/PP 4K 5.68 с / 729; 16K 12.73 с / 1270; 60–64K 34.89 с / 1756;
append ~4K на 60–64K 7.41 с / 574 ток/с. Decode synthetic 4K 85.4–96.3, 64K 76.9–78.2; sampled `prompts4`
67.9 / 73.1 / 74.9 / 82.1 ток/с (code-py / explain-en / review-ctx / edit-file), MTP acceptance 66.7–76.2%.

### 1.1 `main` против `453e60db`

- `git log 453e60db..940962c5` — 56 коммитов; на Qwen-пути изменены только `src/kernels/cuda/{native_mmvq,iq_kernels}.cu`,
  `slots.cuh` (аддитивно: типы 39/40 MXFP4 и Inkling-ядра) и `CMakeLists.txt` (цель `strata-poly`).
- **Баг сборки `main`:** при `STRATA_BUILD_TESTS=ON` CMake ссылался на несуществующий `src/poly/inkling_dflash2_test.cu`
  (configure падал). Исправлено guard'ом `EXISTS` (ветка `q38-v1`).
- Сборка `main` в закреплённом образе (`lab/../build.sh`, флаги как у сборки 453e60db): `strata` SHA256 `1974dc34…58b3`.
- **Окно W1 (2026-11-27 09:54–10:25 UTC)**, лабораторный сервер `q38-lab` :18080, прод-JSON 453e60db без изменений,
  драйвер `lab/bench.py` (`prefill,append,decode,sampledfix`), runner `lab/window.sh` (стоп прода → arms → восстановление):
  - статический greedy-паритет (`runtok.sh`, adapt0, 26 фикстур до 64K) `main` 1974dc34: **token-identical 26/26**;
  - prefill (s0/s1/s0, ср. по повторам) rel → main: 1K 313/381 → 311/381; 4K 726/753 → 727/752; 16K 1266/1302 → 1266/1300;
    60–64K 1751/1783 → 1753/1779 ток/с; append ~4K на 64K 536/575 → 535/572; ~1K на 68K 251/226 → 250/225. **Без регрессий.**
  - decode synthetic (1..500, greedy, 256 ток) rel → main: 4K 88.7/91.3 → 85.8/86.7, 64K 86.0 → 85.8; sampled prompts4
    (seed 12345, без nonce): code-py 69.7 → 74.2, explain-en 71.0 → 72.6, review-ctx 77.7 → 75.2, edit-file 79.0 → 75.4.
    Тексты различаются **даже в greedy** и даже между повторами одного arm (s0-64000 у main: два разных sha) —
    adaptive residency (adapt4) меняет CPU/GPU-размещение экспертов и округление. Разброс ±5% = шум A/A; сравнивать
    decode только при фиксированном размещении или большими сериями ABBA.
  - SSE: p50 межтокенного интервала 9–10 мс (токены приходят парами), p95 26–30 мс ≈ полное окно.
  - Вывод: `main` = baseline 453e60db для Qwen; все дальнейшие A/B — против `bin-main-1974dc34`.

## 2. Архитектура модели и движка (RECON-факты)

- 48 слоёв ×2560: каждые 4 слоя = 3 GDN + 1 QSA (zero-based QSA 3,7,…,47). GDN: 16 Q/K + 48 V голов ×128, conv 4.
  QSA: 24 Q / 2 KV ×256, RoPE 64; индексатор 4 Q ×128, один pooled-ключ на 4 ячейки, бюджет 2048 ячеек + ≤3 хвостовых.
- MoE: 512 routed, top-10 + shared (оба FFN 640). HC: 4 потока, rank 320. PLE: слой 1 (zero-based), 16 строк ×160.
  Vocab 248 320. MTP — отдельный пакет одного draft-блока (`/b3/mtp`, shortlist `draft_vocab_cyrillic.bin`).
- Веса B3 Q4_0: 3 шарда ~94.5 GiB; dense ~1 GiB на стадию; routed-эксперты ~68 GB ≫ 4×~13 GB свободной VRAM →
  ~77% экспертов резидентны (adaptive cache `--adapt-every 4`), остальное — CPU AVX2 пул (`--aux-cpus 16-31`).
- Верификатор (`src/core/verify.cpp`): окно T = текущий вход + T−1 предложений, ёмкость 2–8; коммит переигрывает только
  сохранённый префикс в GDN/conv; QSA пишет KV на кандидатных позициях; два окна в конвейере (`--pipeline-windows 2`):
  фронт-стадии стартуют B по угаданному бонусу MTP, промах → откат GDN/conv-снимков фронта.
- Нет DFlash/tap-хуков вне `src/poly`. Есть полезные стенды: `--spec-oracle` (драфты из файла → окно фиксированной
  ширины), `--window-hashes` (хеш финального residual окна), `--dump-layers` (полный residual после каждого слоя,
  fused-GR выключен), `STRATA_DECODE_TIMING`, `STRATA_VERIFY_PROFILE` (меняет исполнение; только для сравнения).

## 3. DFlash2 для Qwen (внешний RECON)

- Чекпоинт `incoai/Qwen3.8-Flash-Next-DFlash2`: 603 M параметров BF16, **без** embedding/LM-head — используются
  целевые `token_embd` и `output` (248 320 × 2560). 5 слоёв, hidden 2560, FFN 7680, 32Q/8KV ×128, SWA 2048,
  `is_causal=false`, block 8, mask 248077, conv kernel 2 / group 16, selector rank 256 / top-16, без softcap.
- Taps: HF `[5,15,25,35,45]` = выход zero-based физического слоя, `mean` по 4 HC-потокам; GGUF `dflash.target_layers=[6,16,26,36,46]`
  (границы входа следующего слоя — то же самое). Конкатенация 5×2560 → `fc` [2560,12800] → RMSNorm → K/V всех 5 слоёв для префикса.
- Selector: unary = top-16 логитов целевой головы по строке; пары `u_t(b)+<A[a]⊙W h_t, B[b]>`, A/B — BF16 [248320,256],
  W [256,2560]; жадный/сэмплирующий проход по строкам (не Viterbi). Верификация sampled: `min(1,p/q)` + остаток.
- Inco: валидировано T=4 (3 предложения) в SGLang; acceptance (tokens/verify step, T=1 sampling) MTP→DFlash2:
  GSM8K 3.08→3.26, HumanEval 2.52→2.94, MBPP 2.65→3.06, MT-Bench 2.50→2.83 — заметно скромнее Inkling (≈+40%).
- GGUF ggml-org: `dflash-Qwen3.8-Flash-Next-{BF16,Q8_0,Q4_0}.gguf` (1.217 GB / 652 MB / 351 MB); загружены в
  `/home/bench/models-nvme/dflash2-qwen38-flash-next/` вместе с `incoai-model.safetensors`, config и capture patch.

## 4. Аудит переносимости Inkling V3–V8 (первичный, по коду и докам)

| Механизм Inkling | Статус для Qwen | Почему |
|---|---|---|
| Native DFlash2 (`src/poly/inkling_dflash2.cu`) | адаптация | геометрия 2304→2560, taps другие (HC-mean после физ. слоя, 5 шт.), общая с таргетом голова 248K строк, нет softcap |
| Width-invariant verifier (`STRATA_GEMV_ROW_INVARIANT` и др.) | переосмыслить | контракт общий, реализации Inkling-специфичны; у Qwen ещё CPU-эксперты (IQ single vs multi-token rounding) и adaptive residency |
| Row-shared GEMV / MMVQ wave LDS | частично прямо | `native_mmvq_wave_lds_kernel` общий по формату; Qwen dense — BF16 (HC/router) + Q4_0/Q8_0 |
| Grouped MoE multiplicity | адаптация | Inkling top-8/128, hidden 2304; Qwen 512/top-10, FFN 640, плюс CPU-промахи |
| 4-GPU LM head | адаптация | у Qwen уже есть head split на 3 карты; Q6_K 248320×2560 |
| Exact AVX2 sampler | сравнить | у Qwen GPU sampler (167 µs/call k20) |
| KV mirrors / narrow flash | вероятно нет | QSA — разреженное внимание с индексатором, не dense/SWA |
| DualTP / phase-adaptive | переоценить | Qwen не помещается в 2 карты; PP4 по слоям, эксперты на CPU |
| Suffix restore / packed checkpoints | адаптация | у Qwen GDN/conv + индексатор + PLE-история |

## 5. Журнал итераций

### Итерация 0 — baseline и стоимость окна W(T)

**W3 (2026-11-27 10:30–11:05 UTC), стенд `lab/bench.py wt`:** лаб-сервер с прод-JSON + `--spec T --mtp-max-t T --spec-min-p 0
--adapt-every 0` (окна фиксированной ширины, статическое размещение экспертов), `STRATA_DECODE_TIMING=1`, pw переключается
per-request через `STRATA_PIPELINE_DEBUG=1 STRATA_PIPELINE_SWITCH`. Промпт = synthetic `s0-4000`/`s1-64000` + «выведи 1..500»
(MTP-acceptance высокая), 256 greedy токенов, 64K — повторно с reuse префикса. Парсер `lab/parse_wt.py`.

| T | 4K pw1 мс/окно | 4K pw2 мс/окно | ток/окно | 4K pw2 ток/с | 64K pw1 | 64K pw2 | 64K pw2 ток/с | MTP draft (pw1) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.68 | 12.69 | 1.00 | 78.8 | 22.35 | 14.08 | 71.0 | 0 |
| 2 | 27.40 | 19.90 | 1.73–1.80 | **86.9** | 29.46 | 21.98 | **77.8** | 0.97 |
| 3 | 35.26 | 28.69 | 2.25–2.33 | 78.4 | 37.72 | 30.97 | 68.8 | 1.84 |
| 4 | 43.51 | 37.40 | 2.64–2.69 | 70.6 | 46.30 | 40.90 | 61.4 | 2.69 |

- **Маргинальная строка верификатора ≈ 7.6 мс ≈ 37% T1 и линейна** (serial: 20.7 → 27.4 → 35.3 → 43.5). Это
  в разы больше нижней оценки по байтам экспертов (10 новых экспертов × 2.76 МБ × 48 слоёв ≈ 1.3 ГБ ≈ 1.7 мс при
  ~800 ГБ/с); dense-веса общие для строк. Значит ~5–6 мс/строку — накладные (по-строчные ядра/латентность/CPU).
- Конвейер pw2 снимает ~7–8 мс с окна при любом T (≈ одна стадия-фронт), но не масштабирует строки.
- Следствие для DFlash2: при текущей стоимости строки serial T4 (43.5 мс + ask) даже при 3.0 ток/окно ≈ 65 ток/с <
  MTP T2 pw2 (86.9). **Сначала снижать маргинальную стоимость строки**, затем расширять окно.

**Прод-профиль (W3-vp, прод-JSON + `STRATA_VERIFY_PROFILE=1`, adapt4, avg T 1.71, 1.51 ток/окно, 21.6 мс/окно; сумма GPU-штампов
по 4 стадиям 25.4 мс/окно — стадии идут цепочкой):** HC ≈ 5.3 мс (21%: `hc0/hc1` GDN 3.9 + QSA 1.2, one-kernel чтение
под `hc0 norm`), MoE VRAM hits 4.95 (19%), GDN-миксер 5.15 (qkv 1.57, z 1.04, out 1.19, ab 0.59, rec 0.56, conv 0.20),
QSA-миксер 4.19 (q+q-idx 1.15, attention 1.13, scores+topk 0.46, out 0.37, kv-resolve 0.29 …), shared+quant 2.03,
router+plan+bell 1.45, copy+combine 0.69, waits 0.85, head 0.64. Прод decode-timing (W3-dt): 18.6–20.4 мс/окно,
T 1.5–1.9, 1.39–1.65 ток/окно, CPU-экспертов 0.08–0.2 на слой-окно (adaptive cache почти всё держит в VRAM).

**Микробенчи (`lab/micro.sh`, GPU0, реальные веса B3, слои 10/30):**

| Что | T/G | время | замечание |
|---|---|---:|---|
| MoE grouped decode (Q4_0, mode 16, legacy 31), 1 строка на эксперта | G=10/20/30/40 | 75.8 / 131.8 / 188.0 / 243.5 мкс | **+56 мкс/слой на новую строку** (10 новых экспертов) ≈ 2.7 мс/строку на 48 слоёв; gu 378→488 ГБ/с, down 335→397 ГБ/с |
| MoE, те же 10 экспертов на T строк | T=1/2/3/4 | 75.8 / 90.5 / 104.0 / 118.0 мкс | +14.6 мкс/строку — только активации |
| HC one-kernel read (cold, `fused_gr_bench` с `STRATA_BENCH_HC_CHECK=1`) | T=1/2/3/4 | 39.5 / 52.8 / 66.6 / 83.6 мкс | +14.7 мкс/строку × 96 чтений ≈ 1.4 мс/строку (совпадает с профилем: HC +1.39 мс T1→T2) |
| HC staged (`STRATA_HC_SPLIT=2`) | T=1/2/3/4 | 51.4 / 62.2 / 72.5 / 84.1 мкс | на T≥3 staged ≈ one-kernel; (без `HC_CHECK` бенч меряет plain/Q8-пути — первые цифры «fast 2» были Q8-веса, не one-kernel) |

**Профиль T1 → T2 при фиксированной ширине (W4-vp1/vp2, 4K, pw1, adapt0, `STRATA_VERIFY_PROFILE=1`; сумма GPU 21.7 → 27.3 мс,
+5.6):** MoE VRAM hits +1.83 (33%), HC +1.39 (25%), GDN-миксер +0.97 (qkv 0.33, ab 0.19, out 0.17, z 0.14, rec 0.12),
QSA-миксер +0.63, waitCPU +0.25, head +0.23, shared+quant +0.20, combine +0.11; router (router_chain для 1–2 строк) — 0.

### Итерация 1 — отвергнутые kernel-гипотезы (побитово верны, но медленнее)

| Гипотеза | Реализация (патч в `artifacts/.../patches/`) | Результат | Почему |
|---|---|---|---|
| MoE GU: compile-time K=2560, полный unroll k-цикла (все загрузки до первой dp4a-цепочки) | `moe-gu-unroll.patch`, `STRATA_LEGACY_EXP` 51/61/71 | bitwise 0 differing; G10/T1 75.6 → 77.6 (RPW2), 90.8 (RPW4), 79.0 (RPW1) мкс | не латентность загрузок; рост VGPR/спад occupancy; ядро упирается в инструкции 2-байтовых загрузок/декода, не в MLP |
| HC row-shared down в one-kernel (41 блок на всё окно, `w_down` читается 1 раз, порядок сумм (строка, токен) как у T1) | `hc-one-rows.patch`, `STRATA_HC_ONE_ROWS` | тот же hash (побитово), T2 52.8 → 62.0, T4 83.6 → 117.2 мкс | down-фаза HC ограничена параллелизмом (41 блок на 60 CU), а не ПСП: блоки на токен дают больше волн и L2-попадания соседних токенов |

Вывод: на gfx906 малые матрицы HC/экспертов (1–8 МБ) латентно/параллелизм-ограничены; «читать веса один раз»
выигрывает только при сохранении числа блоков. Следующие кандидаты: split-K HC down с фиксированным порядком
(новая каноническая арифметика для всех T, требует отдельной квалификации качества), выровненные 16-байтные
загрузки Q4_0-строк экспертов через LDS при той же раскладке k→lane, слияние GDN-цепочки.

### Итерация 1 — DFlash2 acceptance на реальных taps (офлайн, CPU-эталон)

Захват taps (`STRATA_DFLASH2_TAPS_DUMP`, коммит `d250afd2` в `GCNStrata:main`, дерево = проверенный `c4f849fa` (бинарник `fe01d229…`, статический паритет 26/26)) на 15 фикстурах `hc1-20261118/tok` (C01–C08 код,
M02–M08, I02, `fixture-16k-tail`), greedy, pw1, adapt0; пропусков позиций 0. CPU-эталон
`dflash2-ref/ref_dflash2_qwen.py` (BF16 GGUF ≡ safetensors побитово; семантика SGLang/vLLM задокументирована в его README),
`accept_study.py` (teacher-forced greedy, 160 якорей на фикстуру, B — ширина блока = T окна верификатора):

| Фикстура | B=2 ток/шаг | B=4 | B=8 | MTP (T≤2, min-p 0.5) acc/offered |
|---|---:|---:|---:|---:|
| C01 | 1.92 | 3.53 | 5.61 | 0.927 |
| C02 | 1.89 | 3.49 | 5.40 | 0.936 |
| C03 | 1.93 | 3.54 | 5.73 | 0.940 |
| C04 | 1.92 | 3.57 | 5.81 | 0.912 |
| C05 | 1.91 | 3.48 | 5.61 | 0.915 |
| C06 | 1.95 | 3.68 | 6.17 | 0.893 |
| C07 | 1.91 | 3.22 | 4.91 | 0.819 |
| C08 | 1.94 | 3.51 | 5.76 | 0.835 |
| M02 | 1.96 | 3.77 | 6.76 | 0.916 |
| M03 | 1.92 | 3.46 | 5.18 | 0.902 |

- На T=2 DFlash2 ≈ MTP (0.89–0.96 vs 0.82–0.94); выигрыш — на широких окнах: T4 ≈ 3.5, T8 ≈ 5.6 ток/шаг (greedy).
  У MTP-цепочки на T4 даже на счётном промпте 2.64–2.69 ток/окно. Sampled (T=1) будет ниже: у Inco HumanEval 2.94 при T4.
- Высокая acceptance — косвенная проверка корректности захвата taps (ошибка в taps давала бы ~0).

### Модель экономики decode (из W(T) и acceptance)

serial: W(T) ≈ 20.7 + b·(T−1) мс, b ≈ 7.6 (сейчас); pw2 снимает ~6–8 мс; ask DFlash2 оценочно 1.5–3.5 мс.

| Конфигурация | b=7.6 (сейчас) | b=5 | b=3.9 |
|---|---:|---:|---:|
| MTP T≈1.7 pw2 (прод) | 75–87 ток/с | ~85–95 | ~90–100 |
| DFlash2 serial T4 (3.5 ток/шаг) | 3.5/(43.5+2.5) ≈ 76 | ≈ 88 | ≈ 96 |
| DFlash2 serial T8 (5.6 ток/шаг) | 5.6/(73.9+2.5) ≈ 73 | ≈ 97 | **≈ 111** |

Итог RECON: **рычаг №1 — маргинальная стоимость строки** (MoE-эксперты ~1/3, HC ~1/4, GDN ~1/6); DFlash2 даёт
выигрыш только вместе с ним, и тогда его оптимум — широкие окна (T6–8), а не T2–3. Нижняя граница строки ≈ 1.7 мс
(байты 10 новых экспертов × 48 слоёв при ~800 ГБ/с), поэтому b≈3.9 — реалистичная, но трудная цель.

Итого HC+MoE ≈ 4.2 из 7.6 мс маргинальной строки; остальное — GDN/QSA-миксеры, shared, router. Узкие места MoE-ядра:
Q4_0-блоки по 18 Б читаются `get_int_b2` (2-байтовые загрузки), 5 итераций k на lane с рантайм-границей — мало байт в
полёте. Перепаковка слотов (planar, как у Inkling) сломала бы прямое чтение слотов prefill-MMQ (`STRATA_MMQ_DIRECT`).

## 6. План (карта гипотез после RECON, приоритет по измеренному эффекту)

Каждый пункт: стенд → побитовая/численная проверка → W(T)/профиль → e2e A/B (статический паритет 26/26 + ABBA sampled) →
коммит в `GCNStrata:main` → релиз по runbook. Порядок — по ожидаемому выигрышу ток/с на реальных нагрузках.

**A. Маргинальная строка верификатора (цель b: 7.6 → ≤4 мс; выигрыш и для текущего MTP T2).**
- A1 MoE decode-эксперты (33% строки, и 3.5 мс окна при T1): ядро GU/down с выровненными 16-байтными загрузками
  Q4_0-строк (строка 1440 Б = 90×16) в LDS и декодом там, при той же раскладке k→lane и порядке сумм (побитово);
  цель ~700 ГБ/с вместо 378–488. Отвергнуто: unroll k-цикла. Разбор раскладки (`s27_gu_kernel<2,true,2>`, legacy 31):
  элемент k = lane + 32i → блок kbx = k/2, iqs = 2·(k mod 2); строка = 80 блоков × 18 Б = 1440 Б (кратно 16, слоты
  выровнены). Смещение блока в 16-байтном чанке o = 2·(kbx mod 8), а kbx mod 8 = (lane>>1) mod 8 — **постоянно для
  lane по всем итерациям**, и блок (18 Б, Q4_1 20 Б) всегда лежит в двух выровненных чанках (o ≤ 14 → o+18 ≤ 32).
  Значит, вместо 4× `global_load_ushort` (qs) + 1× (d) на элемент — 2× `global_load_dwordx4` и извлечение
  `v_alignbyte_b32` со сдвигом, известным на lane, без LDS и синхронизаций; значения и порядок dp4a те же (побитово).
  Сначала проверить гипотезу «упор в число инструкций загрузки» standalone-стендом (b2-загрузки vs dwordx4+alignbyte
  на синтетических Q4_0 1280×2560 × G=10..40), затем вариант `STRATA_LEGACY_EXP` 8x + `native_expert_bench`. Альтернатива — planar-перепаковка слотов (как Inkling)
  требует поддержки в prefill-MMQ `MMQ_DIRECT` (слоты читаются напрямую) — только если A1 упрётся.
- A2 HC (25%): split-K down (5 срезов × 41 блок, фиксированный порядок сложения) для всех T, включая T1 — новая
  каноническая арифметика HC ⇒ отдельная квалификация качества; либо уменьшение строк на блок (4 варпа ⇒ 80 блоков)
  с тем же порядком суммы на строку (побитово). Отвергнуто: row-shared down.
- A3 GDN-миксер (17%): слияние quant→qkv→conv→ab, z/out-proj multi-column с row-invariant раскладкой; QSA (11%):
  батч q+q-idx/scores по строкам.
- A4 CPU-промахи при широких окнах: при T8 на слой ~60–70 различных экспертов из 512 — замерить hit rate adapt4 при
  T8 и стоимость CPU-хвоста; при необходимости — приоритет резидентности по частоте в окнах.

**B. Нативный DFlash2 (после/параллельно с A).**
- B1 Модуль драфтера gfx906 (порт ядер `src/poly/inkling_dflash2.cu` на 2560/12800, без softcap, целевые embed/head),
  сверка с CPU-эталоном, замер ask при T4/T8 (в работе).
- B2 Интеграция в serial-цикл (pw1): taps коммитнутых строк уже считаются в окне (`Verifier::taps_`, по стадии) →
  сбор 5 taps на GPU драфтера → `context` для `n_keep` строк → `ask(bonus)` → окно T≤8; DraftPolicy выбирает T по
  стоимости W(T) и ожидаемой acceptance. Размещение: драфтер на GPU3 (голова и tap 45 там) или на GPU0 (простаивает,
  пока окно на стадиях 1–3); KV драфтера 2048×5 слоёв×8×128×2 FP16 ≈ 40 МБ.
- B3 Конвейер: блок 8 ⇒ окно A = [x,d1..d3], спекулятивное B = [d4..d7] на фронт-стадиях (бонус A ≈ d4) — проверить
  выгоду против serial T8 (при текущем b pw2 у T4 перекрывает лишь ~6 мс).
- B4 Точность весов драфтера: Q8_0 vs Q4_0 vs BF16 на acceptance (синтетика: Q8_0 10% L2 / 87% top-16, Q4_0 90% / 29%
  — Q4_0, вероятно, не годится); ширинно-инвариантная проверка T1 vs T2..8 по `--window-hashes` (построчные хеши).

**C. Prefill (ориентир 2000+ на 64K; сейчас 1752–1783).** Профиль ShRG: MMQ GU+down 27%, GDN 13%, QSA 16%, HC 10%
стадия-секунд. Кандидаты: GDN prefill-рекуррентность (chunked), QSA select, перекрытие экспертного стриминга — отдельная
итерация после A/B.

**D. AgentOps/sampler/CPU.** Сравнить GPU sampler Qwen (167 мкс/вызов k20) с exact AVX2 sampler V6/V8; checkpoint/
park/restore с GDN/conv/PLE/индексатором — после A/B.

**Закрытые для Qwen (не повторять без новой экономики):** TP4/TP2×PP2 decode (−11..+2% / +16..20% < +30%), hedge-лейн,
round-free sampler, graph branches, MTP T≥3 (pw2 T3 78.4 < T2 86.9), unroll GU, row-shared HC down.

## 7. Журнал реализации

### 2026-11-27 — B1: standalone DFlash2-драфтер gfx906 (`GCNStrata` `44cbfcdf`)

`src/core/dflash2_qwen.{cu,hpp}` + `tests/cuda/dflash2_qwen_bench.cu` (тестовая цель `dflash2_qwen_bench`, `EXCLUDE_FROM_ALL`;
`strata` не меняется). Загрузка dflash GGUF (Q8_0/Q4_0/BF16) + целевые `token_embd`/`output`; `context()` (taps → fc →
hidden_norm → K/V 5 слоёв в кольцо 2048), `ask()` (блок [anchor, mask×(B−1)] → 5 слоёв → голова таргета + top-16 → selector).
Отчёт: `artifacts/qwen38-v1-20261127/dflash2-native/REPORT.txt`.

- Корректность (Q8_0 против numpy Q8_0-эталона на реальных taps, 32 якоря C01/C04/M02/16k): greedy-драфты **96/96 (B4),
  224/224 (B8)**, top-16 96/96 и 222/224, отклонение финального hidden ≤ 0.056%. BF16/Q4_0 и B=2..8 — тоже PASS.
- Латентность (GPU0, кольцо заполнено, медианы): **B4 16.0 мс** (слои 9.5, голова+top-16 6.4, selector 0.15),
  **B8 27.6 мс** (15.3 / 12.0 / 0.22); добавление одной закоммиченной строки 1.2 мс. Это неоптимизированная база —
  у Inkling оптимизированный ask 3.46 мс.
- Следующее (B1-opt, до интеграции): голова — переиспользовать многоколоночный Q6_K MMVQ движка (и разрез головы на
  3 карты, как у верификатора); слои — planar Q8 GEMV + fused QKV/GU из `inkling_dflash2.cu`; append — батч строк окна.
  Цель ask ≤ 3 мс при B8; только после этого B2-интеграция имеет смысл (иначе ask съедает выигрыш acceptance).

### Состояние на конец сессии 2026-11-27

- `GCNStrata:main`: `d250afd2` (taps capture, построчные хеши окна, CMake-guard; паритет 26/26), `44cbfcdf` (драфтер).
- Прод: Inkling-2-Mini V8-R3 `bd13ef75` — восстановлен после R&D-окон (Qwen-релиза с выигрышем пока нет; `main`
  токен-идентичен `453e60db`, деплой ради одного переименования не делался).
- Загруженные веса драфтера: `/home/bench/models-nvme/dflash2-qwen38-flash-next/` (BF16/Q8_0/Q4_0 GGUF, safetensors,
  config, capture patch). Дамп taps (2.3 ГБ): `benchmark host:.../qwen38-v1-20261127/taps/A`. Копии весов эталона для валидации
  (3.2 ГБ) — `.../dflash2-ref/validation-inputs` (можно удалить, это дубликаты публичных файлов).
- Следующие шаги по порядку: A1 (MoE dwordx4+alignbyte), B1-opt (ask ≤ 3 мс), A2 (HC), B2 (serial-интеграция T≤8 с
  выбором ширины по W(T)), затем e2e-квалификация и первый Qwen-релиз.

### 2026-11-27 16:16 — прод переключён на Qwen (по запросу пользователя)

`./stratactl rollback compose.yaml.before-inkling2-20261123` → `453e60db` + `...-hs-ringdirect-20261122.json`, модель
`orcarouter-Qwen3.8-Flash-Next-B3-Abliterated-Q4_0`. До переключения: SHA-256 всех трёх шардов OK, JSON `a6a24c6a…`,
ELF `b73ce7bc…`. После: healthy/loaded, live SHA совпадает, smoke `42` (reasoning отделён), безобидный «отказной»
запрос (lock picking) отвечен без отказа, без ключа 401 (`artifacts/qwen38-v1-20261127/deploy/postcheck.py`).
Inkling остановлен; его compose сохранён как `compose.yaml.before-rollback-20261127-161630`.
