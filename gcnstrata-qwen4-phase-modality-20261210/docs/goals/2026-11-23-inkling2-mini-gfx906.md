# Goal: Inkling-2-Mini (weights + Vision + DSpark) в Strata под gfx906

Status: completed (single-GPU gfx906 weights + DSpark + Vision deployed to production on benchmark host; TP2/TP4 roadmap ready)
Last updated: 2026-11-23

## User Directive (2026-11-23, verbatim)

> Переходи от RECON к реализации цели, план работ это GPS навигатор, а не рельсы
>
> Используй текущий план как карту гипотез, а не жёсткий маршрут, начинай с P1
>
> Работай автономно длинными циклами: профилирование -> гипотеза -> временный прототип/бенчмарк -> измерение -> анализ -> следующий эксперимент (если профит детерминирование получен - коммит и пуш в main, далее это будет как baseline для последующих правок (т.е закрепляем результат и идём дальше)
>
> При неудачах выясняй почему ожидания не подтвердились, пересматривай гипотезы и пробуй другие подходы, не Зацикливайся на одном направлении и свободно меняй приоритеты по результатам экспериментов
>
> Успешные оптимизации интегрируй в main (прод бинарник), проверяй end to end прирост
>
> После существенных изменений, перепрофилируй бинарник, утечка может переместиться
>
> Продолжай исследование и реализацию, пока останется перспективное проверяемые гипотезы, в финале покажи измеренные результаты, неудачные подходы и оставшиеся ограничения, и сборка бинарника
>
> Делай копию плана и моей подсказки в цель, помни что документ с целью это глина, её можно мять как угодно по ходу работ, в эту глину пиши удачи/неудачи
>
> Используй саб агента gpt для ревью

## User Directive — Production Deploy (2026-11-23, verbatim)

> потом inkling в прод задеплоить за место qwen 3.8 flash next и настройки по контексту сделать такие же
>
> и --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0

> **Принцип работы:** этот документ — **глина (GPS, а не рельсы)**. На каждом этапе:
> `профилирование -> гипотеза -> прототип/микробенч -> измерение + parity -> фиксация (коммит/обновление плана) -> репрофилирование`.
> Удачи, неудачи и сдвиги узких мест записываются прямо сюда.

## 1. Цель и границы

Добавить полную поддержку модели **Inkling-2-Mini** в форк `0FL01/Strata` под **AMD gfx906** (4× Radeon Pro VII / MI50 16 GiB на `benchmark host`, ROCm 7.14, wave64):

1. **Веса (текст / MoE / looped architecture `inkling2_loop`)** — нативный запуск в `strata-poly` под `STRATA_HIP_GFX906=ON` на **1× MI50 (16 GiB)** с использованием адаптивного кэша экспертов + host RAM fallback, без регрессий и изменений в основном прод-бинарнике `strata` (Qwen3.8).
2. **DSpark (`dflash`)** — спекулятивный драфтер (`dspark-Inkling-2-Mini-Q8_0.gguf`, block size 8, target layers `[5, 23, 41, 48]`, Markov context).
3. **Vision (`inkling2v`)** — мультимодальный энкодер (`mmproj-F16.gguf`) через `strata-vision` + полная интеграция в `serve/` (токенизатор `inkling2`/GPT4O, chat template, парсер reasoning/tool calls, image blocks).
4. **Оптимизация под gfx906** — перенос и адаптация мотивов из `0FL01/PolyStrata` (локальный клон `PolyStrata/`, RDNA2-only) под особенности Vega 20 / gfx906 (wave64, DPP16, `v_dot4_i32_i8`, `v_dot2_f32_f16`, 1024 GB/s HBM2, 60 CUs).
5. **Задел под Tensor Parallel (TP2 / TP4 на 4× MI50)** — архитектурные границы в single-GPU реализации проектируются так, чтобы переход к 2×/4× MI50 (где вся модель + DSpark полностью помещается в HBM2 без CPU spill) не требовал переписывания ядра.

## 2. Проверенные факты RECON (2026-11-23, `benchmark host`)

### 2.1. Железо и среда на `benchmark host`

- **GPU:** 4× AMD Radeon Pro VII / MI50 (`gfx906:sramecc+:xnack-`), 16 GiB HBM2 на карту (`17,163,091,968 B`), 60 CUs, 64 KiB LDS/block, `warpSize = 64`, ~1024 GB/s HBM2.
- **ROCm внутри `strata-api`:** HIP `7.14.60850`, `AMD clang 23.0.0git` (`/opt/rocm/core-7.14`).
- **HIP VMM на `gfx906` (проверено живым тестом на `benchmark host`):**
  `vmmSupported=1`, `gran=4096`, `granErr=0`. Виртуальная память для растущего KV-кэша `strata-poly` (`hip_compat/cuda.h` + `STRATA_VMM_RELEASE_WITH_ADDRESSES=1`) поддерживается аппаратно/драйвером!
- **Host RAM:** 121 GiB (достаточно для mmap весов, CPU-экспертов и резидентного CPU vision-энкодера ~750 MiB RSS).
- **Текущий прод:** `strata-api` на `orcarouter-Qwen3.8-Flash-Next-B3-Abliterated-Q4_0` (`gfx906-prefill-453e60db-20261122`). При GPU-прогонах Inkling прод временно останавливается по процедуре `docs/RUNBOOK.md` и восстанавливается до закрытия сессии.

### 2.2. Анатомия весов `/home/bench/models-nvme/inkling-2-mini/`

Проверено прямым разбором GGUF-заголовков на `benchmark host`:

| Файл | Размер | Архитектура | Тензоры / кванты | Ключевая геометрия |
|---|---|---|---|---|
| `Inkling-2-Mini-UD-Q4_K_M.gguf` | **15,841 MiB** (15.47 GiB) | `inkling2_loop` | 744 тензора: `F32` (518), `Q8_0` (150), `NVFP4/40` (40), `BF16` (32), `Q5_K` (4) | 24 физ. слоя -> **48 логических визитов** (`0..5`, `(6..17)×3`, `18..23`); `d=2304`, `n_ff=1152`, `24 Q / 8 KV` голов (`d_head=128`), `128` экспертов (`top-8`), `vocab=201024` (unpadded `200058`), SWA `1024` (5:1 с full), `shortconv l_cache=4`, `rel_len=16`, `rel_ext=1024`, `AttnRes block=6`, `loop.gate_rank=64`, `SiTU beta=4.0/25.0`, `logit_softcap=30.0` |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | **480.55 MiB** | `dflash` | 58 тензоров: `F32` (28), `Q8_0` (27), `BF16` (3) | 3 слоя, `d=2304`, `n_ff=9216`, `24 Q / 8 KV` (`d_head=128`), RoPE `1e6`, `block_size=8`, `target_layers=[5, 23, 41, 48]`, `has_markov_context=True` (`markov_w1/w2` `256×200058` BF16, `joint_proj` `5120×768` BF16) |
| `mmproj-F16.gguf` | **609.73 MiB** | `clip` (`inkling2v`) | 422 тензора: `F32` (281), `F16` (141) | 23 слоя, `d=1024`, `ffn=4096`, `16` голов, `image_size=640`, `patch_size=20`, `spatial_merge=2`, `proj_dim=2304` |

### 2.3. Бюджет VRAM на 1× MI50 (16 GiB) vs 2×/4× MI50

Точный подсчёт по тензорам `Inkling-2-Mini-UD-Q4_K_M.gguf`:

| Компонент | Размер (MiB) | Доля | Размещение на 1× MI50 (16 GiB) |
|---|---|---|---|
| `attn_dense` (Q/K/V/O/gate/rel/sink) | 660.26 | 4.2% | 100% в VRAM |
| `output.weight` (`Q8_0`, 201024×2304) | 469.31 | 3.0% | 100% в VRAM |
| `token_embd.weight` (`Q8_0`, 201024×2304) | 469.31 | 3.0% | VRAM или host mmap (экономит 469 MiB при нехватке) |
| `other_dense` (нормы, conv, router, scales) | 136.73 | 0.9% | 100% в VRAM |
| **DSpark** (`dspark-Inkling-2-Mini-Q8_0.gguf`) | **480.55** | — | 100% в VRAM |
| **Эксперты loop-ядра (`blk.6..17`, ×3 визита!)** | **6,561.01** | 41.4% | **100% резидентно в VRAM** (главный приоритет кэша!) |
| **Эксперты внешних слоёв (`blk.0..5, 18..23`, ×1)** | **7,533.01** | 47.6% | **~4.5–5.5 GiB (~60–73%) в адаптивном кэше VRAM**, остальные ~27–40% на CPU/streaming |
| KV-кэш (`Q8_0`: 40 SWA×1024 + 8 Full) + scratch + conv | ~1,200–2,200 | — | VMM-буферы в VRAM (32K–64K контекст на 1 карте) |
| Vision (`mmproj-F16.gguf`) | 609.73 | — | **CPU `strata-vision`** (~750 MiB host RAM, 0 MiB VRAM) — опционально GPU на свободной карте |

**Ключевой вывод:** на 1× MI50 (16 GiB, 1024 GB/s) картина радикально лучше, чем на RX 6700 XT (12 GiB, 384 GB/s) в `PolyStrata`: **весь 3×-циклический кор (`blk.6..17`) полностью помещается в HBM2**, плюс ~65–70% внешних экспертов. А при переходе на **TP2 (32 GiB)** вся модель + DSpark (15.93 GiB суммарно) полностью резидентна в HBM2 с **0% CPU spill** и ~16 GiB запаса под KV.

### 2.4. Карта отличий `PolyStrata` (RDNA2 wave32) -> `Strata` (`gfx906` wave64)

Проверено полным сканированием `PolyStrata/src/poly/`:

| Механизм в `PolyStrata` | RDNA2 (`gfx1031`, `STRATA_ENABLE_HIP`) | `gfx906` (`STRATA_HIP_GFX906`, MI50) | Действие при переносе |
|---|---|---|---|
| CMake gate | `NOT STRATA_HIP_GFX906`, `STRATA_ENABLE_HIP` | `STRATA_HIP_GFX906=ON` | Открыть отдельный таргет `strata-poly` под `STRATA_HIP_GFX906`, не трогая `strata` |
| HIP VMM (`cuda.h`) | `include/strata/hip_compat/cuda.h` | Отсутствует в `Strata/include/strata/hip_compat/` | Перенести `cuda.h` (`vmmSupported=1` на `benchmark host` подтверждён!) |
| Wavefront size | wave32 (`warpSize=32`) | **wave64** (`warpSize=64`) | Аудит 26 мест в `kernels.cu` + всех `threadIdx.x & 31` / `waves[kThreads/32]` в `inkling2.cu`, `inkling_attend*.cu`, `inkling_dspark.cu`: где используется `__shfl_*(..., 32)`, убедиться в корректности sub-wave 32 (двух половин wave64) и отсутствии warp-sync багов |
| DPP8 (`inkling_attend.cu:182,189`, `inkling_flash_common.cuh:80-96`) | `__builtin_amdgcn_mov_dpp8`, `v_add_f32_dpp ... dpp8:[...]` | **НЕ существует на gfx906 (GCN5)** | Заменить на gfx906 **DPP16** (`quad_perm:[1,0,3,2]` для `X=1`, `quad_perm:[2,3,0,1]` для `X=2`) + `__shfl_xor(..., 4, 8)` / `ds_swizzle_b32` для `X=4` и broadcast |
| `v_dot4_i32_i8` (`mmq_nvfp4_lean.cu`) | Нативно (RDNA2) | **Нативно на gfx906!** (4× rate) | Перенести, но адаптировать `mmq_nvfp4.cu` / `mmq_nvfp4_tail.cu` под **wave64** конфигурацию `ggml` MMQ (проверить `MMQ_X/MMQ_Y`, shared mem <= 64 KiB) |
| `__builtin_amdgcn_fdot2` (`inkling_attend_h2.cu`) | Нативно (`v_dot2_f32_f16`, 2× FP32) | **Нативно на gfx906!** (2× FP32) | Перенести как opt-in после верификации FP32 flash attention |
| `native_mmvq_segments` | Есть в `PolyStrata/src/kernels/cuda/native_mmvq.cu` | Нет в `Strata` | Портировать `native_mmvq_segments` в `Strata` (с учётом wave64!) |
| Hardcoded `gfx1031` проверки | `inkling2.cu`, `inkling_attend.cu`, `kernels.cu`, `mmq.cu`, `engine.cpp` | Пропустят `gfx906` | Расширить на `gfx906` с отдельными opt-in флагами и замерами |
| `Q5_K` тензоры (4 шт. в нашем GGUF!) | В Unsloth XL их могло не быть (там были Q8_0/NVFP4) | В `Inkling-2-Mini-UD-Q4_K_M.gguf` есть **4 тензора `Q5_K`**! | Проверить, какие именно 4 тензора в `Q5_K` и поддерживаются ли они в `native_mmvq` + `strata_poly_mmq` + `cpu_experts` |

---

## 3. План работ (GPS-карта фаз и гипотез)

### Фаза P0 — Подготовка фундамента и аудит `Q5_K` / совместимости (без простоя прода)
- **Цель:** закрыть все неизвестные до первой сборки.
- **Действия:**
  1. Проверить точные имена 4 тензоров `Q5_K` и всех `BF16` тензоров в `Inkling-2-Mini-UD-Q4_K_M.gguf` (это dense, head, или эксперты?).
  2. Сделать дифф `Strata` vs `PolyStrata` по общим файлам (`include/strata/hip_compat/`, `src/kernels/cuda/native_mmvq.cu`, `src/kernels/cuda/iq_kernels.cu`, `serve/`, `tools/strata_tokenizer.py`) — выделить минимальный чистый набор для переноса.
  3. Проверить в `Strata` версию `ggml` (`GGML_TYPE_NVFP4 = 40`, `mmq-instance-nvfp4` / `mmq.cuh` на wave64).
- **Выход P0:** точный список файлов переноса и подтверждённая совместимость всех типов тензоров в нашем GGUF (`Q8_0`, `NVFP4`, `BF16`, `Q5_K`, `F32`).

### Фаза P1 — Базовая сборка и корректный inference `Inkling-2-Mini` на 1× `gfx906` (веса, текст)
- **Цель:** собрать `strata-poly` под `STRATA_HIP_GFX906=ON` на `benchmark host` и получить **корректные, валидированные логиты/токены** на `Inkling-2-Mini-UD-Q4_K_M.gguf` (пока без агрессивных RDNA2-оптимизаций, сначала базовый корректный путь).
- **Действия:**
  1. Портировать минимальный каркас `src/poly/` в `Strata` (`engine`, `main`, `kernels`, `mmq`, `cpu_experts`, `spill`, `inkling2`, `inkling_attend`, `inkling_dspark` — без лишних ненужных моделей или с чистым подключением) + `include/strata/hip_compat/cuda.h` + `native_mmvq_segments`.
  2. Адаптировать wave32 -> wave64 в `src/poly/kernels.cu`, `inkling2.cu`, `inkling_attend.cu`, `mmq.cu` (убрать/заглушить RDNA2-only `dpp8` до фазы P4, базовый путь на чистом `__shfl_down`/`__shfl_xor`).
  3. Проверить `Q8_0` KV-кэш + `FP16` KV-кэш (референс для parity), SWA ring wrap (>1056 токенов), checkpoint/resume.
  4. **Верификация (обязательный gate):**
     - Юнит-тесты на 1× MI50: `poly_inkling_attend_test`, `poly_mmvq_segments_test`, `poly_norm_q8_test`, `poly_route_test`.
     - Forced-token parity: `Q8_0` KV vs `FP16` KV, chunked prefill vs sequential decode, сверка с CPU-оракулом (`llama.cpp` #32695 + #32657) на фиксированных промптах.
     - Замер **Baseline-0** (TTFT 1K/4K/8K/32K, decode tok/s, VRAM usage, % GPU expert hit rate, профилирование по ядрам).
- **Инвариант:** бинарник `strata` (Qwen3.8) не изменён побитово.

### Фаза P2 — Поддержка DSpark (`dflash` speculative decoding) на `gfx906`
- **Цель:** запустить `dspark-Inkling-2-Mini-Q8_0.gguf` на 1× MI50 и измерить реальный выигрыш по decode tok/s и acceptance rate.
- **Действия:**
  1. Портировать и адаптировать `src/poly/inkling_dspark.cu/.hpp` под wave64 (`gfx906`).
  2. Проверить сбор скрытых состояний на целевых визитах `target_layers = [5, 23, 41, 48]`, `markov_ctx` (`BF16` `markov_w1/w2` `256×200058` — на `gfx906` без аппаратного BF16 проверить скорость и корректность!), `block_size = 8` верификацию.
  3. **Верификация (gate):**
     - Greedy token-ID parity: Inkling **с DSpark** == Inkling **без DSpark** (побитовое совпадение ID на greedy-промптах).
     - `poly_draft_race_test` на реальных весах.
     - Замер: mean accepted tokens / step, draft latency (ms), verify latency для `T=8` vs `T=1`, итоговый decode tok/s на коде и прозе.

### Фаза P3 — Поддержка Vision (`inkling2v`) и интеграция `serve/` (API, тулы, reasoning, картинки)
- **Цель:** полноценный OpenAI/Anthropic-совместимый сервер для Inkling-2-Mini с текстом, reasoning, tool calls и изображениями.
- **Действия:**
  1. Собрать `strata-vision` из зафиксированного коммита `llama.cpp` (`6196d9802e0757a5218f16f91d9a6830793ba800`, PR #32695) на `benchmark host` (сначала CPU-вариант per `PolyStrata/tools/vision/INKLING.md`, ~750 MiB RAM, 0 MiB VRAM — как самый надёжный и не отнимающий VRAM у экспертов; опционально позже оценить вынос на свободную GPU при single-GPU запуске).
  2. Портировать изменения `serve/` и `tools/strata_tokenizer.py` из `PolyStrata`:
     - `inkling2` GPT4O BPE pre-tokenizer (`123456` -> `[70904, 81554]`).
     - `InklingOutputParser` (reasoning, tool calls, `<|end_message|>` boundary, `inkling_literal_tags`, `reasoning_effort`).
     - Передача `SVE1` эмбеддингов (`n_tokens × 1`, `2304` floats) от `strata-vision` в `strata-poly`.
  3. **Верификация (gate):**
     - Smoke `strata-vision`: `READY 2304`, тест кодирования 80×80 и 640×640 PNG (finite floats, корректное число токенов).
     - Юнит-тесты `serve/test_server.py` (включая `test_inkling_image_blocks_and_replayed_literals`).
     - Живой E2E прогон через HTTP API: обычный текст, reasoning, streaming tool call + replay tool result, отмена стрима + новый запрос, запрос с `image_url`.

### Фаза P4 — Профилирование и gfx906-оптимизация Prefill / TTFT (итеративный цикл)
- **Цель:** на основе реального профиля ядра (hipEvent / rocprof / per-kernel table) перенести и адаптировать под gfx906 лучшие prefill-векторы из `PolyStrata`, по одному, с замером и token-ID parity после каждого.
- **Карта гипотез (переупорядочивается по результатам профиля Baseline-0):**
  - **H-P1: NVFP4 W4A8 MMQ для `gfx906` (`v_dot4_i32_i8`, wave64)** — перенос `mmq_nvfp4.cu` + `mmq_nvfp4_tail.cu` + `v_dot4_i32_i8` start (`mmq_nvfp4_lean.cu`). Ускоряет prefill MoE-экспертов (`40` NVFP4 тензоров).
  - **H-P2: Fused Relative-Bias Flash Attention на `gfx906` (`inkling_attend.cu` + `inkling_attend_lean.cu`)** — замена RDNA2 `dpp8` на `gfx906` **DPP16 (`quad_perm`) + `ds_swizzle_b32`**.
  - **H-P3: Packed FP16 (`v_dot2_f32_f16`) в Flash Attention (`inkling_attend_h2.cu`)** — opt-in (не побитовый, требует quality/logit-gap проверки), использует 2× FP16 темп `gfx906`.
  - **H-P4: Pipeline перекрытия DMA/роутера/чекпоинтов** — загрузка экспертов до router D2H readback, батчинг KV-release waits, tuned `rocBLAS` GEMM (проверить `hipBLAS`/FP16-output для dense проекций на `gfx906`).
  - **H-P5: CPU/GPU баланс и приоритет кэша loop-слоёв (`blk.6..17`)** — убедиться, что 100% loop-экспертов (6.56 GiB) жёстко закреплены в HBM2, а оставшиеся ~5 GiB адаптивно кэшируют горячие внешние эксперты.

### Фаза P5 — Профилирование и gfx906-оптимизация Decode + DSpark (итеративный цикл)
- **Цель:** разогнать single-GPU decode (с DSpark и без) на коротком и длинном контексте (до 32K–64K).
- **Карта гипотез (переупорядочивается по профилю после P4):**
  - **H-D1: Fused decode path (`STRATA_INKLING_DECODE`)** — слияние 3 потоков AttnRes, норм + `Q8_1` (`STRATA_INKLING_NORM_Q8`), fused K/V head store, `STRATA_INKLING_TAIL_MOE` (сложение экспертов в tail-запуске), `STRATA_INKLING_ROUTE_DUAL` (копирование роутера верхом на GEMV). На `gfx906` уменьшение числа kernel launch критично из-за ~12–17 us floor (замерено в `2026-11-19-tp-decode-gfx906.md`).
  - **H-D2: Split-key decode attention (`Q8_0` K/V, `inkling_attend.cu`) под wave64** — на MI50 HBM2 = 1024 GB/s (в 2.67× быстрее RX 6700 XT); проверить occupancy (2+ блока на CU на длинных спанах) и векторные 16-байтные чтения.
  - **H-D3: NVFP4 decode-once эксперты + `Q8_0` dense/head MMVQ (`native_mmvq_segments`)** — перенести опыт `gfx906` R4 rows-per-wavefront (`2026-11-18-q4-0-tg-gfx906.md`, `2026-11-19-head-split-gfx906.md`) на `Q8_0` head (`output.weight` 469 MiB -> ~0.5 ms теоретический предел при 1024 GB/s) и NVFP4 экспертов.
  - **H-D4: DSpark `T=8` verify + BF16 Markov head** — профилировать `dspark` (`markov_w1/w2` BF16 `256×200058` ~102 MiB!) и проверить, не стал ли BF16 software-decode узким местом на `gfx906`.

### Фаза P6 — Квалификация, конфиг и ручной деплой / сосуществование на `benchmark host`
- **Цель:** воспроизводимый релиз в `/home/bench/strata/releases/` и отдельный ручной JSON-конфиг (не затирая прод-конфиг Qwen3.8).
- **Действия:**
  1. Собрать чистый релизный бинарник `strata-poly` (+ `strata-vision`), записать SHA-256 и `BUILD.md`.
  2. Подготовить ручной конфиг для Inkling-2-Mini (отдельный JSON, `compose.yaml` бэкапится перед любым переключением).
  3. Полная валидация: `/health`, `/v1/models` (включая `image`), текстовый/tool/vision/DSpark smoke, финальная таблица замеров до/после.

### Фаза P7 — Дорожная карта расширения до Multi-GPU Tensor Parallel (2× / 4× MI50)
- **Зачем заранее учитывать в P1–P5:** в отличие от Qwen3.8 B3 (где 6 all-reduce/слой на HC сделали TP4 невыгодным), у Inkling-2-Mini:
  - **Нет HC** -> только **2 all-reduce на визит** (после Attention `o_proj` и после MoE `down_proj`, payload `2304 × 2 B = 4.6 KB` в FP16 или `9.2 KB` в FP32 на токен).
  - На **TP2** (2× MI50 = 32 GiB): **100% весов + DSpark полностью в HBM2 (0% CPU spill!)**, `12 Q / 4 KV` голов на карту (без репликации KV!), `output.weight` шардируется пополам (~235 MiB/карта), а P2P LL-hop на 2 картах через `hipDeviceMallocUncached` стоит всего **~6–9 us** (замерено в `2026-11-19-tp-decode-gfx906.md`).
  - С **DSpark (`T=8`)** стоимость 2 all-reduce на визит амортизируется на 8 верифицируемых токенов!
- **Архитектурные требования к P1–P5 ради безболезненного TP2/TP4:**
  1. Не смешивать логику владения весами (`Block` / expert cache) с хардкодом `device = 0`: держать `device_id`, `tp_rank`, `tp_size` в контексте движка.
  2. Выделить явные точки редукции (`after_attn_out`, `after_moe_down`, `lm_head_gather`) — в single-GPU это no-op, в TP2/TP4 подключается наш проверенный `hipDeviceMallocUncached` LL all-reduce.
  3. Держать `n_heads_local = kHeads / tp_size`, `n_kv_local = kKv / tp_size`, `n_ff_local` (или EP-шардинг 128 экспертов по 64/32 на карту) параметризованными, а не зашитыми константами в новых `gfx906`-ядрах.
  4. **Первый шаг P7:** сначала **TP2** (устраняет 100% CPU spill + в 3× дешевле P2P-hop, чем TP4), и только после замеров решать, нужен ли **TP4** (или **2×TP2** для 2 параллельных слотов/реплик!).

---

## 4. Главные риски и способы проверки (раннее выявление)

| Риск | Почему важно | Ранняя проверка |
|---|---|---|
| **Wave64 баги в портированных wave32-ядрах** | Тихая порча логитов или NaN, если код неявно ждёт 32 потока в варпе | Forced-token parity (P1) против CPU-оракула #32695+#32657 + юнит-тесты каждого ядра |
| **4 тензора `Q5_K` в нашем GGUF** | В `PolyStrata` тестировали Unsloth `Q4_K_XL` (Q8_0+NVFP4), у нас `Q4_K_M` с 4× `Q5_K` | Проверить в P0, что за тензоры, и покрыть тестом загрузки + parity в P1 |
| **DPP8 отсутствует на `gfx906`** | Ошибка компиляции `hipcc` на `inkling_attend.cu` / `inkling_flash_common.cuh` | В P1 собрать базовый путь без `dpp8`, в P4 написать `gfx906` DPP16 + `ds_swizzle` и сравнить побитово |
| **BF16 на `gfx906` (sink_proj + DSpark Markov head)** | На Vega 20 нет аппаратного BF16 ALU; `markov_w1/w2` ~102 MiB BF16 | Замерить время `dspark` отдельно в P2; при необходимости оптимизировать чтение/конвертацию BF16->FP32 |
| **16 GiB VRAM на 1 карте с 32K–64K KV** | Если не закрепить loop-эксперты (`blk.6..17`, 6.56 GiB) первыми, hit rate резко упадёт | Логировать распределение слотов кэша по слоям (loop vs non-loop) и % GPU hits на каждом прогоне |

## 5. Лог изменений плана (глина)

- **2026-11-23 (P1 — Baseline-0 на 1× MI50 `gfx906`):**
  - Портирован каркас `src/poly/` (`strata-poly` + `poly_inkling_attend_test`) в `Strata/` под `STRATA_HIP_GFX906=ON` (отдельный бинарник, `strata` Qwen3.8 не затронут).
  - Добавлена поддержка формата `inkling2_loop` (`block_count=24`, `loop.count/start/end`, `blk.{6..17}.loop_msg_query.weight`, `blk.{6..17}.loop_{q,k,v,ffn}_ctrl_*`) и замена RDNA2 `dpp8` на `gfx906` DPP16 + `__shfl_xor(..., 8)`.
  - **Находка #1:** в `Strata/src/kernels/cuda/native_mmvq.cu` отсутствовали `case 39/40` (`MXFP4`/`NVFP4`) → без них в VRAM попадало только 512/3072 экспертов (`blk.20..23` Q5_K/Q8_0, 13.7 tok/s). После добавления в VRAM вошло **2,803/3,072** экспертов (12.6 GiB, 98.4% hit rate).
  - **Находка #2 (баг parity):** без `STRATA_USE_HIP=1` на таргете `strata-poly` GPU-эксперты уходили в SwiGLU вместо SiTU (`engine.cpp:3683`). После включения `STRATA_USE_HIP=1` получена **100% побитовая сходимость токенов**:
    - `poly_inkling_attend_test`: **PASS** (window flash 23.92→9.04 ms, full 32K flash 652.6→268.9 ms, decode 16K 0.85→0.43 ms).
    - `tokens=70904,16,81554`: `91927,68026,198,68052,198,68040,198,68079` — совпадение 100% между CPU NVFP4, GPU NVFP4 (`Q8_0` KV), GPU NVFP4 (`FP16` KV), `DECODE+FLASH` и эталоном `PolyStrata`.
  - **Замеры Baseline-0 (1× MI50, `--max-context 262144`, `--prompt-batch 512`, `vram-reserve 1024`, 2732/3072 экспертов в VRAM):**
    - Short (`3 tok`): decode **36.53 tok/s** (`DECODE+FLASH`, 98.4% VRAM hits).
    - `1200 tok` (SWA wrap) + 64 gen: prefill **96.3 tok/s**, decode **34.33 tok/s** (64/64 токенов идентичны с `NORM_Q8+TAIL_MOE+ROUTE_DUAL+PREFETCH`).
    - `4096 tok` + 32 gen: prefill **94.0 tok/s**, decode **28.61 tok/s**.
  - **Главные точки роста по Baseline-0:** prefill 94–96 tok/s (нет NVFP4 W4A8 MMQ и `FLASH_LEAN`/`H2`), decode 28–36 tok/s (нет `native_mmvq_slots`/`ids`/`segments`/`warps_cols` и нет DSpark `T=8`).
- **2026-11-23 (P2 + P4.1 — DSpark + NVFP4 W4A8 MMQ + Flash Lean/H2, коммит `11f22fea`):**
  - Адаптирован загрузчик DSpark под `dspark-Inkling-2-Mini-Q8_0.gguf` (предвычисленные BF16 `markov_w2.weight` + F32 `markov_w2.bias`, уже softmax-нормализованные `ctx_mix`/`markov_ctx_mix`, 7-строчный `mask_embd`, `sliding_window=1025`): 64/64 побитовое совпадение токенов с no-DSpark.
  - Включены `STRATA_HIP_NVFP4_MMQ=1` (`mmq_nvfp4.cu`) и `STRATA_INKLING_LANE_PROB=1` + `FLASH_LEAN` / `FLASH_H2` под `gfx906`:
    - `poly_inkling_attend_test`: `FLASH_LEAN` **PASS** (window 9.04→**3.23 ms**, full 4K 35.55→**11.56 ms**, full 32K 268.9→**85.1 ms**); `FLASH_H2` (`v_dot2_f32_f16`): **2.66 / 8.48 / 60.1 ms**.
    - **Prefill 4K (`--max-context 262144 --prompt-batch 512`):** `94.0` → **`282.5 tok/s`** (`FLASH_LEAN`, **+3.00×**) / **`287.4 tok/s`** (`FLASH_H2`, **+3.06×**). Parity на 64-токенном промпте: 8/8 точное совпадение токенов.
- **2026-11-23 (P5 — wave64 `slots`/`ids`/`segments` + `Q8_0 warps_cols`):**
  - Портированы `iq_mmvq_slots`/`ids` + `mmvq_slot_lanes_kernel<40, 16>`, `native_q8_0_segments_kernel` и `native_q8_0_mmvq_warps_cols` (`NC=1..8`, 64 KiB LDS):
    - **Short 64-tok decode:** `35.93` → **`44.35 tok/s`** (**+23.4%**, 64/64 exact parity).
    - **256-tok prose decode:** `34.31` → **`42.68 tok/s`** (**+24.4%**), `router wait` 22.2 → 18.6 ms/tok.
    - **256-tok с DSpark (`--draft-max 7`):** `33.28` → **`41.20 tok/s`** (**+23.8%**), `63/112` принятых токенов (на реальных чат-промптах с шаблоном acceptance будет выше).
- **2026-11-23 (P3 + P6 — Vision `inkling2v`, `serve/`, квалификация и прод-деплой, коммит `01d76391`):**
  - Собран CPU `strata-vision` из `llama.cpp` `6196d980` (PR #32695, с регистрацией `inkling2_loop` в `llama-arch.cpp`): загрузка 0.7 с, `READY 2304`, 80×80 PNG → 4 SVE1-токена за 43 ms (0 MiB VRAM).
  - Портированы `serve/` (`InklingOutputParser`, `inkling_literal_tags`, SVE1 vision) и `tools/strata_tokenizer.py` (`inkling2` GPT4O BPE), извлечён токенизатор (`200058`).
  - Релизные бинарники в `/home/bench/strata/releases/gfx906-inkling2-01d76391-20261123/`:
    - `strata-poly`: SHA-256 `7ecb575ef8de471f40409cbc5ac45be33e2faaf81a53a11d6020b68125b68d10`
    - `strata-vision`: SHA-256 `b2eeb9bf11988965ff59b27ad6a767a5d7cb471ca97c1f49c549e60f2da92344`
  - Прод-конфиг `/home/bench/strata/configs/inkling-2-mini-ud-q4-k-m-dspark-vision-gfx906-20261123.json` (1× MI50 GPU0, `max-context=262144`, `conversation-cache=16384 MiB / 8 slots`, `temperature=1.0, top_p=1.0, top_k=0, min_p=0.0`, DSpark `--draft-max 7`, CPU Vision `16 threads`).
  - **Живая E2E-проверка на проде (`http://127.0.0.1:8080`):**
    - `/health`: `ok`, `max_context=262144`, `images=true`, `loaded=true`.
    - `/v1/models`: `Inkling-2-Mini-UD-Q4_K_M`, `input_modalities: ["text", "image"]`.
    - Текст + reasoning + код (256 ток): **40.3 tok/s**, DSpark `107/199` (53.8% accept), VRAM hit **97.4%**.
    - Tool call (`lookup_card` → `{"key":"blue"}`): **56.3 tok/s**, DSpark `44/67` (65.7% accept), VRAM hit **93.1%**.
    - Vision (80×80 красный PNG → `"Red"`): **58.8 tok/s**, DSpark `27/31` (87.1% accept), VRAM hit **97.0%**, 2.05 с E2E.
  - **Откат на Qwen3.8:** `cd /home/bench/strata && ./stratactl rollback compose.yaml.before-inkling2-20261123` (плюс бэкап `serve.before-inkling2-20261123` и `tools/strata_tokenizer.py.before-inkling2-20261123`).
  - **Оставшиеся ограничения / следующие шаги:** работает в single-GPU режиме на GPU0 (GPU1–3 свободны; следующий этап P7 — TP2 на 2× MI50 уберёт остаточные ~2.6% CPU expert spill и ускорит decode/head ~1.5–1.8×); `stratactl status` предупреждает о несовпадении `exe` с `/qualified-strata` потому что `server.py:poly_engine()` проверяет basename `strata-poly` (при этом контейнер `running; health: healthy` и `Live model: Inkling-2-Mini-UD-Q4_K_M; loaded: True`).
  - Клонирован `0FL01/PolyStrata` локально в `PolyStrata/`, добавлен в `.gitignore` и `AGENTS.md`.
  - Разобраны GGUF на `benchmark host`: `Inkling-2-Mini-UD-Q4_K_M.gguf` (15,841 MiB, 40× NVFP4 + 150× Q8_0 + 4× Q5_K + 32× BF16), `dspark-Inkling-2-Mini-Q8_0.gguf` (480.55 MiB), `mmproj-F16.gguf` (609.73 MiB).
  - Проверен HIP VMM на `benchmark host` (`gfx906`, ROCm 7.14): `vmmSupported=1, gran=4096` — VMM KV-кэш работает!
  - Аудит `PolyStrata/src/poly/`: подтверждены `v_dot4_i32_i8` и `v_dot2_f32_f16` (оба нативно есть на `gfx906`!), локализована единственная RDNA2-only инструкция (`dpp8` в `inkling_attend.cu` / `inkling_flash_common.cuh`).
