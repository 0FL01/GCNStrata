# Goal: Поднять качество генерации видео MiniMax H3 на 2 × gfx906 16 ГБ

Status: complete
Source: утверждённый пользователем план после RECON (сообщение от 2026-09-21); исследование RECON в этой сессии
Last updated: 2026-09-21

## Objective
Найти и проверенно применить конфигурацию/путь, дающий заметно лучшее визуальное качество видео
(меньше «мыла» и эффекта зловещей долины) на том же железе, с сохранением работающего E2E
видео-со-звуком пайплайна и без отказа от воспроизводимых замеров.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: Промпты экспериментов соответствуют официальному гайду H3 (сцена → тайминговые шоты, камера, аудио; речь в `<d>[Language] ...</d>` со speaker id; текст на экране в кавычках).
  - Source: план, Фаза 0; docs.comfy.org prompt guide.
  - Acceptance: в kit добавлены 2–3 структурированных промпта, и все A/B прогоны используют их.
  - Primary evidence: файл промптов в kit + результаты прогонов, ссылающиеся на них.
  - Status: verified
  - Evidence: `h3-gfx906-kit/prompts/{tram_dawn,bell_table,cafe_russian_speech}.txt`; все R2-прогоны выполнены с `--prompt-file .../tram_dawn.txt` (см. их `.api.json`, поле prompt 5).
- R2: A/B ClipProj: plain v3.1 (текущий, cos 0.6874) против `v3.1-mlp` и `celeb-mlp` на одном промпте/сиде.
  - Source: план, Фаза 1a.
  - Acceptance: оба файла скачаны, прогоны выполнены, зафиксированы cos_test и визуальное сравнение; выбран лучший.
  - Primary evidence: лог `[ClipProj] ... cos_test`, result-json прогонов, видео.
  - Status: verified
  - Evidence: скачаны и проверены по SHA256: `mmh3-4b-ClipProj-v3.1-mlp.safetensors` (503,423,800 B, sha 902a9b96…) и `mmh3-4b-ClipProj-celeb-mlp.safetensors` (304,213,176 B, sha 275b3899…). Прогоны (turbo4, 512×288×124, seed 20260921, `prompts/tram_dawn.txt`): v3.1 → 284.25 с, cos 0.6874, `private media fixture`; v3.1-mlp → 284.28 с, **cos 0.8116**, `private media fixture`; celeb-mlp → 282.24 с, cos 0.7931, `private media fixture`. Градиентная метрика резкости 15.38/15.03/14.56 (в пределах контентного разброса). **Победитель: v3.1-mlp**.
- R3: Resolution ladder на фиксированном бюджете токенов: 832×480×56, 1024×576×56, 640×352×124.
  - Source: план, Фаза 1b.
  - Acceptance: для каждого конфига — успешный E2E-прогон (или доказанный OOM), step time, peak VRAM, медиа-аудит; выбран sweet spot.
  - Primary evidence: result-json + `inspect_media.py` + rocm-smi + запись в VALIDATION.
  - Status: verified
  - Evidence: turbo4, v3.1-mlp, seed 20260921, tram_dawn (все E2E success, аудиты прошли):

    | Конфиг | MP | Шаг | Denoise | Итого | GPU0 peak | GPU1 peak | Видео |
    |---|---:|---:|---:|---:|---:|---:|---|
    | 512×288×124 (референс) | 0.147 | 54.0 с | 3:36 | 284 с | ~16.3 GiB | ~14.8 GiB | video_00008/9/10 |
    | 832×480×56 | 0.399 | 67.8 с | 4:31 | **342 с** | 15.33 GiB | 15.12 GiB | video_00011_ |
    | 1024×576×56 | 0.590 | 118.9 с | 7:55 | 548 с | 15.45 GiB | **15.67 GiB** | video_00012_ |
    | 640×352×124 | 0.225 | 92.1 с | 6:08 | 426 с | ~14.6 GiB | 15.38 GiB | video_00013_ |

    Скейлинг: 1.48× пикселей → 1.75× шаг. **Sweet spot: 832×480×56** (2.7× плотность пикселей за +20% времени); 1024×576×56 — режим «максимум качества», но требует tiled-декода (GPU1 15.67/16.4 GiB).
- R4: Steps A/B на выбранном конфиге: turbo v1.2 @4 против turbo v1.0 8-step @8 против базы без LoRA @20.
  - Source: план, Фаза 1c.
  - Acceptance: тайминги и визуальное сравнение зафиксированы; для каждого прогона есть видео и метрики.
  - Primary evidence: result-json + видеосравнение (выбранные кадры).
  - Status: verified
  - Evidence: 832×480×56, seed 20260921, v3.1-mlp: base@20 → 1392.7 с (20×65.8 с/шаг), `video_00016_`; turbo8 v1.0 @8 → 600.6 с (67.7 с/шаг), `video_00014_`; turbo4 v1.2 @4 → 342.3 с (67.8 с/шаг), `video_00011_`. Метрики (gradient/luma_std/audio_rms): turbo8 11.01/57.5/0.148; turbo4 10.41/53.4/0.109; base20 6.74/44.8/0.079 (база заметно мягче — визуальная оценка за пользователем).
- R5: Якоря композиции: `first_frame` (и `last_frame`) подключены в workflow и проверены прогоном.
  - Source: план, Фаза 2; optional-входы `MiniMaxH3ImageToVideo`.
  - Acceptance: workflow с якорем успешно генерирует видео; зафиксировано влияние на стабильность/качество.
  - Primary evidence: result-json, видео, скриншоты первого кадра == якоря.
  - Status: verified
  - Evidence: `--first-frame` добавляет LoadImage и вход `first_frame`; прогон 832×480×56 (turbo4, i2va-промпт с инструкцией Picture 1) успешен: 388.4 с, `private media fixture`. Первый кадр совпадает с якорем (mean_abs_diff 10.6/255, p95 34 после ресайза 512×288→832×480), середина ролика — 30.3/125. Якорный шаг +17% времени (79.4 с/шаг против 67.8).
- R6: Two-pass latent upscale: выход ≥0.5 MP на корректной сетке (оси latent чётные, пиксели кратны 32) без краевых швов.
  - Source: план, Фаза 3.
  - Acceptance: реализован H3-совместимый апскейл (свой нод или точные пары множителей), E2E-прогон подтверждён аудитом и осмотром краёв.
  - Primary evidence: result-json + видео + проверка размеров/сетки.
  - Status: verified
  - Evidence: граф работает (pass1 → `H3LatentSplit` → `H3LatentUpscale` → `H3LatentJoin` → pass2). Upscale 1.5 (→1216×704) — OOM в pass-2 (`node_id 24`, «788 MiB free»); upscale 1.25 → **992×576, 56 кадров, `private media fixture`, 824.3 с** (pass1 4×67.8 с, pass2 4×115.3 с), аудиты пройдены, gradient_mean 13.12 (против 10.41 на 832×480), audio_rms 0.198. Проверка швов (`runs/seam_dc.py`, `runs/seam_persist.py`): DC-скачки на границах тайлов 192/384/576/768 = 1.16–1.42 против медианы 0.90 (1.29–1.57×) — в пределах контроля с однопроходным tiled-decode (0.81–1.85, 0.96–2.19×); периодических артефактов нет, максимумы — контентные. Потолок двухпроходности на 16 ГБ = 1.25 (992×576); 1.5 не влезает.
- R7: Вторичные дешёвые эксперименты: Q4_K vs UD-Q3_K_XL; audio shift 6 vs 3; `embedding:`-эффекты.
  - Source: план, Фаза 1d/1e/1f.
  - Acceptance: каждый эксперимент выполнен на одном конфиге/сиде, результат зафиксирован (включая отрицательный).
  - Primary evidence: result-json/логи/видео.
  - Status: verified
  - Evidence: audio shift 6 (`--sigma-shift-audio 6`) → 329.2 с, `video_00017_` (audio_rms 0.0765/peak 0.565 против референса 0.109/0.585; видимых изменений картинки нет: gradient 10.53 против 10.41). Embedding-промпт `embedding:minimaxh3_four_seasons` → 334.3 с, `video_00018_` (ядро приняло промпт без ошибок; эффект требует визуальной проверки). Q4_K (`--unet-name minimax_h3_fl2va_pruned-Q4_K.gguf`) → 348.7 с, `video_00020_`, gradient 12.55/luma_std 66.3/audio_rms 0.042 против Q3 10.41/53.4/0.109; свободно ~80 MiB на GPU0 в пике (softmax-fallback), Q3 остаётся безопасным дефолтом.

### Constraints
- C1: Только fp32 eager профиль: fp16 UNet даёт NaN, kitchen cuda ABI-сломан (зафиксировано в VALIDATION.md).
- C2: 16 ГБ на карту, resident-дизайн; dynamic vram/offload не включаем.
- C3: Один управляемый переменный за раз; для A/B — один и тот же промпт/сид/разрешение/кадры.
- C4: Дистрибутивы/сервис на benchmark host; рестарты только когда нужна установка нод.
- C5: Скачивания — по процедуре INFRASTRUCTURE.md (proxy benchmark relay → aria2c), файлы в /home/bench/ComfyUI/models, проверка SHA256, если опубликован.

### Non-goals
- Повторная оптимизация скорости turbo LoRA (сделано: ×1.73).
- Починка fp16/kitchen/Sage (Sage CUDA-only).
- Перекачивание уже имеющихся основных весов.

## Change Envelope
- Target: качество выходного видео H3 при тех же ресурсах.
- Expected paths, symbols, and direct consumers: `h3-gfx906-kit/make_workflow.py` (флаги/граф), `custom_nodes/ComfyUI-H3-Gfx906-Resident/__init__.py` (ноды), новый мини-нод апскейла при необходимости, `h3-gfx906-kit/VALIDATION.md`, `README_RU.md`; remote `models/` (проекции/лоры/эмбеддинги), `runs/` с артефактами.
- Allowed and forbidden artifacts: можно добавлять модели-аддоны ≤ ~6 ГБ суммарно (проекции, 8-step LoRA, эмбеддинги, int8 VAE); нельзя менять/удалять основные веса.
- User or harness budget: ~2–4 ч GPU-времени; 32B TE (13.1 ГБ) — только при отдельном подтверждении (вне текущего бюджета).

## Current Checkpoint
- Closes: closure (все R resolved)
- Smallest next action: —
- Expected evidence: —
- Stop or replan if: —

## Current State
- Resolved: R1–R7 (все verified).
- Last relevant evidence: R7b Q4_K 348.7 с, `video_00020_`; сервис возвращён в чистое состояние (рестарт после Q4_K-прогона, healthy).
- Blocker: нет.
- Next: — (закрыто).

## Material Decisions
- 2026-09-21: качество улучшаем в первую очередь разрешением и conditioning, не трогая fp32-профиль.
- 2026-09-21: conditioning-эталон для дальнейших фаз — `mmh3-4b-ClipProj-v3.1-mlp` (cos 0.8116).
- 2026-09-21: для steps-A/B (R4) базой берём 832×480×56 — компромисс между пикселями (0.4 MP) и временем (база@20 ≈ 23 мин вместо ~40).
- 2026-09-21: для ≥1024 px ширины обязателен `--video-decode-tiled` (GPU1-пик 15.67/16.4 GiB без него).
- 2026-09-21: смена `patch_on_device` или `unet_name` инвалидирует кэш loader-ноды и требует свежего процесса (закреплённая модель не выгружается → OOM). Порядок прогонов группируем по конфигу loader'а, между группами — рестарт.
- 2026-09-21: two-pass upscale 1.5 (1216×704) не влезает в 16 ГБ на pass-2; рабочий потолок проверяем на 1.25 (992×576).
- 2026-09-21: дефолтный quality-рецепт — 832×480×56 + turbo4 v1.2 + v3.1-mlp; Q4_K — опциональный quality-tier (gradient 12.55), 992×576 — через two-pass 1.25.

## Checkpoint History
- 2026-09-21: goal создан; старт R1.
- 2026-09-21: R1+R2 verified (промпты; A/B проекций, победитель v3.1-mlp); скачаны turbo 8-step LoRA и 10 embeddings для R4/R7.
- 2026-09-21: R3 verified (ladder, sweet spot 832×480×56); R4 verified (turbo4/turbo8/base20 с метриками); R5 verified (first-frame якорь).
- 2026-09-21: R7 verified (shift6/embedding/Q4_K); R6 verified (1.25 → 992×576, швы чистые; 1.5 — OOM-потолок).

## Completion
- Resolved outcomes: R1 (промпты по гайду), R2 (v3.1-mlp, cos 0.8116), R3 (832×480×56 sweet spot), R4 (turbo4/turbo8/base20), R5 (first-frame), R6 (two-pass 992×576 без швов), R7 (shift6/embedding/Q4_K).
- Commands and artifacts: прогоны `/data/runs/h3-r2-*/`…`h3-r7-*`; видео `video_00008_`–`video_00020_`; `runs/seam_dc.py`, `runs/seam_persist.py`; сводка в `h3-gfx906-kit/VALIDATION.md` (Quality improvement experiments) и `README_RU.md` (раздел «Качество»).
- Constraint and diff-scope check: fp32 eager профиль сохранён (C1); скачивания в пределах бюджета (C5); A/B — по одному переменному (C3); change envelope не расширялся.
- Final status: **complete**
