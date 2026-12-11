# Goal: Qwen-Image-2.1 Turbo r128 (вариант A) — сравнение скорости с базой 25-step

Status: complete
Source: user instruction 2026-09-25 «вариант A бери, делай копию плана в goal и начинай работу»; исходный контекст — Viggle/Qwen-Image-2.1-viggle-turbo v0.2.1, RECON 2026-09-25
Last updated: 2026-09-25

## Objective
На `benchmark host` сравнить базовый INT8 рецепт (25 steps) с полным distilled-рецептом Viggle Turbo **r128** (6 steps) при одинаковых prompt/seed/размере/фото/VAE/placement и отчитаться wall-clock + QC.

## Execution Directive
Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes
- R1: Goal-документ с копией плана создан в `docs/goals/`
  - Source: «делай копию плана в goal»
  - Acceptance: файл `docs/goals/2026-09-25-qwen-turbo-r128-ab.md` существует и фиксирует вариант A.
  - Primary evidence: наличие файла.
  - Status: verified
  - Evidence: этот документ.

- R2: LoRA r128 скачана и доступна ComfyUI
  - Source: RECON-план, вариант A; `Viggle/Qwen-Image-2.1-viggle-turbo` v0.2.1 `Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r128.safetensors` (~680 MB)
  - Acceptance: файл лежит в `/home/bench/models-nvme/qwen-image-2.1/`, симлинк в `ComfyUI/models/loras/`, размер совпадает с HF.
  - Primary evidence: `ls -lh` + `stat -c %s` на benchmark host.
  - Status: verified
  - Evidence: `679604800 bytes`, `.aria2` нет, journal `Download complete ... OK 5.1MiB/s`; симлинк в `models/loras/`; safetensors-header: 454 тензора, `lora_A` есть, `transformer.r=128/alpha=128`. Прямой маршрут benchmark host→CDN рвал TLS (aria2 и curl), качали через штатный proxy `benchmark relay:18081` (INFRASTRUCTURE.md); после загрузки proxy-юниты остановлены.

- R3: Авторские узлы установлены, сервер их видит
  - Source: RECON-план; `comfyui/viggle_turbo.py` из снапшота `100c7094` (`ViggleTurboLora` unmerged `y=Wx+BAx` + `ViggleTurboSigmas`)
  - Acceptance: `viggle_turbo.py` лежит отдельным файлом в `custom_nodes/`, после рестарта в idle-окно узлы видны в `/object_info`.
  - Primary evidence: `curl /object_info` содержит `ViggleTurboLora` и `ViggleTurboSigmas`; `journalctl -u comfyui-qwen` без traceback.
  - Status: verified
  - Evidence: `viggle_turbo.py` 5469 B (совпадает с 5.47 kB upstream), import `0.0 seconds`, без traceback; `/object_info` отдаёт оба узла, LoRA видна в списке `lora_name`. Рестарт в idle-окно (queue 0, промптов 10 мин не было).

- R4: A/B замер база vs turbo опубликован
  - Source: «сравнить скорость генерации текущей модели с турбо лорой»; A/B план: база 25-step vs полный distilled-рецепт 6-step
  - Acceptance: один и тот же T2I + edit кейс прогнан базой и turbo (prompt/seed/размер/фото/VAE/placement зафиксированы); в документе есть wall-clock обоих и QC-вердикт.
  - Primary evidence: `history` + PNG outputs + время выполнения.
  - Status: verified
  - Evidence: все 4 прогона warm (кроме отдельно помеченного cold), seed 7, placement DiT cuda:0 / TE+VAE cuda:1, VAE tiled 256/64/64/8.
    - T2I 1024², prompt «mountain lake sunrise»: база KSampler 25-step euler/simple — 200.52s, QC pass (чисто); turbo (ViggleTurboLora 1.0 + ViggleTurboSigmas + euler + BasicGuider) — 71.22s, QC pass (чисто). Ускорение end-to-end 2.82×.
    - Edit, ref `private media fixture`, prompt «golden sunset», resolution 992 (сознательное отклонение от 1024 по issue #16435), denoise 1.0: база 25-step + MSAF shift 1.73 — 317.95s, композиция верна, но кадр в горизонтальных scanline-полосах (QC: rendering fail); turbo 6-step без MSAF — 91.88s, чисто (QC pass). Ускорение 3.46×.
    - Сохранены четыре результата A/B; edit в 992².
    - Наблюдение вне зачёта (n=1): первый прогон после рестарта (база T2I cold, 230.04s) дал полосатую кашу при том же seed 7; повтор warm — чисто. После рестарта ComfyUI делать один warmup-прогон перед боевыми.

### Constraints
- C1: Базовый квант не менять: DiT `qwen_image_2.1_int8_convrot` cuda:0, TE `qwen3vl_8b_int8_convrot` cuda:1, VAE `qwen_image_2.1_vae_bf16` FP32 tiled 256/64. Не переносить вслепую остальные настройки демо-workflow.
- C2: Рестарт/ре rough recreation/benchmark — только в idle-окно после проверки очереди (`/prompt` queue_remaining=0) и без активных запросов. Веса моделей не удалять. `.env` не печатать/не копировать.
- C3: Turbo-рецепт точный: `strength=1.0`, сырые сигмы `1.0,0.9375,0.875,0.75,0.5,0.25` через `ViggleTurboSigmas` (resolution-shift внутри), `euler` + `BasicGuider` без CFG, без двойного shift, без `steps=6` в старом KSampler.

### Non-goals
- r256, bf16-база, v0.2/v0.1 артефакты, dense-text доводка, чистка диска, рефактор workflow-шаблонов.

## Change Envelope
- Target: throwaway A/B замер + 1 LoRA + 1 node-файл; основные шаблоны `qwen21_simple_*` не перезаписывать.
- Expected paths, symbols, and direct consumers:
  - `/home/bench/models-nvme/qwen-image-2.1/Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r128.safetensors`
  - `ComfyUI/models/loras/` symlink
  - `ComfyUI/custom_nodes/viggle_turbo.py` (`ViggleTurboSigmas`, `ViggleTurboLora`)
  - throwaway workflows для A/B (T2I + edit, 992 вместо 1024 для edit по issue #16435)
- Allowed and forbidden artifacts:
  - Allowed: 1 скачанный safetensors (~680 MB), 1 новый node-файл, временные workflow/output PNG.
  - Forbidden: изменение базовых весов, слияние LoRA в веса, новые зависимости/сервисы.
- User or harness budget: диск NVMe 109G free; VRAM лимит ~16G/GPU (Total VRAM 16368 MB); ComfyUI 0.37.0 + torch rocm10.2 nightly как есть.

## Current Checkpoint
- Closes: —
- Smallest next action: нет — все R* закрыты. Возможный follow-up (не часть контракта): r256 при провале QC r128 на dense-text — не потребовался (r128 прошёл оба кейса).

## Current State
- Resolved: R1–R4 verified. Turbo r128 работает на gfx906 через MultiGPU-раскладку: T2I 2.82×, edit 3.46× end-to-end, оба QC pass.
- Last relevant evidence: `Prompt executed in 200.52 / 71.22 / 317.95 / 91.88 seconds`; 4 PNG в `output/qwen21-ab-*`.
- Blocker: нет.
- Next: решение пользователя — переводить ли экспериментальную ветку на turbo по умолчанию.

## Material Decisions
- 2026-09-25: взят вариант A (r128). r256 — только вторым плечом при провале QC r128. База и placement фиксированы.
- 2026-09-25: edit-A/B на resolution 992 для обеих веток (отклонение от дефолта 1024 по issue #16435, зафиксировано в Change Envelope заранее).
- 2026-09-25: turbo-edit без ModelSamplingAuraFlow (авторский рецепт; иначе двойной shift поверх ViggleTurboSigmas).

## Checkpoint History
- 2026-09-25: RECON (VRAM/логи/HF/README/код узлов) → выбор A, план A/B на ревью.
- 2026-09-25: R2 — r128 скачан через proxy (679604800 B), симлинк + header-check.
- 2026-09-25: R3 — viggle_turbo.py установлен, рестарт в idle, оба узла в object_info.
- 2026-09-25: R4 — T2I A/B (200.52s vs 71.22s) + edit A/B (317.95s vs 91.88s), QC: turbo оба pass, база T2I pass / edit scanline-fail; cold-start наблюдение зафиксировано.

## Completion
- Resolved outcomes: R1, R2, R3, R4 — все verified (см. Evidence в каждом).
- Commands and artifacts: LoRA + symlink, четыре PNG и замеры; временные прокси и диагностические процессы остановлены.
- Constraint and diff-scope check: базовые веса/шаблоны не тронуты; LoRA не сливалась; рестарт один, в idle-окно; C1–C3 соблюдены.
- Final status: complete
