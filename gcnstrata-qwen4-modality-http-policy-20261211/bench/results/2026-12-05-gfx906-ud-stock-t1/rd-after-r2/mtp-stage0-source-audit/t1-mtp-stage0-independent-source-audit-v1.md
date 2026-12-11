# MTP на GPU0: независимый source audit текущего HC R2

**TL;DR:** существующий механизм переноса MTP на первый owner подходит для узкого отдельного opt-in. Нового ownership/lifetime blocker в проверенных вызовах не найдено; текущий запрет `!mtp_first` в role-view admission остаётся реальным блокером и требует явного ограниченного расширения. Производительность и качество новой конфигурации ещё не измерены.

Источник — canonical `982eaa89ca79150e99f795ac1055e745a0afe242`, selected ELF `322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188`. Все исходники сверяются с `git show` и текущими bytes. JSON receipt содержит полный набор SHA, диапазоны — отдельный `.spans.json`. Этот audit не запускает сборку, native runtime, SSH MI50 или HTTP.

## Почему гипотеза заслуживает небольшого аппаратного screen

В профильном actual AgentOps request15635/512 на предыдущем R1 чистый decode составлял69.786 t/s,296окон по24.79ms. У traced запуска union времени kernel на owners0–3 составлял2.7568/3.5268/3.3890/4.6487s. Последний owner вместе с native head держит MTP; перенос drafter на менее занятого первого owner может уменьшить конкуренцию. Это гипотеза: union timings пересекаются, из них нельзя вычитать обещанный выигрыш.

Профиль имеет12.94% traced TG overhead и615 unmatched launch API в PP. Для emitted decode unmatched count0, но поле `target_bidirectional_correlations_complete` внутри section буквально `false`; оба факта сохранены. Профиль R1 не подменяет свежий контроль R2 с HC.

## Проверенные зависимости

**Role views не используют MTP device.** `generate.cpp:1401–1421` выбирает target owner по layer и меняет только target plan/cache/PCIe pointers общего Drive. `expert_source.cpp:4019–4049` берёт immutable host GGUF parts; ограничение четыре строки и fallback сохраняются. MTP загружает собственные resident experts и не обращается к этому target CPU planner. Запрет `!mtp_first` в `generate.cpp:9877` ограничивает ранее квалифицированную форму, а не исправляет установленную зависимость view pointer от последнего owner.

**Embedding и PLE.** `native_head.cpp:194–298` задаёт один portable mapped native embedding; fallback при невозможности pinning размещён на primary GPU0. MTP `record_front` использует этот native gather на своём stream. При `mtp_first` bind получает primary WeightTable и SessionState. `mtp.cpp:1770–1784` читает host `ple_prev` в локальную копию и вызывает host prefetch; target PLE не меняется. Асинхронная chain не выполняет этот PLE-prefetch участок. Draft RoPE/KV привязаны к выбранному SessionState, не к последнему owner по умолчанию.

**Final residual lifetime.** Last-owner `done`/`pl_finish` завершает запись `V1(A).final_R` до `chain_launch`. `stage_source_R` копирует T×4×2560×4 bytes в отдельный `pl_mtp_R` на stream drafter. Следующее окно использует другой parity. До повторного last-owner использования исходного parity следующий verdict ждёт завершения предыдущей chain (`generate.cpp:17087–17095`). Target commit меняет GDN/PLE/indexer state, не `R_` (`verify.cpp:2863–2984`). Это важнее предположения о достаточной скорости копии.

**Обычный prefill уже имеет безопасный fallback.** `generate.cpp:11557` выключает batched draft-KV попытку при `mtp_first`; `Prefill::draft_kv` дополнительно проверяет совпадение устройств. `MtpDrafter::prefill` переключается на свой device и копирует строки с owner3. Last-owner callback ждёт target stream, а существующий HIP default синхронизирует каждую группу MTP перед возвратом. Workspace не переиспользуется раньше чтения. Текущий selected R2 не задаёт `STRATA_SPLIT_MTP_BATCH` или `STRATA_MTP_PREFILL_SYNC`.

**STOP, rollback и snapshot.** Уже существующий pipeline завершает doomed fronts, возвращает snapshot и replay retained commit; после STOP обслуживает outstanding work, синхронизирует owner streams и MTP stream. Snapshot capture/validate/restore и `SNAPSHOT_VERIFY` явно выбирают draft KV на owner0 при `mtp_first`; all-owner hash тоже переносит draft hash на owner0. Сырые MTP hash не становятся от этого точным универсальным frontier. В generic `pl_drain` имеются унаследованные непередаваемые наружу ошибки service/sync: source audit не заменяет actual error/STOP/drain gates.

**Другие guards не трогаем.** KNOWN_PP4 имеет отдельное `!mtp_first`, остаётся0. Primary commit overlap и borrowed-head admission относятся к двум owners и не включаются на текущих четырёх. HC использует прежние per-owner workspace и kernels; moving draft не меняет его ShortState механизм.

## Memory и numerical policy

Actual HC state лог подтверждает MTP load814MiB (округлённо;675experts+111dense) и subset58963rows/118.1MiB. Load происходит до cache sizing. При GPU0 он уменьшит свободную память primary; `mtp.bind_bytes` дополнительно вычитает subset/logits reserve на primary. GPU3 освобождается от load, main head остаётся там. На bind GPU3 временно собирает subset и копирует его на GPU0.

Сохраняются старый expert profile, variable per-layer blob strides, reserves и обычный static sizing. Фактические owner slots после переноса нельзя предписывать равными15944. Нужно записать slots/bytes/freeVRAM и проверить отсутствие resize/fallback. Изменение resident set означает изменение CPU/GPU dispatch и возможные отличия reduction/траекторий при default CPU2. Это placement policy при исходных весах, не bitwise exact optimization.

Дополнительный source-derived residual payload:40,960B/строку,81,920B для W2 chain,327,680B для восьми строк. Для cold15635 bulk до15634строк —640,368,640B (около610.7MiB). Это размер аргументов копирования, не измеренные PCIe/HBM bytes и не прогноз времени. Путь HIP может иметь свой peer/staging overhead.

## Минимальный opt-in и screen

Новый `STRATA_UD_T1_MTP_STAGE0` принимает только absent/0/1; defaultOFF. Для1 нужны roleviewON, явный existing `STRATA_MTP_STAGE0=1`, actual `mtp_first`, `mtp.device()==0`, last-owner3 и неизменные static4owner/split10,23,36/capturedPW2/spec6/W2/fulltarget guards. Начальный scope — ownedPP4096, pipe0, HC трифлагаON, KNOWN0, defaultCPU2, исходные assets/reserves. Недостаточные условия должны давать error, не тихий fallback. Старое поведение при newflag0 не расширяется.

Чистый same-candidate-ELF OFF/ON/ON/OFF, свежий process на arm. Два прогрева, затем real15635/512, C04/512, C01/256, FIRST real AgentOps prime6747/cap1→equal-prefix/cap1→append97/cap128, повтор C04. Long/tool fixture LCP865 проверен; completed system boundary862 меньше root threshold2048. Actual prefix/PP всё равно проверять, старые timing/physical-cache counters не превращать в exact oracle. Natural EOS сохранять. Отдельно PP/TTFT, TG, wall, output counts, actual MTP device/windows/acceptance/chain-late, per-owner memory. Cumulative host staging time не называть GPU DMA latency.

При воспроизводимом выигрыше — same-policy functional state gate с accepted/rejected/force-miss, ragged caps, STOP/PP/reset, fixed follow-up, park/remount owner0 draft,64K/256K, затем frozen AgentOps/heldouts без изменения budgets/goldens и semantic pass-set nonregression. Cross-placement output/state equality заранее не требовать. Actual authenticated serving и selected-R2 recovery обязательны до выкладки.

## Воспроизведение

`python3 -B A/review_t1_mtp_stage0_source_v1.py` печатает deterministic JSON после повторной сверки source/evidence SHA. `--output A/NEW_NAME.json` создаёт только новые audit/spans files и отказывается перезаписывать существующие.

Никакого performance gain, hardware qualification или production change этот source receipt не объявляет.
