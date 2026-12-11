# Post-promotion stock T1 / PW2 lease draft v2

**Готов source-checked генератор lease kit. Конкретный lease ещё не привязан и не заморожен: actual T1 cutover должен сначала завершиться с `QUALIFIED_STOCK_T1_SELECTED`. Никаких MI50/GPU/HTTP/build действий при этой подготовке не выполнялось.**

Preparer:
`/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203/prepare_t1_pw2_postpromotion_lease_v2.py`.
Runtime hooks и host review находятся рядом с этим README. Исходный I15 lease,
его template и все frozen экспериментальные пакеты не менялись.

## Контрольный поток

Генератор не копирует и не заменяет весь существующий lease protocol. На amude
по-прежнему читается исходный template с SHA
`cbbba773ee77e2dc52def75294392272706d4f5247f00252608c3777fe94f497`.
Он по прежним exact pins материализует original outer/inner. Далее в generated
inner воспроизводятся три существующие baseline-v2 правки: fail-closed KFD,
owned PP admission, ordinary footer. SHA исторического результата должен быть
`2908a9e8b60b8d29abf984fef2e431748fbf0ffcd662f7348d56b00a3cda9135`.
Только после этой проверки добавляются выбранные T1 recovery hooks.

Outer остаётся byte-identical actual baseline-v2
`38e967a1ff66e38859208f555ed0aaf16bb9593a372833ff937779511c42ae39`.
Build admission, idle/GPU-busy/compact0 checks, original driver transport,
GPU lock descriptor9, signal traps,30-second KFD fences и native Docker
arguments сохраняются. Полный экспериментальный хвост inner, начиная с
`LOOP_MTP_PROFILE`, побайтово равен baseline-v2. Legacy donor аргументы затем
обрабатывает прежний ordinary T1 driver; его workload/env/weights этим kit
не меняются.

Новые проверки:

- Перед outer — exact actual deployed/qualification/config/compose/tools pins,
  selected T1 verifier, sole healthy idle container и release/pack checksums.
- Сразу после exclusive `flock` — повторная actual selected T1 verification.
- Перед restore — тот же selected T1 compose/config/qualification/tool/ELF,
  empty KFD и неизменная selection.
- После `stratactl start` — authenticated actual T1 identity под тем же lock.
- После завершения inner — сохранённый authenticated smoke/restored status,
  under-lock identity и повторная selected T1 verification.

`BASE_ELF` outer равен v4
`404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb`.
I15 присутствует только как explicit rollback provenance из `deployed.json`.
Код не выбирает Compose файлы и не вызывает I15 identity verifier. Если
selected config/compose неожиданно изменились, restore отказывается запускать
непроверенную production; автоматического переключения на I15 нет.

## Неудачный STOP

Actual reviewed `ops/stratactl` SHA
`01b0dced081a6ee27da6394f8f4448135bf9fdec380bd903fcd0ed8a442f8fd4`
сначала проверяет idle/open API connections. После успешного docker stop он
также может завершиться ошибкой при сохранении logs или Compose down.
Поэтому прежний unconditional Docker stop fallback заменён узкой классификацией:

- Та же T1 production ещё активна: сохраняем её, эксперимент не начинается.
  Повторного/принудительного stop нет; idle claim не делается.
- Нет running containers и KFD пуст, selected container отсутствует/остановлен:
  устанавливается прежний `stopped=1`, существующий EXIT trap восстанавливает T1.
- Состояние неизвестно, KFD недоступен или есть посторонний workload:
  fail closed, без запуска эксперимента и без принудительного удаления.

Last-resort experiment cleanup сужен от удаления по имени до фактического
CID/name/label proof из `container-owner.json` этого run. Поддерживается
существующий native `owned_container.py` label `strata.mtp-width-screen`.
Неподтверждённый CID не удаляется. Ошибка recovery остаётся ошибкой;
`lease-recovery.json` не превращает неудачу эксперимента в успех.

## Обязательные actual inputs после cutover

Нужны локально собранные, неизменные копии:

- Deployment directory: `deployed.json`, `deploy.exit=0`, обе selected identity
  receipts и `http-smoke.json`. Failure/recovery-failure не допускаются.
- Release `qualification.json`, выбранные config и compose с hashes из deployed.
- Exact production tools directory с `production-tools-manifest.json`, чей hash
  указан в deployed, и всеми файлами manifest.
- Actual remote deployment/tools directory paths.

Генератор проверяет все эти связи, source/ELF/default-PW2 policy, четыре owners,
original weights/INT8/HC194/reserves, обе одинаковые native identity receipts,
authenticated HTTP smoke и explicit I15 rollback. Путь release берётся из
deployed и проверенных identities; immutable qualification не имеет отдельного
поля `release`, что учтено в ABI review.

До появления этих данных допустима только source-проверка:

```sh
python3 -B /home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203/prepare_t1_pw2_postpromotion_lease_v2.py --check-source-only
```

После actual cutover root вызывает preparer с параметрами:

```text
--deployment-directory NC_COLLECTED_DEPLOYMENT_DIRECTORY
--deployed-sha256 ACTUAL_DEPLOYED_SHA256
--qualification NC_COPY_OF_RELEASE_QUALIFICATION_JSON
--config NC_COPY_OF_SELECTED_CONFIG_JSON
--compose NC_COPY_OF_SELECTED_COMPOSE_YAML
--tools-directory NC_PINNED_PRODUCTION_TOOLS_DIRECTORY
--remote-deployment-directory ACTUAL_AMUDE_DEPLOYMENT_RECEIPT_DIRECTORY
--remote-tools-directory ACTUAL_AMUDE_PRODUCTION_TOOLS_DIRECTORY
--out /home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203/t1-selected-pw2-lease-ACTUAL_VERSION
```

Выходной kit содержит только четыре исполняемых/contract файла:
`lease.sh`, `t1_lease_runtime.py`, `t1-lease-pins.json`,
`lease-template.sha256`, плюс kit manifest/archive/input receipt.
Receipt содержит `name`, `sha256`, `bytes`, `manifest_sha256`.
Самостоятельно kit не является экспериментом: runtime требует полноценный
frozen experiment manifest, который привязывает эти четыре файла и driver.

## Интеграция HC ABBA / cache ABBA

Создать новые версии прежних пакетов, перенести kit и пересобрать их manifests,
archives и input receipts. Старые frozen v1 сохраняются. Runtime math, tasks,
inputs, sampling, budgets, candidate/build/library pins и placement policies
не меняются из-за смены selected production.

В `t1-hc-short-pw2-abba-v1/driver.py:65` и
`t1-profile-transplant-native-v1/driver.py:73` есть metadata
`inherited_I15_recovery_owned_by_lease=True`. В новой версии её следует честно
заменить на pinned selected-T1 recovery metadata. `runtime.py` обоих пакетов
использует I15 ELF/profile как **immutable build/asset donor**, а не live
selection: эти pins менять не следует. Generic `launch_t1_packet.py` и
`collect_t1_packet.py` не зашивают restored ELF; они могут сохранить прежний
transport. Отдельные experiment analyzers, ожидающие de30 в restored status,
нуждаются в versioned selected-T1 expectation.

Root должен проверить actual amude `stratactl` SHA/regular-file identity
перед первым kit launch. Изменённый operator source потребует нового source
review; draft не ослабляет этот pin автоматически. Busy pre-admission остаётся
отказом: используйте новую experiment version/retry согласно прежнему protocol,
не переписывайте frozen packet. Частичный STOP до driver может не создать
`last-run`; диагностический `lease-locked-run.json` сохраняет созданный lab path.

## Host receipts и пределы проверки

`host-source-review.json` подтверждает shell syntax без shell execution,
original/baseline/generated source hashes, неизменный inference transport suffix,
ABI к actual release preparer/promoter и шесть in-memory сценариев STOP.
Симуляции не являются аппаратным recovery test. Ни dummy deployed receipt,
ни guessed commit/qualification/config/compose hashes не создавались.

Actual state/root qualification уже появились отдельно: state root analysis
`8f54e451e1ffb60fa5a605e6d7ccc09931a3c17c42e1e51eb6e202e27d7639b0`,
root proof `1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2`.
Они сами по себе не доказывают cutover. Генератор всё равно требует фактический
`QUALIFIED_STOCK_T1_SELECTED` и selected identity/smoke receipts.

## Versioned operator amendment

V1 остаётся неизменным и отвергает actual operator SHA. В V2 изменены только
source locator/pin operator и добавлен обязательный source-review pin.
Runtime hooks byte-identical v1. Actual01b0 отличается от NCd90 только
удалением --loop-adapter из specification(validate=True).path_flags;
для stock T1, где adapter запрещён, проверяемые пути идентичны.
Все STOP/start/idle/lock функции и PROBE/SMOKE/HTTP_CONNECTIONS совпали.
Source review: A/t1-selected-operator-source-v1/independent-review.json, SHA
e77016e3bcaaffbea7fc8fae0d4b593ff3d7607698eea39ce3c0948bb5269876.
Это source review и amendment draft; actual deployed bindings всё ещё обязательны.
