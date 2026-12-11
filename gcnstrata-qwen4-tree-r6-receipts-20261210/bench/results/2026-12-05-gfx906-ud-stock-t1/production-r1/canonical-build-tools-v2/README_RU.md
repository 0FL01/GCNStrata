# Canonical stock T1 v4 / PW2 preparation

Это новый versioned draft. Он не меняет прежний v3 draft и не является
аппаратным proof. Подготовка выполняется только на NC. Запуск build/deploy
остаётся отдельным действием root после независимого чтения actual receipts.

Runtime: isolated v4 ELF404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb;
src/program/generate.cpp5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934.
Четыре static libraries и весь device code byte-identical I15.
PW2/spec6/max-t2, CPU default2 без override, role-view1, old static profile,
ownedPP4096/pipe0, INT8resident32768, configured393216/working262144,
split10/23/36, reserves1600/2300. HC/new placement/HTTP budget prototype отсутствуют.
Greedy penalty PW2 включён; coupled sampled PW2 остаётся выключенным.

Источник canonical bytes — опубликованный main Git commit; локальные dirty
goal changes не включаются неявно. Полный canonical archive включает curated
receipts; source.diff ограничен256MiB вместо старых32MiB: уже committed
checkpoint создаёт61,158,943B binary diff. Другие flat members ограничены32MiB.
SHA, exact file set, modes, complete tree and no deletion gates сохранены.
Build CPU-only, pinned image/configure, old exclusive lock/identity before-after.

Proof status: STOCK_T1_PW2_RUNTIME_BASELINE_ROOT_VERIFIED. Это квалификация
ordinary T1 runtime и exact host optimization при одинаковой PW2 numerical policy.
Новый default-PW2 OFF/ON state/rollback/STOP/remount/256K gate обязателен.
Stable-feedback heldout требует unchanged frozen tests/budgets, tests-pass обеих
задач у обоих arms и identical actual model history/final source. Сохраняются
строгие historical FAIL и отдельно воспроизведённые stock-model defects.
Proof не заявляет perfect model correctness или all-AgentOps-pass: routing
runconfig turn_limit12 и tuple-key semantic defects явно входят в limitations.
Старый v3 perfect-heldout draft не переписывается и не объявляется прошедшим.

prepare_release validates every pinned gate and expected historical exit.
It rechecks real source/binary/assets and creates an immutable, unselected release.
Promotion retains idle/exclusive lease, STOP/drain, authenticated health401,
actual ELF+Python readonly mounts, fresh process and empty memory snapshots,
HTTP sampled/reasoning/parser smoke and automatic exact I15 recovery.
Disk session import is absent and explicit restore/slot-save configuration rejected.
No credentials are included in evidence. No clocks/system/reserve change.

Before qualification run only prepare_source_t1_v4.py --check-inputs.
After published main and completed root proof, prepare --commit FULLSHA,
stage pinned packets, perform canonical CPU build and review actual byte identity.
Only then prepare_release and promote. Existing I15 experiment leases MUST be
versioned for the new qualified T1 recovery after selection changes.
