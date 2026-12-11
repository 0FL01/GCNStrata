#!/usr/bin/env python3
"""Root live-goal update after actual HC R2 promotion; preserve the complete historical body."""
from pathlib import Path
import hashlib,json,os
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
p=G/'docs/goals/2026-12-03-ud-loopfast-t2.md'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(p)=='9a18f6338d458e639a1e57c60e1e9f8c7533eb3358bd9b6e1299c43a37e414c5'
assert sha(A/'t1-hc-release-preparation-v1/actual-deployment-readback.json')=='a9ab618e36a93bda33e31261cf44392c15b1722d434576eb95536b7a93995d90'
dep=json.loads((A/'t1-hc-release-preparation-v1/actual-deployment/deployed.json').read_text())
assert dep['status']=='QUALIFIED_STOCK_T1_HC_SELECTED'and dep['actual_ELF']=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
assert sha(A/'t1-longcontext-baseline-matrix-v1-root-analysis.json')=='5810124bd613c9379cf7d46af1c4073ca878b17d06f707968a274f0587b14ce6'
assert sha(A/'t1-selected-hc-lease-r2-v1-root-review.json')=='9ad0a7cdf290e8d96f2d33c2429bf0f3ef8551907b98b7fbb3af8035379d6101'
old=p.read_text();marker='**ПРИОРИТЕТ ПОЛЬЗОВАТЕЛЯ — НОВЫЙ АКТИВНЫЙ SCOPE'
assert old.count(marker)==1
head,body=old.split(marker,1);body=marker+body
new_head="""# GCNStrata — UD Dynamic 3.1 stock T1 / gfx906 (I15 donor; исторический LOOP T2 R&D)

## Живое состояние — stock T1 HC R2 выбран в production; R&D продолжается

**Qualified production: stock T1 HC R2, main/runtime `982eaa89ca79150e99f795ac1055e745a0afe242`, ELF `322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188`.** Canonical build, cutover и независимый повторный live readback завершились: build0/deploy0/job0, immutable engine/server/frontend mounts, exact native args/control env, healthy/idle, authenticated HTTP/alias и unauthenticated401. Ordinary48layers/4owners, no LOOP adapter, nativeMTPW2, PW2/spec6, default CPU grouping, role views1, original UD3.1/HC194BF16/INT8KV resident32768, configured393216/working256K, split10/23/36, static15944slots [4271,4026,4098,3549], ownedPP4096/pipe0, reserves1600/2300. T2 PARKED; code/assets/receipts сохранены.

**Выбранный release:** `/home/radneon/strata/releases/gfx906-ud31-stock-t1-hc-r2-982eaa89-20261206`. Qualification `f193551f577db73bae5398ba8005475fa78125a9a3c5023b02b89f4f1e07e77e`; config `c9a0c9e5c410bad89f93e3a2e0a7ee51ca6a23a68ea5bc6d318a93e1f908749f`; selected compose `aa2f7e97e2b9b24dd4da07690b3cb696da9c3f6dd93bea164c210f13e216ae3b`; actual deployed receipt `91b99160738ea67b19c350dd47c896688df04149a6f9dfd3b04b9964dd8168b0`. R1→R2 меняет только три флага HC short/direct/T1 admission на1; feature defaultOFF. MTP_STAGE0=0, KNOWN_PP4=0, старый profile сохранён. T2 snapshots не импортированы. Coupled sampled PW2 выключен; поддерживаемые sampled requests могут использовать прежний serial native-MTP fallback. Часы, напряжение, настройки системы и резервы не менялись.

**Фактические измерения:** начальный stock I15/serial control cold4K377.02/16K821.27/64K1142.48/128K1201.07/256K1194.83PP; C04cap51237.22TG/C01cap25640.13TG. Role views в matched serial ABBA дали56.31/56.44TG; qualified defaultPW2 clean C04cap51285.075TG, append97cap12882.062TG. Завершённый чистый R1 cold matrix даёт4K377.07–378.42/16K821.12–821.46/64K1143.02–1143.71/128K1199.04–1199.57/256K1121.81–1193.85PP. Все десять measured requests завершились natural EOS раньше caps256/512 (69–103tokens), поэтому это не sustained256/512 decode. TG этих коротких ответов:4K70.56–71.10/16K74.84–76.11/64K76.21–77.52/128K72.66–73.96/256K65.65–66.50. Разброс256K PP сохраняется полностью; причина замедления второго прохода на6.42% пока не установлена.

**Подтверждённый HC профит и пределы:** serial shadow1,044,096 FP32 words exact; matched default-PW2 state69requests/264owner observations, v4→v5OFF и HC OFF→ON exact. Clean ABBA shortPP C04−3.31%/C01−3.96%, без доказанного выигрыша longPP/decode; исходный strict FAIL20async cache-counter differences сохранён. Frozen HTTP HC OFF/ON имеет одинаковые10119tokens/19turns/23tools и full native IDs/MTP/prefix/PP; tests-pass264.633899→261.640317s(−1.1312%, одна пара). Те же semantic probes: logit21/29, SAVE16/16. Root proof7605748f reverified1679raw files; canonical5533source files/all9libraries/N4/actualELF byte parity. R2 включает inherited R1 state/MTP/STOP/drain/reset/remount/256K и fresh HC gates. Нет заявления об all-task correctness или превосходстве AgentOps над I15T2.

**Отклонённые и pending ветки:** новый T1 placement улучшал native TG, но SAVE достиг turn_limit12; full-suite tests-pass отсутствует. Logit28/29 probes улучшил восемь случаев и потерял один reverse-order case. Original combined HTTP job1/lease1 сохранён; budgets/goldens не менялись. KNOWN_PP4v3 даёт actual append32 PP1534.85→1252.15ms и wall2469.65→2185.66ms в обеих парах при full logical parity; partial-STOP/state/256K/AgentOps pending, production KNOWN0. Original3-task routing suite2/3: runconfig достиг turn_limit12. Inherited logit-bias semantic defects сохранены.

**Профиль и следующий опыт:** actual AgentOps15635IDs/cap512: clean644.13PP/69.79TG, MTP216/295,24.79ms/window. Traced decode+12.94%;615unmatched launch APIs только в PP означают partial PP coverage. Перекрывающиеся GEMM/MMQ/QSA/DMA интервалы не складываются в потенциальную экономию. Подготовлен complementary C04 coding context64/128/256K×cap256/512 на selectedR2. Draftv1 остановлен на NC: ckpt0 не запрещает автоматический root checkpoint, first turn был слишком длинным. Новыйv2 выделяет intro134–136tokens<2048 и сохраняет исходные241C04 task IDs; полный CPU renderer replay PASS, GPU admission ещё pending. Следующая компонентная гипотеза: уже существующий MTP_STAGE0 после узкой source/lifetime проверки может разгрузить owner3; исходный guard не снимается вслепую. Дополнительные GPU3→0 transfers и сдвиг resident placement требуют отдельных measured PP/TG/E2E и quality gates.

**Recovery и rollback:** новые GPU эксперименты используют только frozen selected-R2 lease kit `t1-selected-hc-lease-r2-v1`, manifest `b64617dc25d1420e6312501527c8c57f600d089af379b355e13eeca50ad55430`, pins `2c0afd7213dc70db69b2b4be49685f399d707359474bf8f34d85b72b6d26d7c0`. Автоматическое recovery возвращает R2; старые R1/I15 leases не запускать. Immediate explicit rollback: R1 `9b506394674ac6165c06005c78295221365a50fa`/ELF404b3d41, compose `/home/radneon/strata/compose.yaml.before-stock-t1-982eaa89-deploy-stock-t1-hc-982eaa89-v1` (SHA3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763). Historical explicit I15T2: `ef72eed8cf764cc9f1d6b836504dfc3d4ec60c8a`/ELFde30a73d, compose `/home/radneon/strata/compose.yaml.before-stock-t1-9b506394-deploy-stock-t1-9b506394-v1` (SHA28728f21aaf03a5377c08f5c79ce13670af15a762417b00a678e104da31bdec0). Обе rollback точки заново rehashed. User prompt и начальные незакоммиченные goal/diff сохранены; весь исторический журнал ниже сохраняется.

"""
checkpoint="""

# Checkpoint — HC R2 selected; completed R1 cold matrix; continued long coding R&D

Canonical runtime982eaa89ca79150e99f795ac1055e745a0afe242/treea87a1155f6edef54111c5cbc2fea4d31647a6af1 was pushed to main.
Actual canonical build30.196324839s, ELF322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188, all9libraries and N4 identical to qualified isolatedv5.
Build receipt3b6c79ff2bc5e8265057d31482ac4866d567c9ef85b6f650c143cea41f6fcb51; source receipt0083b977763d22dc7015c56da8022735c0f2edab7945225c5a84ba79f6e73c29; canonical manifest35db72ba8ec85250b42a92c4a9f92564b471a1867ee145834e77917f08cc214d covers5533 files.
Root actual build readback7aeb176ee1581a70e7c05943357cde64dd59019a335b5c5d24d9098a5f38f925.
Actual deployment-readbacka9ab618e36a93bda33e31261cf44392c15b1722d434576eb95536b7a93995d90 independently checked selected mounts/args/env/binary/auth/status and both rollback chains. The immutable preparation receipts retain their original NOT_SELECTED statuses; the later deployed/live receipts establish selection.

Completed R1 matrix raw archivea9abf007886fb42fdbc5e45f0fa4c0dd20642af3aa2d7a055c5f9f952fa56dba,4,784,674B/300files, root analysis5810124bd613c9379cf7d46af1c4073ca878b17d06f707968a274f0587b14ce6.
12native/10measured/naturalQUIT0/job0/lease0, R1 recovery was confirmed before subsequent R2 promotion.
All full prompts/wire/native IDs/DONE/MTP/timestamps/resources/build/runtime independently replayed.
Boundary min free3191.3203125/3012.65625/3023.44140625/2943.78515625MiB are boundary observations, not peak memory.
All measured outputs stopped naturally at69–103tokens: cap256/512 is not evidence of sustained output. Retain the full256K PP range1121.81–1193.85; second PP time+6.42176975%, most slowdown in the latter chunks, no established cause.

C04 draftv1 source blocker was found before hardware use: generate.cpp root checkpoint still activates with ckpt0 when first turn>=2048. Blocked addendumb5c123f1b82dd34a3976deb353a35a3aa784faead36c7d0f23e8416e8ee50d6c.
Repairedv2 full source rendering rootaa027171a24b0ef6aada465adb9eb58ae382a0944cb297591247f2767585dce1 preserves original241token C04 task suffix and separates an intro134/135/136/136tokens at4/64/128/256K. No token slicing, repetitive filler, fake tool output or EOS suppression.
Its planned six measured64/128/256K ×256/512 requests remain diagnostic native coding outputs, not AgentOps tests-pass.

New R2 lease root review9ad0a7cdf290e8d96f2d33c2429bf0f3ef8551907b98b7fbb3af8035379d6101 binds actual deployed91b99160/qualificationf193551f/configc9a0c9e5/composeaa2f7e97/operator01b0dced.
Both automatic I15 and automatic previous-baseline fallback are false. Selection changes require a new explicit packet.
The next source audit evaluates existing MTP-on-GPU0 locality/lifetimes and memory accounting against actual last-owner load. No MTP candidate has yet been admitted or measured at this checkpoint.
"""
backup=A/'t1-hc-selected-r2-live-goal-before.md';assert not backup.exists();backup.write_bytes(p.read_bytes())
new=new_head+body+checkpoint
assert new[new.index(marker):new.index(marker)+len(body)]==body
tmp=p.with_name(p.name+'.r2.tmp');assert not tmp.exists();tmp.write_text(new);os.replace(tmp,p)
receipt=dict(status='ROOT_LIVE_GOAL_R2_SELECTED_UPDATED',before_sha256=sha(backup),after_sha256=sha(p),historical_body_bytes_preserved=True,
 selected_commit=dep['commit'],selected_ELF=dep['actual_ELF'],deployed_sha256=sha(A/'t1-hc-release-preparation-v1/actual-deployment/deployed.json'))
out=A/'t1-hc-selected-r2-live-goal-update.json';assert not out.exists();out.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))

