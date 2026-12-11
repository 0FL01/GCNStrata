#!/usr/bin/env python3
"""Record actual first T1 production; retain complete user scope and historical body."""
from pathlib import Path
import hashlib,json
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204');A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');D=A/'t1-pw2-release-preparation-v1'
p=G/'docs/goals/2026-12-03-ud-loopfast-t2.md';old=p.read_text();before=hashlib.sha256(p.read_bytes()).hexdigest()
assert before=='7d7f804e9df997a5edfa92f1ff95437d63aad1a950ba4d32dcb9132bebff6435'
dep=json.loads((D/'actual-deployment/deployed.json').read_text());root=json.loads((D/'actual-deployment-readback.json').read_text())
assert dep['status']=='QUALIFIED_STOCK_T1_SELECTED'and root['status']=='ROOT_SELECTED_STOCK_T1_ACTUAL_DEPLOYMENT_REPLAY_PASS'
assert root['deployed_sha256']=='2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133'
assert dep['commit']=='9b506394674ac6165c06005c78295221365a50fa'
backup=A/'t1-goal-before-production-r1-v1.md';assert not backup.exists();backup.write_text(old)
start=old.index('## Живое состояние');end=old.index('Ниже — накопленный журнал промежуточных baselines.')
priority=old[old.index('**ПРИОРИТЕТ ПОЛЬЗОВАТЕЛЯ'):old.index('\n\n**Активная работа:**')]
head='''## Живое состояние — stock T1 R1 выбран в production; R&D продолжается

**Qualified production: stock T1 R1, main/runtime `9b506394674ac6165c06005c78295221365a50fa`, ELF `404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb`.** Actual cutover и повторная root live verification завершились: deploy0/job0, immutable engine/server/frontend mounts, exact native args/control env, healthy/idle, authenticated HTTP/alias и unauthenticated401. Ordinary48layers/4owners, no LOOP adapter, nativeMTPW2, PW2/spec6, default CPU grouping, role views1, original UD3.1/HC194BF16/INT8KV resident32768, configured393216/working256K, split10/23/36, static15944slots, ownedPP4096/pipe0, reserves1600/2300. T2 PARKED; его code/assets/receipts сохранены.

**Выбранный release:** `/home/radneon/strata/releases/gfx906-ud31-stock-t1-pw2-r1-9b506394-20261205`. Qualification `b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554`; config `b6bc36d5f70912ae91f8358512993d772193fb69316f300f15b295fc568afafc`; selected compose `3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763`; actual deployed receipt `2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133`. T2 snapshots не импортированы. Coupled sampled PW2 выключен; поддерживаемые sampled requests могут использовать прежний serial native-MTP fallback. Часы, напряжение, настройки системы и резервы не менялись.

**Фактические измерения:** начальный stock I15/serial control cold4K377.02/16K821.27/64K1142.48/128K1201.07/256K1194.83PP; C04cap51237.22TG/C01cap25640.13TG. Role views в matched serial ABBA дали56.31/56.44TG; текущий defaultPW2 clean C04cap51285.075TG, append97cap12882.062TG. LongPP остаётся около1194tok/s: role views не дали PP gain. Same-policy defaultPW2 heldout tests-pass344.061582→263.500614s(−23.414694%), identical10119tokens/19turns/23tools/finalfiles. Это одна fresh pair, не CI. Текущая original3-task routing suite2/3; runconfig достиг turn_limit12. Inherited stock logit-bias semantic defects сохранены. Нет заявления об all-task correctness или превосходстве AgentOps над I15T2.

**Квалификация и следующий опыт:** actual defaultPW2 roleOFF/ON46requests/176owner-state observations,135forced rollback witnesses/arm, STOP decode+PP/reset/live remount/boundaries/64K/256K PASS; пять raw physical differences сохранены с exact committed/canonical completion. Canonical published5244-file tree и все9static archives проверены; ELF byte-identical isolated qualifiedv4. Первый builder observer ошибочно ожидал4архива вместо9, exit1 сохранён; versionedv2 exact9inventory PASS. Следующие GPU пакеты используют versioned recovery на выбранный T1. Ближайшие опыты: clean HCshort OFF/ON/ON/OFF и old/new T1expertprofile ABBA, затем KNOWN_PP4 и sustained medium/long256/512decode. Новые HC/placement/pipe/memory policy ещё не включены в production.

**Explicit rollback:** I15 T2 `ef72eed8cf764cc9f1d6b836504dfc3d4ec60c8a`, ELF `de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a`, сохранённый compose `/home/radneon/strata/compose.yaml.before-stock-t1-9b506394-deploy-stock-t1-9b506394-v1` (SHA28728f21aaf03a5377c08f5c79ce13670af15a762417b00a678e104da31bdec0). Старые I15 experiment leases после этой выкладки не запускать; автоматическое recovery новых экспериментов должно возвращать T1 R1. User prompt и начальные незакоммиченные goal/diff сохранены; исторический журнал ниже не является текущим selected state.

'''+priority+'\n\n'
new=old[:start]+head+old[end:]
new+='''

## T1 production R1 — canonical main build and authenticated cutover (2026-12-05)

Runtime main9b506394674ac6165c06005c78295221365a50fa, tree32cbe1fec360a02a3d009ede407ccf14657a0e75.
Only runtime source delta remains generate.cpp5ae295aa; all nine static archives are
byte-identical to I15 and isolatedv4; target ELF404b3d41 is the qualified candidate.
Canonical source archiveeee70e36/source manifestb9ee3fd8 covers5244files and148paths
changed from I15, including curated evidence. No worktree bytes were used.

The first CPU build linked the correct ELF but its observer rejected nine actual
archives because it assumed a four-archive set. Original exit1, full log, source
parity and unchanged production identity remain in canonical-9b506394674a/failed-build-v1;
root report844947d8. Versioned observerv2 pins exact names/hashes for all9current,
I15 and isolatedv4 archives, retaining original four-library receipt ABI. Independent
source review77680d51. Fresh v2build26.908152s PASS, noGPU/network/production change;
build receipt83dd10f849f6ea79dcd7100e2626a81876660163a92f042b09d299620efcfd29,
source receiptfc509d73dec93aa8384c822ddc4af90b3a5f212eabd0a7cceffc87a8ad1944b8,
source tree661234a84d7c48fe9cf24aaded30e65a253f8f046545fdb8cd212a82d1559426.

Immutable release preparation retained exact original weights/tokenizer/HC/MTP,
old15944-slot profile and reserves; copied canonical engine/server/frontend.
Root qualification bundle1ea0ea73 pins all original hardware gates and explicitly
retains old observer/accounting FAILs and inherited stock-model limitations.
Production tools manifest4ddca5fd; release qualificationb54a35d8, configb6bc36d5,
compose3ca29cf1. Actual amude stratactl01b0dced differs from NCopsd90a216f only
by omitting --loop-adapter path validation; stockT1 rejects that argument, and
idle/STOP/start/locking/probe/smoke source is unchanged. Reviewe77016e3 preserved.

Cutover R/deploy-stock-t1-9b506394-v1: deploy0/job0. Actual native process, readonly
Python/ELF mounts, exact policy, slots4271/4026/4098/3549, logical48/owners4/MTPW2,
healthy/authenticated/idle and401PASS. Sampled alias response19tokens/stop;
reasoning budget32/max128 produced visible content and length128. Anthropic quoted
tool-markup count69 vs legacy66 as expected. Before/after-smoke and extra rootlive
identity all SHA9b19bb334badfa36e3f20a2d2eb2d4901ac423d4030c3461eee6cdfaf0cdf348;
HTTP smoke3940e06f4c117dded7f1468d675df0deec06b6b9b72682524047a8cda3ee43dd.
Deployed2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133.

No T2 conversation snapshot import, no system/clocks/voltage/reserve changes.
Explicit I15 rollback compose is retained; new experiment leases bind actual T1
deployment/config/compose/tools and must recover T1. R&D remains active: HCshort,
new T1 routing placement, known-row pipeline, real sustained medium/long contexts,
then the next measured critical-path hypothesis. First deployment does not close
the goal and does not claim that 2000PP/100TG or T2 AgentOps quality was reached.
All operational receipts and reproducer sources: A/t1-pw2-release-preparation-v1.
'''
assert(A/'t1-user-request-20261205.md').read_text()in new
p.write_text(new)
index=G/'docs/goals/README.md';s=index.read_text();rows=s.splitlines(True);hits=[i for i,l in enumerate(rows)if '[UD Dynamic 3.1 stock T1 / I15 transplant]'in l];assert len(hits)==1
rows[hits[0]]='| [UD Dynamic 3.1 stock T1 / I15 transplant](2026-12-03-ud-loopfast-t2.md) | active — stock T1 R1 deployed; T2 parked | Qualified production9b506394/ELF404b3d41; role views + ordinaryPW2,85.08nativeTG, longPP~1194. Matched heldout tests-pass−23.41%, committed-state/rollback/STOP/remount/256K/authHTTP PASS. Stock quality limits retained; HC/newplacement/KNOWN_PP4 R&D continues. Explicit rollbackI15. |\n'
index.write_text(''.join(rows))
ledger=G/'docs/goals/ledger.md';ledger.write_text(ledger.read_text()+'''

### 2026-12-05 — Stock UD3.1 T1 R1 selected; continue R&D

- **Production:** main/runtime9b506394, ELF404b3d41;48layers/4owners, PW2/spec6/MTPW2,
  role views1, defaultCPU, ownedPP4096/pipe0/static15944slots and original reserves.
- **Build:** exact published5244-file tree and ELF; all9I15 libraries byte-identical.
  Initial inventory observer4vs9 FAIL preserved; independently reviewed v2 PASS.
- **Selected proof:** deploy0, actual native/Python identity/authHTTP/aliases/401,
  sampled19tokens and reasoning-budget content/count-policy smoke PASS. NoT2snapshot import.
- **Identity:** qualificationb54a35d8/configb6bc36d5/compose3ca29cf1/deployed2292131d.
- **Limits:** PP~1194, clean greedy C04cap51285.08TG; same-policy heldout−23.41%
  with identical application history. Stock model defects/routing2of3 remain;
  no all-task-perfect/T2-productivity/sustained256Kdecode claim.
- **Next:** versioned T1recovery leases; HCshort and T1placement ABBA, KNOWN_PP4,
  sustained medium/long output and next critical-path hypothesis. Goal remains active.
- **Rollback:** explicit preserved I15T2 compose; automatic experimental recovery
  now targets qualified T1 R1. Complete operational proof in A/t1-pw2-release-preparation-v1.
''')
receipt=dict(status='GOAL_LIVE_HEAD_UPDATED_TO_ACTUAL_T1_PRODUCTION_R1',before_sha256=before,after_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),deployed_sha256=root['deployed_sha256'],runtime_commit=dep['commit'],user_prompt_exact_preserved=True)
(A/'t1-goal-production-r1-update.json').open('x').write(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
