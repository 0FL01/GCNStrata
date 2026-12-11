#!/usr/bin/env python3
"""Append preserved fixture failure and reviewed next state gate; runtime unchanged."""
from pathlib import Path
import hashlib,json,re,shutil,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
K=G/'bench/results/2026-12-05-gfx906-ud-stock-t1';O=K/'rd-after-r1';goal=G/'docs/goals/2026-12-03-ud-loopfast-t2.md'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert sha(K/'MANIFEST.json')=='e06b498e36fb20472ee1622b0d8805d44d49958fe5d64b817d37915f42254259'
assert sha(goal)=='2345de3a2bcc2a9d5c7838a87579b247d714786366118bc20f96a6fc4bebccaa'
for n,v in read(K/'MANIFEST.json')['files'].items():assert sha(K/n)==v['sha256']
copies=[]
for name,folder,suffixes in(
 ('t1-known-pp4-native-abba-v2','known-preserved-failure',('-input.tar.gz','-input-receipt.json','-receipts.tar.gz','-archive-receipt.json','-root-failure-analysis.json','-root-review.json')),
 ('t1-hc-short-default-pw2-state-v2','hc-state-preparation',('-input.tar.gz','-input-receipt.json','-root-review.json','-independent-review.json'))):
 for suffix in suffixes:copies.append((A/(name+suffix),O/folder/(name+suffix)))
for n in('t1-known-pp4-native-abba-v1-mode-blocker.json','t1-hc-short-default-pw2-state-v1-independent-review.json'):
 copies.append((A/n,O/'preserved-prelaunch-blockers'/n))
for n in('checkpoint_t1_hc_profile_screens_v1.py','checkpoint_t1_known_failure_hc_state_v1.py',
 'analyze_t1_known_pp4_control_failure_root_v2.py','review_t1_known_pp4_native_abba_root_v1.py',
 'review_t1_known_pp4_native_abba_root_v2.py','prepare_t1_hc_short_default_pw2_state_v1.py',
 'prepare_t1_hc_short_default_pw2_state_v2.py','review_t1_hc_short_default_pw2_state_root_v2.py',
 'review_t1_hc_short_default_pw2_state_v1_independent.py','review_t1_hc_short_default_pw2_state_v2_independent.py'):
 copies.append((A/n,O/'replay'/n))
rx=[re.compile(x)for x in(rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----',rb'\bBearer\s+[A-Za-z0-9._~+/\-]{24,}',rb'\bsk-[A-Za-z0-9_\-]{28,}',rb'\bgithub_pat_[A-Za-z0-9_]{40,}')]
for src,dst in copies:
 assert src.is_file()and not src.is_symlink()and not dst.exists()and src.stat().st_size<20000000
 if src.name.endswith('.tar.gz'):
  with tarfile.open(src,'r:gz')as t:
   for f in t:
    assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts
    assert Path(f.name).name not in('.env','id_rsa','id_ed25519','strata')
    assert not any(r.search(t.extractfile(f).read())for r in rx),(src,f.name)
 else:assert not any(r.search(src.read_bytes())for r in rx),src
 dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);assert sha(dst)==sha(src)
doc=O/'README.md';text=doc.read_text()
text=text.replace('flag-only screen is active; its first prepared packet was blocked before GPU by a',
 'flag-only version2 stopped in its first OFF control before candidate execution; its first prepared packet was blocked before GPU by a')
text+="""

## Preserved KNOWN_PP4 version2 control failure

The native engine completed8requests; the observer wrote7request summaries before
requiring read97 on the last request. Actual protocol resumes6839/read5 from a
deeper parked checkpoint, despite the immediately preceding6747-token prime.
Native source selects a deeper compatible parked checkpoint over current live
resume; actual logs show park6747 followed by restore6839. Earlier append32
correctly used6812/read32, chunk0, streamed0. Candidate ON never ran. This is a
fixture oracle failure, not evidence about KNOWN_PP4 performance or correctness.
Original job1/lease1, wire/driver failures and full raw retained; actualT1 recovery
passed. Archive8f1e6e02/1,317,300bytes/113files; root919b8212.
Next version isolates positive32 and negative97 in fresh processes with unchanged
native cache policy, original prompt IDs and output budgets.

## HC default-PW2 state gate now running

Version1 was blocked before GPU: it incorrectly expected ckpt0 short shapes240/404
inside the unchanged checkpointed state schedule. Actual qualified request cuts
are234+6 for C04 and398+6 for append405. Root/source/independent replay derives
short histogram184:3/234:7/240:1/398:1. Version2 changes only that observer/schema
metadata and uses the same pinned tokenizer bytes from packet source-v5/tools,
closing an inherited unpinned import. Original state fields, including dead,
logical oracle,23request schedule, stop thresholds and semantic goldens are exact.
B0 selectedv4/HC0, C0v5/HC0 and N1v5/HC1 all use roleON/defaultCPU/PW2.
Input5f051591/manifesta82c4b9a; root62a7537a/independent7f7de8a5. This is a
prelaunch checkpoint, not a completed state/256K/AgentOps qualification.
"""
doc.write_text(text)
text=goal.read_text()
old='KNOWN_PP4version2 flag-only screen активен; дальшеHC matchedPW2 state/AgentOps, placement E2E и sustained medium/long256/512decode.'
new='KNOWN_PP4v2 остановлен на OFFfixture: expectedread97, actualparked6839/read5; ON не запускался, originalFAIL сохранён, T1 восстановлен. HC matchedPW2 statev2 запущен (B0v4/C0v5OFF/N1v5ON,23requests/arm); далее frozenAgentOps, placement E2E, KNOWNv3 с отдельными fresh suites и sustained medium/long256/512decode.'
assert text.count(old)==1;text=text.replace(old,new)
old='hardware screen active. Трудоёмкость дальнейшихP1/P2/P3 гипотез не закрывает цель.'
new='hardwarev2 затем остановился на первомOFFcontrol из-за fixtureoracle; описание ниже. Трудоёмкость дальнейшихP1/P2/P3 гипотез не закрывает цель.'
assert text.count(old)==1;text=text.replace(old,new)
text+="""

### T1 R1 — сохранённый KNOWN control FAIL и HC statev2

KNOWNv2run022159: native8DONE, observer7rows, candidateONнебылзапущен.
Последнийrequest былнеread97: normalconversationcache выбрал6839checkpoint вместо
current6747live. Actualread5/chunk0/streamed0; sourcegenerate14612–14635 выбирает
более глубокий совместимыйparkedstate. Runtimeнеисправляемрадиbenchmark.
Следующаяfixtureизолируетpositiveappend32 иnegativeappend97 вfreshprocesses,
с темижеactualAgentOpsIDs/бюджетами/cachepolicy. Originaljob1/lease1 иfullraw
8f1e6e0225dee78027680b43c1ba8ca6dcb62840f18fd9ef8c305a8a69a235b4/1317300B113files
сохранены; root919b8212. SelectedT1R1 restoredactual404b/authidle/401.

HCstatev1blockedbeforeGPU: checkpointedC04 фактически234+6, append405398+6,
а неckpt0sizes240/404. Независимыйreviewf8b49039 иrootactualsource/raw
подтвердилиshortT184/234/240/398; guardsпринимаютunpaddedT1..512.
HCstatev2сохраняет23requests/arm/semanticgoldens/budgets/statecompare,
исправляеттолькоobserver/metadata иimportтогожеff86tokenizer изfrozenpacket.
COMMITTEDdead остаётсяexact. Input5f05159196d88de02c7ee35fe0d2ec35c5f59c0544b6fd58c0f62d27059c0392,
906298B64payloads, manifesta82c4b9a47f6fe765bf31a046913bf1bf51f7e2c6121738ad998889503f95fe9.
Root62a7537a иindependent7f7de8a5 source/hostPASS; hardwarelaunchedPID2016878.
Триfresharmsselectedv4B0/v5C0OFF/v5N1ON, всеroleON/defaultCPU/PW2,
forcednonterminalrollback/STOPdrainreset/liveprefix/remount64/256K. Результатpending.
"""
goal.write_text(text);assert (A/'t1-user-request-20261205.md').read_text()in text
files={str(p.relative_to(K)):dict(sha256=sha(p),bytes=p.stat().st_size)for p in sorted(K.rglob('*'))if p.is_file()and p.name!='MANIFEST.json'}
(K/'MANIFEST.json').write_text(json.dumps(dict(schema='t1-checkpoint-files-v1',files=files),indent=2)+'\n')
result=dict(status='T1_POST_R1_SCREENS_AND_FAILURE_CHECKPOINT_READY',files=len(files),bytes=sum(x['bytes']for x in files.values()),
 manifest_sha256=sha(K/'MANIFEST.json'),goal_sha256=sha(goal),new_files=len(copies),
 runtime_source_sha256=sha(G/'src/program/generate.cpp'),selected_runtime_commit='9b506394674ac6165c06005c78295221365a50fa',
 HC_state_pending=True,KNOWN_candidate_not_run=True)
p=A/'t1-post-r1-screens-ready-v1.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

