#!/usr/bin/env python3
"""Preserve completed R1 screens and update the live goal without changing runtime."""
from pathlib import Path
import hashlib,json,re,shutil,subprocess,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
K=G/'bench/results/2026-12-05-gfx906-ud-stock-t1';O=K/'rd-after-r1'
goal=G/'docs/goals/2026-12-03-ud-loopfast-t2.md'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert not subprocess.check_output(['git','-C',str(G),'status','--porcelain'],text=True).strip()
assert sha(goal)=='4af56e7881777bc76794448b29a8740347e856fea87b815038c385326fac664b'
assert sha(K/'MANIFEST.json')=='f8e2f42c10502f925c99b840a24d381aff736dd24186cec7690a50c410122828'
for n,v in read(K/'MANIFEST.json')['files'].items():assert sha(K/n)==v['sha256']
assert sha(G/'src/program/generate.cpp')=='5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934'
assert not O.exists()
hc=read(A/'t1-hc-short-pw2-abba-v2-root-analysis.json');profile=read(A/'t1-profile-transplant-native-v2-root-analysis.json')
assert sha(A/'t1-hc-short-pw2-abba-v2-root-analysis.json')=='cb6b509e506a28f8fd52b194825e0cba36e8a46f458b1a65c23df938ceaf9aae'
assert sha(A/'t1-profile-transplant-native-v2-root-analysis.json')=='465700dee9849758fb070394a93cd0803ce2e7d4bdd9e2814b5b736f8251d398'
assert hc['core_signatures_all_four_exact']and len(hc['original_strict_mismatches'])==20
assert profile['within_profile_repeat_exact']and not profile['AgentOps_qualified']
assert hc['actual_selected_T1_recovery']and profile['actual_selected_T1_recovery']
copies=[]
for name,folder in(('t1-hc-short-pw2-abba-v2','hc-short'),('t1-profile-transplant-native-v2','expert-profile')):
 for suffix in('-input.tar.gz','-input-receipt.json','-receipts.tar.gz','-archive-receipt.json','-root-analysis.json'):
  copies.append((A/(name+suffix),O/folder/(name+suffix)))
for n in('t1_hc_pw2_abba_root_analysis_policy_v1.json','t1-hc-short-pw2-abba-v2-independent-review.json'):
 copies.append((A/n,O/'hc-short'/n))
for n in('analyze_t1_hc_pw2_abba_root_v2.py','analyze_t1_profile_transplant_native_root_v2.py',
 'review_t1_hc_pw2_abba_v2_independent.py','launch_t1_packet.py','collect_t1_packet.py',
 'review_t1_selected_abba_transport_root_v2.py','prepare_t1_abba_selected_lease_v2.py'):
 copies.append((A/n,O/'replay'/n))
for n in('t1-hc-short-pw2-abba-v2-root-review.json','t1-profile-transplant-native-v2-root-review.json'):
 p=A/n
 if p.exists():copies.append((p,O/'prelaunch'/n))
rx=[re.compile(x)for x in(rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----',
 rb'\bBearer\s+[A-Za-z0-9._~+/\-]{24,}',rb'\bsk-[A-Za-z0-9_\-]{28,}',rb'\bgithub_pat_[A-Za-z0-9_]{40,}')]
for src,dst in copies:
 assert src.is_file()and not src.is_symlink()and src.stat().st_size<20000000
 if src.name.endswith('.tar.gz'):
  with tarfile.open(src,'r:gz')as t:
   for f in t:
    assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts
    assert Path(f.name).name not in('.env','id_rsa','id_ed25519','strata')
    data=t.extractfile(f).read();assert not any(r.search(data)for r in rx),('credential pattern',src.name,f.name)
 else:assert not any(r.search(src.read_bytes())for r in rx),src
 dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);assert sha(dst)==sha(src)
doc="""# Post-R1 native screens: HC short and routing placement

Selected production remains stock T1 runtime9b506394 / ELF404b3d41. Neither
candidate is enabled by this checkpoint. Both experiments used the new exclusive
lease bound to that actual T1 deployment; after each experiment actual selected
ELF/config/args/env, idle authenticated health and401 without authentication were
verified. I15 remains explicit rollback, not automatic experiment recovery.

## HC short, same-v5 OFF/ON/ON/OFF

All56requests completed with four natural QUIT exits. Actual ELF322c3e3c in all
arms, defaultCPU/roleON/PW2spec6W2/old15944slots/owned4K/pipe0. Only three HC
flags varied. The frozen original strict oracle returned job1/lease1 because20
cache_hits/cache_lookups values differed, including OFF/OFF controls. This FAIL
is preserved. The separately preregistered root oracle replays all native wire
records and finds identical input IDs, output IDs/text/finish, MTP acceptance,
prefix reuse, prompt cuts and streamed expert counts across all four processes.
Independent review confirms these observations. No hidden-state or AgentOps
qualification follows from output equality alone.

Each ON arm records768direct HC calls and864long fallback calls, actual
T96/140/184/240/404/511, four owners,12drained request preparations and zero
requested HC scratch. This is not a global memory-allocation claim.

Two paired repetitions, no confidence interval:
- C04cap512 PP1964.10→1899.05ms; paired−65.3/−64.8ms, approximately−3.31%.
- C01cap256 PP1705.50→1637.90ms; paired−67.0/−68.2ms, approximately−3.96%.
- Cached append97 PP2224.60→2161.60ms; paired−68.1/−57.9ms.
- Cached append405 PP3930.90→3889.75ms; paired−46.7/−35.6ms.
- Cold16K PP19978.10→19980.25ms; no long-prefill gain.
C04decode became7.9/23.2ms slower; C01decode−48.1/+15.9ms is mixed. No sustained
decode gain is attributed to HC. PP/TTFT/decode/wall and inclusive wait counters
remain separate. Full timings and boundary-only VRAM observations are in root JSON.

Raw archive8dbf2138 /1,018,492bytes/166files. Rootcb6b509e,
independent41dad6c3. Original strict failure.json and exits are included.

## Layer-preserving T1 expert profile, old/new/new/old

All56requests, four natural QUIT exits, job0/lease0, actual profile path/hash and
ELF verified. Both repeats of each profile match output/MTP/protocol. All HC flags
are OFF. Static15944slots and complete layer order/requested allocation geometry
are unchanged;2231experts replaced across owners344/656/638/593. Actual target
profile1f7aa094, old7f2f9d76.

Placement changes CPU/GPU arithmetic paths. Coding outputs first differ at
C04token338 and C01token193; this is a numerical policy experiment, not an exact
kernel optimization. Candidate quality and AgentOps work remain unqualified.

Two paired repetitions, descriptive:
- C04cap512 nativeTG85.37→88.76tok/s, PP1963.60→2083.15ms,
  request wall7961.73→7852.50ms.
- C01cap256 nativeTG84.33→86.56tok/s, PP1753.35→1833.70ms,
  wall4789.41→4791.86ms.
- Cached append32 PP2277.40→1988.00ms.
- Cached append97 PP2255.70→2134.95ms.
- Cold16K PP19979.25→19975.00ms; no material long-prefill gain.
The19-token lookup output remains exact but is not sustained decode. Cache counts
include serviced/doomed speculative work; they are not accepted-only routing and
do not establish causal critical-path savings by themselves.

Raw archive002e543b /1,325,455bytes/185files. Root465700de. Profile codec, reverse
index, complete layer order, actual allocation slots and per-arm native dispatch
are independently recomputed by the root analyzer.

## Next experiments and reproduction

HC requires fresh current-PW2 committed-state/rollback/STOP/reset/remount/64K/256K
and frozen real AgentOps before promotion. Its state observer must use actual
checkpoint prompt cuts, not assume all requests use ckpt0. Placement requires
frozen task tests-pass, output tokens/turns/tools/retries and heldouts. KNOWN_PP4
flag-only screen is active; its first prepared packet was blocked before GPU by a
NC-vs-deployed file-mode assertion, corrected in version2 with unchanged native
commands/oracles and unchanged safe tar data_filter.

Source, frozen inputs and raw receipts are inside each input/receipts archive.
The root artifact directory is
/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203.
Extract each input into A/<packet> and receipts into A/<packet>-raw using a safe
regular-file-only extractor, retain archives and receipts at A, then run the
corresponding replay/analyze script with python3 -B. No GPU is needed for root
analysis. Hardware launch uses only the selected-T1-bound exclusive lease and
must not overlap another experiment. Do not reuse the parked I15 recovery lease.
"""
(O/'README.md').write_text(doc)
text=goal.read_text();prompt=(A/'t1-user-request-20261205.md').read_text();assert prompt in text
backup=A/'t1-goal-before-HC-profile-screens-v1.md';assert not backup.exists();backup.write_bytes(goal.read_bytes())
old="Ближайшие опыты: clean HCshort OFF/ON/ON/OFF и old/new T1expertprofile ABBA, затем KNOWN_PP4 и sustained medium/long256/512decode. Новые HC/placement/pipe/memory policy ещё не включены в production."
new="HCshort cleanABBA завершён:56core-exact запросов; shortPP C04−3.31%/C01−3.96%, без longPP/decode gain. OriginalstrictFAIL20cachecounterdiffs сохранён; preregisteredroot replay и independentreview согласны. Old/new T1profileABBA56requests/job0lease0: C04TG85.37→88.76, C0184.33→86.56, но shortPP хуже и coding trajectories различаются; AgentOps pending. Обе recovery вернули actual T1R1. KNOWN_PP4version2 flag-only screen активен; дальшеHC matchedPW2 state/AgentOps, placement E2E и sustained medium/long256/512decode. Новые HC/placement/pipe/memory policy ещё не включены в production."
assert text.count(old)==1;text=text.replace(old,new)
entry="""

## T1 R1 — HC short и новый expert profile: завершённые native screens

Production остаётся9b506394/ELF404b3d41; экспериментальные flags/profile не включены.
Полный проверяемый checkpoint: bench/results/2026-12-05-gfx906-ud-stock-t1/rd-after-r1/README.md.

HCsame-v5OFF/ON/ON/OFF:56requests, всеinputs/outputIDs/text/MTP/reuse/PPpartitions exact.
Original strict harnessFAIL(job1/lease1):20cache_hits/lookups differences, включаяOFF/OFF,
сохранён дословно. Preregistered rootcb6b509e и independent41dad6c3 подтверждаютcore
equality без universalhidden-state claim. Actual4owners/T96,140,184,240,404,511;
768direct/864fallback perONarm,12drained preparations, HCrequested scratch0.
C04shortPP1964.10→1899.05ms(−3.31%); C011705.50→1637.90ms(−3.96%);
append972224.60→2161.60ms; append4053930.90→3889.75ms. Две пары, неCI.
C04TGtime+7.9/+23.2ms, C01−48.1/+15.9ms: decodegainнет.
Cold16K19978.10→19980.25ms: longPPgainнет.
Archive8dbf2138b374923b4378f106eb9641b7aec1e29f67ea5371fb8a85caf6034070,
1018492B/166files. Следующийgate currentPW2 state/forcedrollback/STOP/reset/remount64/256K,
затем frozenAgentOps. Stockcheckpointcuts могут отличаться отckpt0cleanmatrix:
observer нужно выводить изactualcuts, не переписывать input ради ожидаемогоT.

Layer-preserving profileold/new/new/old:56requests/job0lease0, everywithin-profile
repeat exact, actualcmdline/profilehash/ELF/15944slots verified.2231resident replacements,
полныйlayerorder/requestedgeometry неизменны. Profile1f7aa094 вместо7f2f9d76, allHC0.
C04cap512TG85.37→88.76, PP1963.60→2083.15ms, wall7961.73→7852.50ms.
C01cap256TG84.33→86.56, PP1753.35→1833.70ms, wall4789.41→4791.86ms.
Append32PP2277.40→1988.00ms; append972255.70→2134.95ms; cold16K19979.25→19975.00ms.
CodingIDs отличаются впервые338/193; это numericalplacementpolicy, неexactkernelopt.
Нужны реальные frozenAgentOps/heldouts/tests-pass/tokenwork перед selection.
Archive002e543bde1b8ec8d1e8fe5cd4bcff6d249033f8562d5046af5781998ba7ef41,
1325455B/185files; root465700de. Нового longPP ceiling этими опытами не достигли.

Оба завершённыхlease восстановили selectedT1R1 actual404b с exactcompose/config/args/env,
authenticatedidle/401. I15explicitrollback сохранён, автоматически не выбирался.
KNOWN_PP4v1 заблокирован доGPU: safe tar data_filter нормализует NC0664→0644,
а новый frozenobserver ошибочно сравнивал modes дословно. Version2 сохраняет
path/symlink/hash guards и canonicalsource modegate, меняет толькоschema/envelopecheck;
driver/wire/checks/inputs/lease bytes exact. KNOWNv2 inputf91aaf0e, rootreviewac9fabbd;
hardware screen active. Трудоёмкость дальнейшихP1/P2/P3 гипотез не закрывает цель.
"""
goal.write_text(text+entry);assert prompt in goal.read_text()
readme=K/'README.md';readme.write_text(readme.read_text()+"\n\n## Completed post-R1 native screens\n\nSee [rd-after-r1/README.md](rd-after-r1/README.md) for HC short gains, preserved strict accounting failure, numerical expert-profile tradeoffs and actual selected-T1 recovery. Both remain unpromoted pending their next gates.\n")
files={str(p.relative_to(K)):dict(sha256=sha(p),bytes=p.stat().st_size)for p in sorted(K.rglob('*'))if p.is_file()and p.name!='MANIFEST.json'}
(K/'MANIFEST.json').write_text(json.dumps(dict(schema='t1-checkpoint-files-v1',files=files),indent=2)+'\n')
result=dict(status='T1_HC_PROFILE_SCREENS_CHECKPOINT_READY_NOT_COMMITTED',new_copied_files=len(copies),
 files=len(files),bytes=sum(x['bytes']for x in files.values()),manifest_sha256=sha(K/'MANIFEST.json'),
 goal_sha256=sha(goal),runtime_source_unchanged=sha(G/'src/program/generate.cpp')=='5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934',
 full_user_prompt_preserved=True,selected_production_unchanged=True)
out=A/'t1-HC-profile-screens-checkpoint-v1.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))

