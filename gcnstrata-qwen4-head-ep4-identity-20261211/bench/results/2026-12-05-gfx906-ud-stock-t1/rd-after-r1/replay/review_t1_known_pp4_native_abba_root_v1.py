#!/usr/bin/env python3
"""Independent root pre-lease closure and actual source replay. No MI50 action."""
from pathlib import Path
import hashlib,json,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
N='t1-known-pp4-native-abba-v1';D=A/N
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert not sys.flags.optimize
receipt=read(A/(N+'-input-receipt.json'));archive=A/(N+'-input.tar.gz');m=read(D/'manifest.json')
assert sha(archive)==receipt['sha256']=='2ffdc52f7c999f25f601cb46d319e7913a6c46b270b2c5b55f418e7449d09f18'
assert archive.stat().st_size==receipt['bytes']==1226952
assert sha(D/'manifest.json')==receipt['manifest_sha256']=='b6a41de74009a36961664edf41669263010ed42899c31ce280f04844d03be763'
assert len(m['files'])==55 and m['frozen']and m['schema']==N
assert {str(p.relative_to(D))for p in D.rglob('*')if p.is_file()}==set(m['files'])|{'manifest.json'}
for n,pin in m['files'].items():
 p=D/n;assert not p.is_symlink()and sha(p)==pin
 assert oct(p.stat().st_mode&0o777)==m['modes'][n]
seen=set()
with tarfile.open(archive,'r:gz')as t:
 for f in t:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts and f.name not in seen
  seen.add(f.name);p=D/f.name
  assert t.extractfile(f).read()==p.read_bytes()and(f.mode&0o777)==(p.stat().st_mode&0o777)
assert seen==set(m['files'])|{'manifest.json'}
provenance=read(D/'donor-provenance.json')
for n,item in provenance['copied_files'].items():
 assert sha(D/n)==sha(item['source'])==item['sha256'],n
for n,pin in provenance['source_pins'].items():assert sha(G/n)==sha(D/'source'/n)==pin,n
kit=A/'t1-selected-pw2-lease-r1-v2'
for n,pin in read(kit/'kit-manifest.json')['files'].items():assert sha(D/n)==sha(kit/n)==pin,n
sys.path.insert(0,str(D));import host_check,runtime,checks
observed=host_check.main();assert json.loads(json.dumps(observed))==read(D/'host-review.json')
source=(G/'src/program/generate.cpp').read_text();expert=(G/'src/core/expert_source.cpp').read_text();mtp=(G/'src/core/mtp.cpp').read_text()
assert 'S == 6 && S_mtp == 2 && b - a > S && b - a <= 64'in source
assert 'STRATA_KNOWN_PP4'in source and 'strata known PP4:'in source
assert 'STRATA_MTP_PREFILL_SYNC'in mtp and 'n_tok <= 4'in expert
assert checks.SIG==('tag','n','cap','ckpt','input_ids_sha256','tokens','text','finish','resume','reused','read_n','accepted','offered','chunk','pp_progress')
assert checks.RESUME==[0,0,0,0,6812,0,None,6747]
assert runtime.FLAG=='STRATA_KNOWN_PP4'and runtime.ARMS==('C0','N1','N1','C0')
report=dict(status='ROOT_KNOWN_PP4_FLAG_ONLY_NATIVE_ABBA_SOURCE_AND_HOST_PASS',
 packet=N,input_sha256=receipt['sha256'],input_bytes=receipt['bytes'],manifest_sha256=sha(D/'manifest.json'),
 payload_files=len(m['files']),tar_members=len(seen),source_review_sha256=sha(D/'source-review.json'),
 host_review_sha256=sha(D/'host-review.json'),host_replay_equal=True,canonical_ELF=runtime.ELF,
 prior_root_observer_structure_failure='Python segment tuples versus JSON arrays; JSON roundtrip comparison only, original diagnostic retained',
 prior_observer_diagnostic_sha256=sha(A/(N+'-root-review-structure-diagnostic.json')),
 canonical_commit=runtime.COMMIT,actual_source_closure=True,selected_T1_lease_kit_exact=True,
 sole_flag_delta=runtime.FLAG,preregistered_logical_fields=list(checks.SIG),physical_fields_retained=list(checks.PHYSICAL),
 source_critical_ranges_already_root_read=['generate.cpp:15074-15158','generate.cpp:15264-15330',
 'generate.cpp:16244-16355','expert_source.cpp:4019-4070','mtp.cpp:1540-1549','mtp.cpp:1580-1607','mtp.cpp:1657-1685'],
 known_prime62_and_append27_dispatch_required=True,append32_streamed0_required=True,
 append97_negative_bulk_required=True,old_frozen_artifacts_unchanged=True,IQ1_HC_pipe_reserve_changes=False,
 native_lease_launch_performed=False,hidden_state_or_STOP_or_256K_or_AgentOps_qualified=False,
 hardware_result_not_prejudged=True)
out=A/(N+'-root-review.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),input_sha256=receipt['sha256'])))

