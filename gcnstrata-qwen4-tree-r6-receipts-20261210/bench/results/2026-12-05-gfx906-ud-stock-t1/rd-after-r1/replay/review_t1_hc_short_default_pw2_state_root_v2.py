#!/usr/bin/env python3
"""Root verify frozen HC v2 against v1 source review and actual request cuts."""
from pathlib import Path
import hashlib,json,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
OLD=A/'t1-hc-short-default-pw2-state-v1';N='t1-hc-short-default-pw2-state-v2';D=A/N
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert not sys.flags.optimize
receipt=read(A/(N+'-input-receipt.json'));archive=A/(N+'-input.tar.gz');m=read(D/'manifest.json')
assert sha(archive)==receipt['sha256']=='5f05159196d88de02c7ee35fe0d2ec35c5f59c0544b6fd58c0f62d27059c0392'
assert archive.stat().st_size==receipt['bytes']==906298
assert sha(D/'manifest.json')==receipt['manifest_sha256']=='a82c4b9a47f6fe765bf31a046913bf1bf51f7e2c6121738ad998889503f95fe9'
assert len(m['files'])==64
for n,pin in m['files'].items():assert sha(D/n)==pin and oct((D/n).stat().st_mode&0o777)==m['modes'][n]
assert {str(p.relative_to(D))for p in D.rglob('*')if p.is_file()}==set(m['files'])|{'manifest.json'}
seen=set()
with tarfile.open(archive,'r:gz')as t:
 for f in t:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts and f.name not in seen;seen.add(f.name)
  p=D/f.name;assert t.extractfile(f).read()==p.read_bytes()and(f.mode&0o777)==(p.stat().st_mode&0o777)
assert len(seen)==65
old=read(OLD/'manifest.json')
for n,pin in old['files'].items():assert sha(OLD/n)==pin
assert sha(A/'t1-hc-short-default-pw2-state-v1-independent-review.json')=='f8b49039a45e25f21388e005a552d423a32dff61b8fba0079110c4a31e1831e5'
changed={n for n in old['files']if sha(D/n)!=sha(OLD/n)}
assert changed=={'checks.py','wire.py','driver.py','host_check.py','README_RU.md','provenance.json','host-review.json'}
assert (D/'checks.py').read_text()==(OLD/'checks.py').read_text().replace("hc['actual_short_T']==[184,240,404]","hc['actual_short_T']==[184,234,240,398]")
assert (D/'wire.py').read_text()==(OLD/'wire.py').read_text().replace("sys.path.insert(0,str(R/'source-r0/tools'))","sys.path.insert(0,str(D/'source-v5/tools'))")
expected=(OLD/'driver.py').read_text().replace('t1-hc-short-default-pw2-state-v1',N).replace('HC_short_T=[184,240,404]','HC_short_T=[184,234,240,398]')
assert (D/'driver.py').read_text()==expected
assert sha(D/'source-v5/tools/strata_tokenizer.py')=='ff86bd9e236ecd70a471af4b2b0ab32d15b481dedba2e870fcaf538520cd97a0'
kit=A/'t1-selected-pw2-lease-r1-v2'
for n,pin in read(kit/'kit-manifest.json')['files'].items():assert sha(D/n)==sha(kit/n)==pin
state_raw=[json.loads(s)for s in(D/'host-fixtures/current-PW2/00-T1/requests.jsonl').read_text().splitlines()]
histogram={};shape_evidence=[]
for r in state_raw:
 previous=r['resume'];parts=[]
 for reached,total in r['pp_progress']:
  t=reached-previous;previous=reached;parts.append(t)
  if 64<t<=512:histogram[t]=histogram.get(t,0)+1
 shape_evidence.append(dict(tag=r['tag'],ckpt=r['ckpt'],parts=parts))
assert histogram=={184:3,234:7,240:1,398:1}
header=(D/'source-v5/src/prefill/hc_bf16_n4.hpp').read_text()
assert 't>=1 && t<=512'in header and 'carved_rows>=t && carved_rows<=4096'in header
assert 'capacity_bytes>=uint64_t(t)*12*sizeof(float)'in header
prefill=(D/'source-v5/src/prefill/prefill.cpp').read_text()
assert 'uint64_t(m.T)*LR*sizeof(float),m.T,T,m.f16_io||xf16,m.xn16_lo,ldx,m.cs,err)'in prefill
sys.path.insert(0,str(D));import host_check,policy,driver
assert json.loads(json.dumps(host_check.main()))==read(D/'host-review.json')
driver.metadata()
assert policy.COMMITTED==('L','gdn','ple','tail','pooled','kv','dead','ple_prev')
assert policy.ARMS==('B0','C0','N1')and len(policy.TAGS)==23
assert policy.ELFS['B0']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
assert policy.ELFS['C0']==policy.ELFS['N1']=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
assert sha(D/'policy.py')==sha(OLD/'policy.py')and sha(D/'protocol.py')==sha(OLD/'protocol.py')
report=dict(status='ROOT_HC_DEFAULT_PW2_STATE_V2_SOURCE_HOST_PASS',packet=N,input_sha256=receipt['sha256'],
 manifest_sha256=sha(D/'manifest.json'),payload_files=64,tar_members=65,host_review_sha256=sha(D/'host-review.json'),
 v1_blocked_and_preserved=True,actual_short_T_histogram=histogram,actual_source_accepts_unpadded_T=True,
 actual_request_cuts=shape_evidence,same_tokenizer_bytes_frozen_import=True,exact_state_oracle_and_native_schedule_preserved=True,
 exact_ELF_bridge=policy.ELFS,all_role_ON_default_CPU=True,all_four_selected_T1_lease_files_exact=True,
 original_committed_dead_comparison_preserved=True,GPU_launched=False,
 performance_or_state_or_AgentOps_qualified=False)
out=A/(N+'-root-review.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),input_sha256=receipt['sha256'])))

