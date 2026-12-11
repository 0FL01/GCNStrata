#!/usr/bin/env python3
"""Versioned HC state observer/import closure repair; native schedule unchanged."""
from pathlib import Path
import ast,gzip,hashlib,json,shutil,subprocess,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
OLD='t1-hc-short-default-pw2-state-v1';NAME='t1-hc-short-default-pw2-state-v2';D=A/OLD
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def once(s,a,b):assert s.count(a)==1,(a[:120],s.count(a));return s.replace(a,b)
assert not sys.flags.optimize
assert sha(D/'manifest.json')=='44f1480f4bf977aab396a3828e4bc18a00de49b59b2564c3cea75ab5fad265f7'
old=read(D/'manifest.json')
for n,pin in old['files'].items():assert sha(D/n)==pin,n
review=A/(OLD+'-independent-review.json')
assert sha(review)=='f8b49039a45e25f21388e005a552d423a32dff61b8fba0079110c4a31e1831e5'
stage=A/(NAME+'-prepare-stage');out=A/NAME;archive=A/(NAME+'-input.tar.gz');receipt=A/(NAME+'-input-receipt.json')
assert not any(p.exists()for p in(stage,out,archive,receipt))
stage.mkdir()
for n in old['files']:
 p=stage/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(D/n,p)
for n in('manifest.json','checks.py','wire.py','driver.py','host_check.py','README_RU.md','provenance.json','host-review.json'):
 p=stage/'blocked-v1'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(D/n,p)
shutil.copy2(review,stage/'blocked-v1/independent-review.json')
shutil.copy2(A/(OLD+'-input-receipt.json'),stage/'blocked-v1/input-receipt.json')
shutil.copy2(Path(__file__),stage/'inputs/prepare-v2.py')
c=(D/'checks.py').read_text()
c=once(c,"hc['actual_short_T']==[184,240,404]","hc['actual_short_T']==[184,234,240,398]")
(stage/'checks.py').write_text(c)
w=(D/'wire.py').read_text()
w=once(w,"sys.path.insert(0,str(R/'source-r0/tools'))","sys.path.insert(0,str(D/'source-v5/tools'))")
(stage/'wire.py').write_text(w)
d=(D/'driver.py').read_text();assert d.count(OLD)==2
d=d.replace(OLD,NAME)
d=once(d,"HC_short_T=[184,240,404]","HC_short_T=[184,234,240,398]")
(stage/'driver.py').write_text(d)
host=(D/'host_check.py').read_text()
needle=" assert len(actual['rows'])==23 and not actual['HC']['enabled']"
addition=needle+"""
 # Derive prefill call shapes from actual checkpointed qualified requests.
 shape_counts={}
 for row in actual['rows']:
  previous=row['resume']
  for reached,total in row['pp_progress']:
   count=reached-previous;previous=reached
   if 64<count<=512:shape_counts[count]=shape_counts.get(count,0)+1
 assert shape_counts=={184:3,234:7,240:1,398:1},shape_counts
 assert "hc['actual_short_T']==[184,234,240,398]"in(D/'checks.py').read_text()
 tok=D/'source-v5/tools/strata_tokenizer.py'
 assert h.sha(tok)=='ff86bd9e236ecd70a471af4b2b0ab32d15b481dedba2e870fcaf538520cd97a0'
 assert "sys.path.insert(0,str(D/'source-v5/tools'))"in(D/'wire.py').read_text()
 assert "sys.path.insert(0,str(R/'source-r0/tools'))"not in(D/'wire.py').read_text()
"""
host=once(host,needle,addition)
host=once(host,"actual_HC_state_results_pending=True,AgentOps_qualified=False)",
 "actual_HC_state_results_pending=True,AgentOps_qualified=False,actual_qualified_PP_shape_histogram=shape_counts,\n  expected_HC_short_T=[184,234,240,398],tokenizer_import_is_frozen_same_bytes=True)")
(stage/'host_check.py').write_text(host)
doc=(D/'README_RU.md').read_text()
doc=once(doc,'raw MTP/stale/dead spare observations сохраняются отдельно.','raw MTP/stale/pooled_full observations сохраняются отдельно; dead остаётся exact COMMITTED.')
doc=once(doc,'Actual direct short T184/240/404,','Actual direct short T184/234/240/398,')
doc+="""

## Version2: actual checkpoint cuts and frozen tokenizer import

Frozen version1 is preserved BLOCKED_BEFORE_GPU by independent source review.
Its request schedule is unchanged, including checkpoint=True on several prompts:
actual qualified C04 PP cuts are234+6, snapshot append405 is398+6.
Observed short-call histogram is184:3/234:7/240:1/398:1, not the ckpt0 clean
screen's240/404. Only the expected HC dispatch observer and its metadata change.
No prompt IDs, output budget, state comparison, STOP threshold or semantic
golden changed. Host replay now derives these shapes from immutable actual raw.

The wire imports the identical ff86bd9e tokenizer from frozen packet source-v5/tools.
The inherited unpinned R/source-r0/tools path is no longer used for this import.
This closes source provenance; no prior remote tokenizer mismatch is alleged.
Selected-T1 lease/runtime binaries/flags/weights/kernels/reserves remain unchanged.
"""
(stage/'README_RU.md').write_text(doc)
for n in('policy.py','protocol.py','native-args.json','env.json','lease.sh','t1_lease_runtime.py','t1-lease-pins.json','lease-template.sha256'):
 assert sha(stage/n)==sha(D/n),n
# Validate exact intended edits and full unchanged logical compare.
assert (stage/'checks.py').read_text().split('def compare(a,b):',1)[1]==(D/'checks.py').read_text().split('def compare(a,b):',1)[1]
old_schedule=(D/'wire.py').read_text().split("   gen('warm-I06'",1)[1]
new_schedule=(stage/'wire.py').read_text().split("   gen('warm-I06'",1)[1]
assert old_schedule==new_schedule
result=json.loads(subprocess.check_output([sys.executable,'-B',str(stage/'host_check.py')],text=True,timeout=60))
assert result['status']=='NC_HC_DEFAULT_PW2_STATE_HOST_PASS'
assert result['expected_HC_short_T']==[184,234,240,398]and result['tokenizer_import_is_frozen_same_bytes']
put(stage/'host-review.json',result)
put(stage/'provenance.json',dict(schema=NAME,status='HC_STATE_V2_OBSERVER_AND_TOKENIZER_CLOSURE_ONLY',
 original_manifest_sha256=sha(D/'manifest.json'),original_input_sha256=sha(A/(OLD+'-input.tar.gz')),
 original_v1_blocked_before_GPU=True,independent_review_sha256=sha(review),
 actual_PP_short_shapes=[184,234,240,398],actual_shape_histogram=result['actual_qualified_PP_shape_histogram'],
 exact_request_schedule_and_budgets_and_state_compare=True,same_tokenizer_sha256='ff86bd9e236ecd70a471af4b2b0ab32d15b481dedba2e870fcaf538520cd97a0',
 all_native_ELF_flags_args_lease_and_source_bytes_unchanged=True,GPU_launched=False))
for p in stage.rglob('*.py'):ast.parse(p.read_bytes())
assert not list(stage.rglob('__pycache__'))
files={str(p.relative_to(stage)):sha(p)for p in sorted(stage.rglob('*'))if p.is_file()}
modes={str(p.relative_to(stage)):oct(p.stat().st_mode&0o777)for p in sorted(stage.rglob('*'))if p.is_file()}
put(stage/'manifest.json',dict(schema=NAME,frozen=True,files=files,modes=modes));stage.rename(out)
with archive.open('xb')as target,gzip.GzipFile(filename='',fileobj=target,mode='wb',mtime=0)as gz,tarfile.open(fileobj=gz,mode='w',format=tarfile.PAX_FORMAT)as t:
 for p in sorted(out.rglob('*')):
  if not p.is_file():continue
  info=t.gettarinfo(str(p),arcname=str(p.relative_to(out)));info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
  with p.open('rb')as f:t.addfile(info,f)
with tarfile.open(archive,'r:gz')as t:
 members=t.getmembers();assert len(members)==len(files)+1
 for f in members:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts
  assert t.extractfile(f).read()==(out/f.name).read_bytes()and(f.mode&0o777)==((out/f.name).stat().st_mode&0o777)
for n,pin in old['files'].items():assert sha(D/n)==pin,n
report=dict(name=NAME,status='FROZEN_NC_HC_DEFAULT_PW2_STATE_V2_HOST_PASS',sha256=sha(archive),bytes=archive.stat().st_size,
 manifest_sha256=sha(out/'manifest.json'),payload_files=len(files),tar_members=len(files)+1,
 host_review_sha256=sha(out/'host-review.json'),GPU_launched=False,original_v1_preserved=True)
put(receipt,report);print(json.dumps(report))

