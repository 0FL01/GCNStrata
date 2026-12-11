#!/usr/bin/env python3
"""Prepare only a reviewable R1-bound matrix draft. No freeze, latest lookup or hardware launch."""
from pathlib import Path
import ast,hashlib,json,shutil,subprocess,sys,tarfile,tempfile,traceback
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
NAME='t1-longcontext-baseline-matrix-v1';D=A/(NAME+'.draft');W=A/(NAME+'.preparing')
K=A/'t1-known-pp4-native-abba-v3';LP=A/'t1-longpp-agentops-profile-v1'
F=A/'t1-longcontext-corpus-fixture-v1.draft';KIT=A/'t1-selected-pw2-lease-r1-v2'
SRC=A/'t1_longcontext_baseline_matrix_v1_src';PROFILE=A/'t1-profile-transplant-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def blob(v):return(json.dumps(v,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode()
def once(s,a,b):assert s.count(a)==1,a;return s.replace(a,b)
def put(n,v):
 p=W/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(blob(v))
def main():
 assert not W.exists()and not D.exists()and not sys.flags.optimize
 assert sha(K/'manifest.json')=='887adf05d12fedcd44ab479a17a7d9f0016c06ebd98300c24e541ce1e68bf681'
 assert sha(LP/'manifest.json')=='5b12e16b9ed39dbe06d1ac7da3d9f696ced200356d614b1ccf11206b35600480'
 assert sha(F/'manifest.json')=='7901d823dc44cef3be316d0480059e28a847603282f188b86f3c5a4b7974eb3b'
 for root in(K,LP,F):
  for n,pin in read(root/'manifest.json')['files'].items():assert sha(root/n)==pin,(root.name,n)
 W.mkdir();copies={}
 def cp(root,n,target=None):
  target=target or n;p=W/target;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/n,p)
  copies[target]=dict(source=str(root/n),sha256=sha(root/n))
 for n in('baseline_control.py','helpers.py','owned_container.py','protocol.py','env.json','native-args.json','source-pins.json',
  'lease.sh','run-job.sh','t1_lease_runtime.py','t1-lease-pins.json','lease-template.sha256','strata_tokenizer.py',
  'host-fixtures/base-command.json','lease-binding/kit-manifest.json'):
  cp(K,n)
 for top in('build','selected','source'):
  for p in(K/top).rglob('*'):
   if p.is_file():cp(K,str(p.relative_to(K)))
 for n,pin in read(KIT/'kit-manifest.json')['files'].items():assert sha(W/n)==sha(KIT/n)==pin,n
 for n in('manifest.json','runtime.py','wire.py','checks.py','driver.py','protocol.py'):
  cp(K,n,'donor/'+n)
 cp(LP,'manifest.json','donor/longpp-manifest.json')
 for n in read(F/'manifest.json')['files']:cp(F,n,'fixture/'+n)
 cp(F,'manifest.json','fixture/manifest.json')
 cp(PROFILE,'inputs/deployed-profile.bin','cache-ledger/expert-profile.bin')
 cp(PROFILE,'inputs/native_experts.txt','cache-ledger/native_experts.txt')
 cp(PROFILE,'allocation-source-proof.json','cache-ledger/allocation-source-proof.json')
 warm=read(LP/'prompt-ids.json');put('prompt-ids.json',{n:warm[n]for n in('I06','C04')})
 for n in('checks.py','wire.py','driver.py','host_check.py','reproduce_prompts.py','README_RU.md'):cp(SRC,n)
 s=(K/'runtime.py').read_text()
 s=once(s,'Frozen flag-only KNOWN_PP4 screen on the selected canonical v4 T1 ELF.',
  'R1-bound clean constructed long-context baseline; draft requires a later explicit root freeze.')
 s=once(s,'def frozen():','def frozen(*,allow_draft=False):')
 s=once(s,"assert m['frozen']and m['schema']=='t1-known-pp4-native-abba-v3'",
  "assert m['schema']=='"+NAME+"'\n assert (m['frozen']and not m.get('draft',False))or(allow_draft and m.get('draft',False)and not m['frozen'])")
 (W/'runtime.py').write_text(s)
 cp(A,Path(__file__).name,'inputs/prepare-matrix.py')
 for p in sorted(SRC.iterdir()):
  if p.is_file():cp(SRC,p.name,'inputs/templates/'+p.name)
 put('DRAFT_PENDING.json',dict(status='UNFROZEN_REQUIRES_ROOT_SELECTION_REVIEW_BEFORE_LEASE',hardware_admission=False,
  explicit_binding='R1 only; no automatic latest/HC selection',ELF='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb',
  deployed_sha256='2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133',
  lease_pins_sha256='76db772102686997e984d12235c9a66bf9b02fc659a0ebc5c060ed9260fe09c5',
  no_input_archive_or_launcher_receipt_generated=True,
  next_action='Root source/fixture review; explicit final selection; versioned freeze or rebind if production changed.'))
 put('provenance.json',dict(schema=NAME,status='DRAFT',donors={root.name:sha(root/'manifest.json')for root in(K,LP,F)},
  copied_sources={n:p for n,p in copies.items()if(W/n).is_file()and sha(W/n)==p['sha256']},
  exact_selected_T1_lease_kit_sha256=sha(KIT/'kit-manifest.json'),
  original_runtime_donor_is_metadata_only=True,current_native_source_commit='9b506394674ac6165c06005c78295221365a50fa',
  actual_runtime_unchanged=True,source_derived_cold_plan='ckpt0 with first system boundary862<2048; no live retention/root checkpoint; assert actual RESUME0',
  context_lengths=[4096,16384,65536,131072,262144],output_caps=[256,512],fresh_engines=1,warmup_requests=2,measured_requests=10,
  natural_stop_preserved=True,cross_cap_equality_required=False,heavy_state_or_profile_observer=False,
  user_golden_tests_and_task_budgets_changed=False,AgentOps_quality_claim=False,hardware_started=False))
 def manifest():
  # Include nested manifests: only the outer manifest is self-excluded.
  files={str(p.relative_to(W)):sha(p)for p in sorted(W.rglob('*'))if p.is_file()and p!=W/'manifest.json'}
  put('manifest.json',dict(schema=NAME,draft=True,frozen=False,files=files,modes={n:oct((W/n).stat().st_mode&0o777)for n in files}))
  return files
 manifest()
 run=subprocess.run([sys.executable,'-B',str(W/'host_check.py'),str(A),'--allow-draft'],capture_output=True,text=True,timeout=180,check=True)
 host=json.loads(run.stdout);put('host-review.json',host);files=manifest()
 # Test actual launcher data_filter semantics without producing a launchable input archive.
 with tempfile.TemporaryDirectory(prefix=NAME+'-draft-staged-',dir=A)as temp:
  temp=Path(temp);archive=temp/'readback.tar';staged=temp/'staged';staged.mkdir()
  with tarfile.open(archive,'w')as t:
   for p in sorted(W.rglob('*')):
    if p.is_file():assert not p.is_symlink();t.add(p,arcname=str(p.relative_to(W)),recursive=False)
  with tarfile.open(archive)as t:
   members=t.getmembers();assert len(members)==len(files)+1 and len({m.name for m in members})==len(members)
   for m in members:assert m.isfile()and not Path(m.name).is_absolute()and '..'not in Path(m.name).parts
   t.extractall(staged,filter='data')
  for n,pin in files.items():assert sha(staged/n)==pin,n
  check=subprocess.run([sys.executable,'-B',str(staged/'host_check.py'),str(A),'--allow-draft'],capture_output=True,text=True,check=True,timeout=180)
  assert json.loads(check.stdout)==host
 assert not temp.exists()
 W.rename(D)
 for root in(K,LP,F):
  for n,pin in read(root/'manifest.json')['files'].items():assert sha(root/n)==pin,(root.name,n)
 receipt=dict(name=NAME,draft=str(D),status='NC_LONGCONTEXT_MATRIX_RUNNABLE_DRAFT_HOST_PASS_NOT_ADMITTED',
  manifest_sha256=sha(D/'manifest.json'),host_sha256=sha(D/'host-review.json'),payloads=len(files),
  source_preparer_sha256=sha(Path(__file__)),fixture_manifest_sha256=sha(F/'manifest.json'),
  data_filter_host_readback_exact=True,temporary_staging_removed=True,actual_runtime_R1_only=True,
  frozen=False,input_archive_created=False,root_final_selection_review_required=True,hardware_started=False)
 (A/(NAME+'-draft-receipt.json')).write_bytes(blob(receipt));print(json.dumps(receipt))
if __name__=='__main__':
 try:main()
 except BaseException as e:
  if W.exists():
   i=1
   while(A/(NAME+f'-preparation-failed-{i}')).exists():i+=1
   F=A/(NAME+f'-preparation-failed-{i}');W.rename(F)
   (F/'failure.json').write_bytes(blob(dict(error=traceback.format_exc(),stdout=getattr(e,'stdout',None),stderr=getattr(e,'stderr',None),GPU_started=False)))
  raise
