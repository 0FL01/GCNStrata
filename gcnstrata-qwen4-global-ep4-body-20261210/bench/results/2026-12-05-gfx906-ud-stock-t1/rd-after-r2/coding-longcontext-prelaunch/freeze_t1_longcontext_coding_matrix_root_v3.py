#!/usr/bin/env python3
"""Bind a new C04 packet to actual selected HC R2; original drafts remain byte-identical."""
from pathlib import Path
import ast,hashlib,json,shutil,subprocess,tarfile,tempfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
N='t1-longcontext-coding-matrix-v2';OLD=A/(N+'.draft');D=A/N;S=A/(N+'.preparing-v2')
K=A/'t1-selected-hc-lease-r2-v1';T=A/'t1_longcontext_coding_matrix_v2_bound_src'
C=A/'t1-hc-release-preparation-v1.draft/canonical-982eaa89ca79/actual-build-v1'
H=A/'t1-hc-release-preparation-v1'
COMMIT='982eaa89ca79150e99f795ac1055e745a0afe242'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def copy(src,dst):
 src=Path(src);dst=Path(dst);assert src.is_file()and not src.is_symlink()
 dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);assert sha(src)==sha(dst)
def closure(root,m):
 assert {str(p.relative_to(root))for p in root.rglob('*')if p.is_file()}==set(m['files'])|{'manifest.json'}
 for n,pin in m['files'].items():
  p=root/n;assert not Path(n).is_absolute()and '..'not in Path(n).parts and p.is_file()and not p.is_symlink()and sha(p)==pin,n
def manifest(root):
 m=dict(schema=N,frozen=True,draft=False,files={str(p.relative_to(root)):sha(p)for p in sorted(root.rglob('*'))if p.is_file()and p!=root/'manifest.json'})
 put(root/'manifest.json',m);return m
def main():
 assert not D.exists()and not S.exists()and not(A/(N+'-input.tar.gz')).exists()
 assert sha(OLD/'manifest.json')=='b0b638f1de29ecdcd0479f620cd2e244a66d937ee0758630e6968871e722fed0'
 old=read(OLD/'manifest.json');assert old['draft']and not old['frozen']and len(old['files'])==218;closure(OLD,old)
 assert sha(A/(N+'-root-host-review.json'))=='aa027171a24b0ef6aada465adb9eb58ae382a0944cb297591247f2767585dce1'
 prior=subprocess.run(['python3','-B',str(OLD/'host_check.py'),'--metadata-only'],check=True,capture_output=True,text=True,timeout=60)
 assert read(OLD/'selection-required.json')['status']=='UNBOUND_AWAITING_ACTUAL_QUALIFIED_HC_R2'
 assert json.loads(prior.stdout)['status']=='UNFROZEN_C04_LONGCONTEXT_DRAFT_HOST_PASS'
 assert sha(K/'kit-manifest.json')=='b64617dc25d1420e6312501527c8c57f600d089af379b355e13eeca50ad55430'
 assert sha(K/'t1-lease-pins.json')=='2c0afd7213dc70db69b2b4be49685f399d707359474bf8f34d85b72b6d26d7c0'
 km=read(K/'kit-manifest.json');pins=read(K/'t1-lease-pins.json')
 assert km['frozen']and len(km['files'])==4 and not pins['automatic_previous_baseline_fallback']
 assert sha(T/'runtime.py')=='aba74a083c42ea5e9c8f10fa2883dd6aeb3190392a4ec5d6b0b15a62aff3da7d'
 assert sha(T/'host_check_v2.py')=='4e9e0e5eeae88254b078f3470dc03f5c10da6e5be26fb430493bc24d521dd057'
 assert sha(H/'actual-deployment-readback.json')=='a9ab618e36a93bda33e31261cf44392c15b1722d434576eb95536b7a93995d90'
 source=read(OLD/'fixture/source-provenance.json');context_files=[]
 assert source['commit']=='9b506394674ac6165c06005c78295221365a50fa'
 for n,e in source['files'].items():
  content=subprocess.check_output(['git','-C',str(G),'show',source['commit']+':'+n])
  assert hashlib.sha256(content).hexdigest()==sha(OLD/'fixture/canonical'/n)==e['sha256'],n
  context_files.append(n)
 shutil.copytree(OLD,S)
 for n in('runtime.py','host_check.py','README_RU.md'):copy(OLD/n,S/'donor'/('unbound-'+n))
 copy(T/'runtime.py',S/'runtime.py');copy(T/'host_check_v2.py',S/'host_check.py')
 for n,pin in km['files'].items():assert sha(K/n)==pin;copy(K/n,S/n)
 copy(K/'kit-manifest.json',S/'lease-binding/kit-manifest.json')
 prior_packet=A/'t1-longcontext-baseline-matrix-v1';pm=read(prior_packet/'manifest.json')
 for n in('baseline_control.py','run-job.sh','host-fixtures/base-command.json'):
  assert sha(prior_packet/n)==pm['files'][n],n;copy(prior_packet/n,S/n)
 for n in('build-receipt.json','source-receipt.json','canonical-manifest.json'):copy(C/n,S/'build'/n)
 for n,src in [('deployed.json',H/'actual-deployment/deployed.json'),('qualification.json',H/'actual-release/qualification.json'),('config.json',H/'actual-release/config.json')]:copy(src,S/'selected'/n)
 canonical=read(C/'canonical-manifest.json');assert canonical['commit']==COMMIT and len(canonical['entries'])==5533
 entries={e['path']:e for e in canonical['entries']}
 names=set(read(prior_packet/'source-pins.json')['runtime_sources'])|{'include/strata/prefill/prefill.hpp','src/prefill/prefill.cpp'}
 runtime_sources={}
 for n in sorted(names):
  e=entries[n];b=subprocess.check_output(['git','-C',str(G),'show',COMMIT+':'+n])
  assert hashlib.sha256(b).hexdigest()==e['sha256']==e['git_blob_sha256']and len(b)==e['bytes'],n
  p=S/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b);p.chmod(int(e['mode'],8)&0o777);runtime_sources[n]=sha(p)
 sp=read(OLD/'source-pins.json');sp.update(commit=COMMIT,ELF=pins['selected']['ELF'],
  canonical_manifest_sha256=sha(C/'canonical-manifest.json'),runtime_sources=runtime_sources,source_exact_canonical_git_bytes=True,
  bound_runtime_sha256=sha(T/'runtime.py'),bound_host_check_sha256=sha(T/'host_check_v2.py'),original_unbound_manifest_sha256=sha(OLD/'manifest.json'))
 put(S/'source-pins.json',sp)
 binding={k:pins['selected'][k]for k in('commit','ELF','release','config_sha256','compose_sha256','qualification_sha256')}
 binding.update(deployed_sha256=pins['deployed_sha256'],operator_sha256=pins['operator_sha256'],
  lease_pins_sha256=sha(K/'t1-lease-pins.json'),lease_kit_manifest_sha256=sha(K/'kit-manifest.json'),lease_kit_path=str(K),
  canonical_build_receipt_sha256=sha(C/'build-receipt.json'),canonical_source_manifest_sha256=sha(C/'canonical-manifest.json'))
 selection=read(OLD/'selection-required.json');selection.update(status='ROOT_ACTUAL_SELECTED_R2_BOUND',actual_binding=binding,
  candidate_is_not_selected_identity=False,previous_unbound_manifest_sha256=sha(OLD/'manifest.json'))
 put(S/'selection-required.json',selection)
 policy=read(OLD/'desired-policy.json');policy['selected_runtime_binding']=dict(commit=COMMIT,ELF=pins['selected']['ELF'],release=pins['selected']['release'])
 policy['selected_recovery_binding']=dict(deployed_sha256=pins['deployed_sha256'],lease_pins_sha256=sha(K/'t1-lease-pins.json'),automatic_previous_baseline_fallback=False)
 put(S/'desired-policy.json',policy)
 for n,oldline,newline in[
  ('driver.py','"""Future selected HC R2 coding baseline. runtime.require_binding rejects this unbound draft before any I/O."""','"""Actual selected HC R2 coding baseline; exact frozen runtime/lease binding checked before I/O."""'),
  ('wire.py','"""Future selected R2 engine: two C04 warmups and six cold constructed coding requests; unbound draft."""','"""Actual selected HC R2: two C04 warmups and six cold constructed coding requests."""')]:
  s=(S/n).read_text();assert s.count(oldline)==1;(S/n).write_text(s.replace(oldline,newline,1))
 (S/'README_RU.md').write_text("""# Stock T1 HC R2 — frozen C04 long-context coding matrix

Explicit actual selected R2/982eaa89/ELF322c3e3c, exact post-promotion R2 lease.
This is a native performance diagnostic, not an AgentOps tests-pass claim.

Two warmups C04 cap1/cap32, then cold64K/128K/256K ×cap256/512 in one fresh engine.
Native EOS remains enabled. A cap is not evidence that the full output was generated.
Full original241-token C04 task suffix and task text are retained. The additional context is unique canonical repository source from9b506394, not a claim about the current runtime's source.
First introduction turn is134–136tokens<2048, so ckpt0 does not trigger the automatic root checkpoint.
No token slicing, repeated filler, invented tool results, ignored EOS, cap extension, golden or budget edits.

Exact selected env plus DECODE_TIMING1; role views1/defaultCPU2/PW2/spec6/MTPW2/HC three flags1,
KNOWN_PP4=0/MTP_STAGE0=0, static old profile15944slots, ownedPP4K/pipe0, INT8resident32768,
configured393216, split10/23/36, reserves1600/2300 unchanged. No heavy profile/state observer.
Resource ledger samples request boundaries, not peaks. File cache is not claimed cold.
One request per context/cap, no repeated-order or statistical CI claim.

Freeze/source review is separate from GPU evidence. Reproduce CPU validation with
python3 -B host_check.py /home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203
Actual launch uses the existing launch_t1_packet.py with the name in input-receipt.json.
The lease owns exclusive fd9, KFD/idle/compact0 checks, STOP/refusal handling and selected-R2 recovery.
A selection change requires a new packet. R1/I15 are explicit rollback history only, never automatic fallback.
Original unbound draft metadata/runtime/README are preserved in donor/; their pending status is historical.
""")
 put(S/'root-admission.json',dict(status='ROOT_EXPLICIT_ACTUAL_HC_R2_BENCHMARK_ADMISSION',selected_binding=binding,
  previous_draft_manifest_sha256=sha(OLD/'manifest.json'),previous_full_renderer_root_sha256=sha(A/(N+'-root-host-review.json')),
  canonical_context_source_files=context_files,runtime_sources=runtime_sources,lease_kit_files_byte_exact=True,
  full_C04_suffix_241_tokens_exact=True,all_KV_cold=True,first_turn_below2048=True,natural_EOS_preserved=True,
  repeated_sample_or_CI=False,AgentOps_task_quality_claim=False,production_selection_change_requested=False,GPU_launched=False))
 put(S/'host-review.json',None);m=manifest(S);closure(S,m)
 for p in S.rglob('*.py'):ast.parse(p.read_bytes(),filename=str(p.relative_to(S)))
 host=subprocess.run(['python3','-B',str(S/'host_check.py'),str(A)],capture_output=True,text=True,timeout=180)
 if host.returncode:
  put(A/(N+'-freeze-host-failure-v2.json'),dict(returncode=host.returncode,stdout=host.stdout,stderr=host.stderr,hardware_started=False))
  raise RuntimeError('Bound host replay failed; original draft and failure retained: '+host.stderr[-4000:])
 observed=json.loads(host.stdout);assert observed['status']=='NC_SELECTED_HC_R2_C04_LONGCONTEXT_FROZEN_HOST_PASS'
 put(S/'host-review.json',observed);m=manifest(S);closure(S,m);S.rename(D)
 archive=A/(N+'-input.tar.gz')
 with tarfile.open(archive,'w:gz')as t:
  for n in sorted(set(m['files'])|{'manifest.json'}):t.add(D/n,arcname=n,recursive=False)
 with tempfile.TemporaryDirectory(prefix='t1-c04-r2-freeze-readback-')as tmp:
  td=Path(tmp)
  with tarfile.open(archive,'r:gz')as t:
   members=t.getmembers();assert len(members)==len(m['files'])+1 and all(x.isfile()and not Path(x.name).is_absolute()and '..'not in Path(x.name).parts for x in members)
   t.extractall(td,filter='data')
  closure(td,m)
  check=subprocess.run(['python3','-B',str(td/'host_check.py'),str(A)],capture_output=True,text=True,check=True,timeout=180)
  assert json.loads(check.stdout)==observed
 closure(OLD,old);closure(D,m)
 receipt=dict(name=N,sha256=sha(archive),bytes=archive.stat().st_size,manifest_sha256=sha(D/'manifest.json'))
 put(A/(N+'-input-receipt.json'),receipt)
 changed=sorted(n for n in old['files']if sha(D/n)!=old['files'][n])
 assert set(changed)=={'README_RU.md','desired-policy.json','driver.py','host_check.py','runtime.py','selection-required.json','source-pins.json','wire.py'}
 review=dict(status='ROOT_SELECTED_HC_R2_C04_LONGCONTEXT_FROZEN_REVIEW_PASS',**receipt,payload_files=len(m['files']),tar_members=len(members),
  selected_binding=binding,changed_draft_files=changed,context_canonical_git_files=len(context_files),runtime_canonical_git_files=len(runtime_sources),
  task_fixture_and_env_and_native_args_and_checks_and_protocol_bytes_unchanged=True,original_unbound_draft_unchanged=True,
  full_prompt_render_replayed=True,tar_data_filter_host_replay=True,source_reviewed_runtime_and_host_templates=True,
  host_sha256=sha(D/'host-review.json'),admission_sha256=sha(D/'root-admission.json'),GPU_launched=False)
 put(A/(N+'-root-review.json'),review)
 print(json.dumps(dict(**receipt,payload_files=len(m['files']),review_sha256=sha(A/(N+'-root-review.json')),host_sha256=sha(D/'host-review.json'),GPU_launched=False)))
if __name__=='__main__':main()

