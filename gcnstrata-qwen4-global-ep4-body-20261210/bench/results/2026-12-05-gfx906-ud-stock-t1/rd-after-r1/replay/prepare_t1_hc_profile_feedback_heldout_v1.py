#!/usr/bin/env python3
"""Prepare NC draft or freeze a root-pinned HC/profile heldout packet. Never launch hardware."""
from pathlib import Path
import argparse,ast,gzip,hashlib,json,shutil,subprocess,sys,tarfile,tempfile,traceback
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
NAME='t1-hc-profile-feedback-heldout-v1';DONOR=A/'t1-pw2-feedback-pipe-heldout-v1'
SRC=A/'t1_hc_profile_feedback_heldout_v1_src';HC=A/'t1-hc-short-default-pw2-state-v2'
KIT=A/'t1-selected-pw2-lease-r1-v2';PROFILE=A/'t1-profile-transplant-v1'
DONOR_MANIFEST='a593b12f0a79657e1031dc22d337e320fc883d02c0413badfb82f8123f273601'
HC_MANIFEST='a82c4b9a47f6fe765bf31a046913bf1bf51f7e2c6121738ad998889503f95fe9'
HC_INPUT='5f05159196d88de02c7ee35fe0d2ec35c5f59c0544b6fd58c0f62d27059c0392'
OBSERVER='a21324a5cc8c6cf334c67236593493fb8ca37b2b9c1351a47651d3270dd03ad5'
PROBE='6c0e7d04149f7e3db96dee655be11399f41d9e354ae807462a462118a548c8f6'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def blob(x):return(json.dumps(x,indent=2,sort_keys=True)+'\n').encode()
def once(s,a,b):assert s.count(a)==1,a;return s.replace(a,b)
def check_files(root,manifest):
 for n,pin in manifest['files'].items():
  p=root/n;assert not Path(n).is_absolute()and '..'not in Path(n).parts and p.is_file()and not p.is_symlink()and sha(p)==pin,n
def readback(archive,root,expected):
 seen=set()
 with tarfile.open(archive)as t:
  for item in t:
   assert item.isfile()and item.name not in seen;seen.add(item.name)
   assert not Path(item.name).is_absolute()and '..'not in Path(item.name).parts
   assert t.extractfile(item).read()==(root/item.name).read_bytes()
 assert seen==expected
def build(work):
 assert sha(DONOR/'manifest.json')==DONOR_MANIFEST and sha(HC/'manifest.json')==HC_MANIFEST
 old=read(DONOR/'manifest.json');check_files(DONOR,old);check_files(HC,read(HC/'manifest.json'))
 copied={}
 def copy(src,n):
  p=work/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,p);copied[n]=dict(source=str(src),sha256=sha(src))
 def put(n,x):
  p=work/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(blob(x))
 work.mkdir()
 for n in old['files']:copy(DONOR/n,n)
 for n in('driver.py','runtime_config.py','preflight.py','evidence.py','httpserver.py','host_check.py','host-review.json','README_RU.md',
          'SCOPE.md','POLICY.md','provenance.json','lease.sh','lease-template.sha256','manifest.json',
          'build/build-receipt.json','build/source-receipt.json','build/source-pins.json','build/selection.json','build/source-gate.json','build/candidate.patch'):
  copy(DONOR/n,'donor/'+n)
 for n in('selection.json','source-gate.json'):(work/'build'/n).unlink()
 kit=read(KIT/'kit-manifest.json');assert len(kit['files'])==4
 for n,pin in kit['files'].items():assert sha(KIT/n)==pin;copy(KIT/n,n)
 copy(KIT/'kit-manifest.json','lease-binding/kit-manifest.json')
 assert sha(work/'t1-lease-pins.json')=='76db772102686997e984d12235c9a66bf9b02fc659a0ebc5c060ed9260fe09c5'
 for n in('build-receipt.json','source-receipt.json'):copy(HC/'build-v5'/n,'build/'+n)
 copy(HC/'v5-source-pins.json','build/source-pins.json')
 for n,pin in read(HC/'v5-source-pins.json')['runtime_sources'].items():
  assert sha(HC/'source-v5'/n)==pin;copy(HC/'source-v5'/n,'source-v5/'+n)
 copy(A/'t1-profile-transplant-native-v2/source/candidate.patch','build/candidate.patch')
 assert sha(work/'build/candidate.patch')==read(work/'build/source-receipt.json')['patch_sha256']
 copy(PROFILE/'inputs/deployed-profile.bin','profiles/old.bin')
 copy(PROFILE/'expert-profile-t1-layer-preserving.bin','profiles/t1.bin')
 for n in('analysis.json','allocation-source-proof.json','inputs/native_experts.txt','input-receipt.json'):
  copy(PROFILE/n,'profile-proof/'+n)
 observer=A/'t1-http-budget-replay-draft-v1/native_observer.py';assert sha(observer)==OBSERVER;copy(observer,'native_observer.py')
 test=(A/'t1-http-budget-replay-draft-v1/test_native_observer.py').read_text()
 test=once(test,"G = Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')","G = D / 'fixture/bundle/reference'")
 (work/'test_native_observer.py').write_text(test)
 copy(A/'t1-http-budget-replay-draft-v1/test_native_observer.py','donor/test_native_observer.py')
 probe=A/'probe_t1_feedback_pipe_semantics_v1.py';assert sha(probe)==PROBE;copy(probe,'semantic/probe_t1_feedback_pipe_semantics_v1.py')
 copy(A/'t1-pw2-feedback-pipe-heldout-v1-independent-semantic-probes.json','semantic/previous-probes.json')
 assert sha(work/'semantic/previous-probes.json')=='a4056180f9dbc8494ec3f4a574834e41482eb7ac732a2fb99bb7893061e69ea8'
 copy(A/'t1-pw2-feedback-pipe-heldout-v1-root-analysis.json','donor/root-analysis.json')
 assert sha(work/'donor/root-analysis.json')=='0a87b280f370f93b8d7f86ce70ac6aeb1510b5e72ce7013c1689e55dee898590'
 copy(A/'t1-pw2-feedback-pipe-heldout-v1-raw/run/failure.json','donor/original-failure.json')
 assert sha(work/'donor/original-failure.json')=='a3fd7fbf45852904a98e7c00171161bcbb3775bf3eb1d3c6537f33b2a8998fd9'
 copy(DONOR/'evidence.py','audited_evidence.py')
 copy(HC/'hc_evidence.py','donor/hc_evidence.py')
 hc=(HC/'hc_evidence.py').read_text()
 hc=once(hc,"Path(out)/'00-T1/engine.log'","Path(out)/'engine.log'")
 hc=once(hc,"len({x['T']for x in short_rows})>=3,'insufficient actual short-T coverage'","len({x['T']for x in short_rows})>=1,'no actual HC short-T dispatch in heldout'")
 hc=once(hc,'no_new_device_allocation=True','no_new_HC_scratch_requested=True')
 (work/'hc_evidence.py').write_text(hc)
 for n in('runtime_config.py','profile_gate.py','evidence.py','host_check.py','semantic_replay.py','README_RU.md'):
  copy(SRC/n,n)
 preflight=(SRC/'preflight.py.head').read_text()+'def validate_agentops(out,arm):'+(DONOR/'preflight.py').read_text().split('def validate_agentops(out,arm):',1)[1]
 (work/'preflight.py').write_text(preflight)
 driver=(DONOR/'driver.py').read_text().split('def pipe_policy(',1)[0]
 driver=once(driver,'PW2 default CPU grouping on unchanged heldout tasks, matched role OFF/ON; no cross-PW numerical equality claim.',
  'Same-v5 HC OFF/ON and separate numerical profile placement; unchanged heldout tasks and feedback policy.')
 driver=once(driver,'profile_sha256=rc.PROFILE','profile_sha256=rc.profile_sha(arm)')
 driver=once(driver,'temporary_T2_placement=True,','profile_policy=\'T1_demand\'if arm==\'P1\'else\'historical_static\',HC_short=rc.hc_enabled(arm),')
 driver=once(driver,'numerical=True,owned_prefill=True','numerical_placement_policy=arm==\'P1\',owned_prefill=True')
 driver=once(driver,"runtime['model_all_tasks_passed']=run['all_passed'];runtime['numerical']=True;dump(out/'runtime-evidence.json',runtime)",
  "runtime['model_all_tasks_passed']=run['all_passed'];runtime['numerical_placement_policy']=arm=='P1';runtime['observers']=evidence.arm_observers(out,arm);dump(out/'runtime-evidence.json',runtime)")
 (work/'driver.py').write_text(driver+(SRC/'driver.py.tail').read_text())
 http=(DONOR/'httpserver.py').read_text()
 http=once(http,'import runtime_config as rc','import runtime_config as rc\nimport native_observer')
 http=once(http,"observer='ordinary _parse_done only; no yield, generate or input wrapper'",
  "observer='ordinary _parse_done plus matched stdin/queue observation; no yield or generate wrapper'")
 http=once(http,'  q5_down_lds=True,inference_mode=',
  "  HC_short=rc.hc_enabled(arm),profile_container_path=rc.profile_arg(arm),actual_profile_sha256=sha(rc.profile_arg(arm)),\n  native_wire_observer='stdin.write and instance queue.get; identical in all arms',\n  q5_down_lds=True,inference_mode=")
 http=once(http,'  observed.append(observe_service(server,svc,cfg,arm,work,scope))',
  '  native_observer.install(server,svc,work,SERVER,rc.ELF)\n  observed.append(observe_service(server,svc,cfg,arm,work,scope))')
 (work/'httpserver.py').write_text(http)
 for n in('SCOPE.md','POLICY.md'):
  (work/n).write_text('Current scope and pre-registered logical/physical oracle are in README_RU.md. Original donor text is retained under donor/. No historical strict FAIL is rewritten.\n')
 copy(Path(__file__),'inputs/prepare-hc-profile-heldout.py')
 for p in sorted(SRC.iterdir()):copy(p,'inputs/current-templates/'+p.name)
 for n in old['files']:
  if n.startswith('fixture/')or n in('agentops-pins.json','env.json','baseline_control.py','feedback_evidence.py','t1_diagnostic_feedback_v1.py','overlay/server.py','overlay/frontend.py','owned_container.py','helpers.py','metadata_gate.py','prerequisite_gates.py','run-job.sh'):
   assert sha(work/n)==old['files'][n],n
 copied={n:pin for n,pin in copied.items()if n not in('provenance.json','host-review.json')}
 exact_copies={n:pin for n,pin in copied.items()if(work/n).is_file()and sha(work/n)==pin['sha256']}
 transformed_inputs={n:pin for n,pin in copied.items()if n not in exact_copies}
 put('provenance.json',dict(schema=NAME,donor_manifest_sha256=DONOR_MANIFEST,donor_original_strict_FAIL_preserved=True,
  same_v5_ELF_all_arms=read(work/'build/build-receipt.json')['ELF'],old_golden_fixture_harness_sampler_budgets_server_frontend_exact=True,
  all_roleON_PW2_defaultCPU_owned4K_pipe0=True,matched_HC_pair=['C0','N1'],numerical_placement_pair=['C0','P1'],
  profile_only_delta_preserves_layer_sequence_slot_bytes=True,native_observer_byte_exact_sha256=OBSERVER,
  semantic_probe_byte_exact_sha256=PROBE,semantic_replay_separate_not_golden=True,
  HC_counters_source_changes=['HTTP engine.log path','minimum1 actual short T; full-state coverage belongs to prerequisite','allocation claim scoped to HC scratch'],
  selected_T1_lease_kit_files_exact=True,exact_copied_sources=exact_copies,
  donor_inputs_transformed_or_removed_from_top_level=transformed_inputs,hardware_launched=False))
 for p in work.rglob('*.py'):ast.parse(p.read_bytes(),filename=str(p.relative_to(work)))
 return old
def bind_state(work,analysis,digest):
 assert analysis.is_file()and sha(analysis)==digest and len(digest)==64
 proof=read(analysis);status=proof['status']
 assert status=='ROOT_T1_HC_DEFAULT_PW2_STATE_FUNCTIONAL_PASS'
 name='t1-hc-short-default-pw2-state-v2';raw=A/(name+'-raw');gate=raw/'harness';run=raw/'run'
 archive=A/(name+'-receipts.tar.gz');receipt=read(A/(name+'-archive-receipt.json'))
 assert sha(archive)==receipt['sha256']and archive.stat().st_size==receipt['bytes']
 assert receipt['job_exit']==receipt['lease_exit']=='0'
 files={str(p.relative_to(raw)):sha(p)for p in raw.rglob('*')if p.is_file()};assert len(files)==receipt['files']
 assert proof['packet']==name and proof['archive_sha256']==receipt['sha256']and proof['archive_bytes']==receipt['bytes']
 assert proof['archive_files']==receipt['files']and proof['raw_files']==files
 assert proof['input_manifest_sha256']==HC_MANIFEST and proof['job_exit']==proof['lease_exit']==0
 assert proof['replayed_native_requests']==69 and proof['replayed_owner_states']==264
 readback(archive,raw,set(files))
 assert sha(gate/'manifest.json')==HC_MANIFEST
 summary=read(run/'summary.json');assert summary['status']=='T1_HC_DEFAULT_PW2_STATE_FUNCTIONAL_PASS'and summary['requests']==69
 run_directory=(gate/'last-run').read_text().strip();assert Path(run_directory).parent==Path('/home/radneon/strata-rd/qwen38-looped-20261201')
 assert proof['run_directory']==run_directory
 # The exact root analysis digest is supplied explicitly by root, never inferred from a glob/latest file.
 binding=dict(name=name,root_status=status,root_analysis_sha256=digest,root_analysis_source=str(analysis),
  manifest_sha256=HC_MANIFEST,input_sha256=HC_INPUT,run_directory=run_directory,summary_sha256=sha(run/'summary.json'),
  raw_archive_sha256=receipt['sha256'],raw_archive_bytes=receipt['bytes'],raw_files=files)
 shutil.copy2(analysis,work/'prerequisites/hc-state-root-analysis.json')
 (work/'prerequisites/hc-state-binding.json').write_bytes(blob(binding))
 return binding
def main(args):
 assert not sys.flags.optimize
 work=A/(NAME+'.preparing');out=A/(NAME+'.draft'if args.draft else NAME)
 assert not work.exists()and not out.exists()
 old=build(work);binding=None
 if args.freeze:binding=bind_state(work,args.hc_state_root_analysis,args.hc_state_sha256)
 command=[sys.executable,'-B',str(work/'host_check.py'),str(A)]+(['--pending-state']if args.draft else[])
 result=subprocess.run(command,capture_output=True,text=True,check=True,timeout=60)
 host=json.loads(result.stdout);(work/'host-review.json').write_bytes(blob(host))
 if args.draft:
  (work/'DRAFT_PENDING.json').write_bytes(blob(dict(status='UNFROZEN_DRAFT_WAITING_ROOT_COMPLETED_HC_STATE',
   needed=['explicit root HC state analysis path and SHA256','collected completed HC state v2 raw/archive receipt job0/lease0'],
   HC_manifest_sha256=HC_MANIFEST,HC_input_sha256=HC_INPUT,hardware_admission=False)))
  work.rename(out);print(json.dumps(dict(status=host['status'],draft=str(out),host_sha256=sha(out/'host-review.json'),hardware_started=False)));return
 files={str(p.relative_to(work)):sha(p)for p in sorted(work.rglob('*'))if p.is_file()}
 manifest=dict(schema=NAME,frozen=True,files=files,modes={n:oct((work/n).stat().st_mode&0o777)for n in files})
 (work/'manifest.json').write_bytes(blob(manifest));check_files(work,manifest)
 archive=A/(NAME+'-input.tar.gz');assert not archive.exists()
 with archive.open('xb')as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0)as gz,tarfile.open(fileobj=gz,mode='w')as t:
  for p in sorted(work.rglob('*')):
   if not p.is_file():continue
   item=t.gettarinfo(str(p),arcname=str(p.relative_to(work)));item.uid=item.gid=1000;item.uname=item.gname='';item.mtime=0
   with p.open('rb')as src:t.addfile(item,src)
 readback(archive,work,set(files)|{'manifest.json'})
 with tempfile.TemporaryDirectory(prefix=NAME+'-staged-',dir=A)as temp:
  staged=Path(temp)/NAME;staged.mkdir()
  with tarfile.open(archive)as t:
   for item in t.getmembers():assert item.isfile()and not Path(item.name).is_absolute()and '..'not in Path(item.name).parts
   t.extractall(staged,filter='data')
  check_files(staged,read(staged/'manifest.json'))
  code='import sys,json;sys.path.insert(0,sys.argv[1]);import preflight;preflight.frozen();print(json.dumps(preflight.metadata()))'
  subprocess.run([sys.executable,'-B','-c',code,str(staged)],capture_output=True,text=True,check=True,timeout=30)
  checked=subprocess.run([sys.executable,'-B',str(staged/'host_check.py'),str(A)],capture_output=True,text=True,check=True,timeout=60)
  assert json.loads(checked.stdout)==host
 assert not Path(temp).exists()
 work.rename(out);check_files(DONOR,old)
 receipt=dict(name=NAME,sha256=sha(archive),bytes=archive.stat().st_size,manifest_sha256=sha(out/'manifest.json'),
  files=len(files),tar_members=len(files)+1,host_sha256=sha(out/'host-review.json'),root_HC_state_analysis_sha256=binding['root_analysis_sha256'],
  arms=['C0','N1','P1'],selected_T1_recovery=True,root_review_before_lease=True,hardware_started=False)
 for suffix,payload in(('-input-receipt.json',receipt),('-frozen-readback.json',dict(status='NC_HC_PROFILE_HELDOUT_FULL_HOST_CLOSURE_PASS',
  **receipt,preparer_sha256=sha(Path(__file__)),actual_data_filter_staging_checked=True,temporary_staging_removed=True,
  original_donor_frozen_untouched=True,full_input_output_ID_observer_same_all_arms=True))):
  with(A/(NAME+suffix)).open('xb')as f:f.write(blob(payload))
 print(json.dumps(receipt))
if __name__=='__main__':
 parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--draft',action='store_true');mode.add_argument('--freeze',action='store_true')
 parser.add_argument('--hc-state-root-analysis',type=Path);parser.add_argument('--hc-state-sha256');args=parser.parse_args()
 if args.freeze:assert args.hc_state_root_analysis is not None and args.hc_state_sha256
 else:assert args.hc_state_root_analysis is None and args.hc_state_sha256 is None
 try:main(args)
 except BaseException as error:
  work=A/(NAME+'.preparing')
  if work.exists():
   i=1
   while(A/(NAME+f'-preparation-failed-{i}')).exists():i+=1
   target=A/(NAME+f'-preparation-failed-{i}');work.rename(target)
   (target/'preparation-failure.json').write_bytes(blob(dict(traceback=traceback.format_exc(),stdout=getattr(error,'stdout',None),
    stderr=getattr(error,'stderr',None),hardware_started=False)))
  raise
