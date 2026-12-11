#!/usr/bin/env python3
"""NC-only frozen HC state gate. Three actual ELF/flag arms, current default PW2."""
from pathlib import Path
import ast,gzip,hashlib,io,json,os,shutil,subprocess,sys,tarfile,traceback
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
NAME='t1-hc-short-default-pw2-state-v1';OUT=A/NAME;STAGE=A/(NAME+'-prepare-stage')
STATE=A/'t1-pw2-default-roleview-state-v1';HC=A/'t1-hc-short-pw2-abba-v2';KIT=A/'t1-selected-pw2-lease-r1-v2'
CAN=A/'t1-pw2-release-preparation-v1/canonical-9b506394674a/actual-build-v2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def replace(s,a,b):
 assert s.count(a)==1,(a[:120],s.count(a));return s.replace(a,b)
def verify_frozen(d,pin):
 assert sha(d/'manifest.json')==pin
 m=read(d/'manifest.json');assert m['frozen']
 for n,h in m['files'].items():assert sha(d/n)==h,n
def main():
 assert not sys.flags.optimize;os.environ['PYTHONDONTWRITEBYTECODE']='1'
 tarpath=A/(NAME+'-input.tar.gz');receipt=A/(NAME+'-input-receipt.json')
 assert not any(p.exists()for p in(OUT,STAGE,tarpath,receipt))
 verify_frozen(STATE,'f6f5049bc1bafd94dc7c4a94068e57592cfc0bd09971e949c7d101ce044a4f2b')
 verify_frozen(HC,'4fce4bfd1c7043b11bfec10d8af0033bbc7d1da27744073087295b9c09837b34')
 STAGE.mkdir();copied={}
 def copy(src,dst):
  src=Path(src);p=STAGE/dst;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,p)
  assert sha(src)==sha(p);copied[dst]=dict(source=str(src),sha256=sha(src))
 try:
  for n in('helpers.py','owned_container.py','protocol.py','env.json','native-args.json'):
   copy(STATE/n,n)
  for n in('policy.py','checks.py','wire.py','driver.py','manifest.json'):
   copy(STATE/n,'state-donor/'+n)
  for n in read(KIT/'kit-manifest.json')['files']:copy(KIT/n,n)
  copy(KIT/'kit-manifest.json','lease-binding/kit-manifest.json')
  copy(KIT/'lease-inputs.json','lease-binding/lease-inputs.json')
  copy(HC/'run-job.sh','run-job.sh')
  copy(HC/'hc_evidence.py','hc_evidence.py')
  copy(STATE/'host-fixtures/base-command.json','host-fixtures/base-command.json')
  for n in('build-receipt.json','source-receipt.json'):copy(CAN/n,'build-v4/'+n)
  for n in('build-receipt.json','source-receipt.json'):copy(HC/'build'/n,'build-v5/'+n)
  copy(HC/'source-pins.json','v5-source-pins.json')
  for p in (HC/'source').rglob('*'):
   if p.is_file():copy(p,'source-v5/'+str(p.relative_to(HC/'source')))
  for n in('spare-source-review.json','spare-source-addendum.json'):copy(STATE/'inputs'/n,'prerequisites/'+n)
  for src,dst,pin in(
   ('t1-pw2-default-roleview-state-v1-root-analysis.json','default-pw2-state-root.json','8f54e451e1ffb60fa5a605e6d7ccc09931a3c17c42e1e51eb6e202e27d7639b0'),
   ('t1-hc-short-pw2-abba-v2-root-analysis.json','clean-HC-root.json','cb6b509e506a28f8fd52b194825e0cba36e8a46f458b1a65c23df938ceaf9aae')):
   assert sha(A/src)==pin;copy(A/src,'prerequisites/'+dst)
  copy(HC/'prerequisites/hc-state-root-analysis.json','prerequisites/serial-HC-shadow-root.json')
  # Current-policy ON raw is used only for NC observer replay, not as a substitute
  # for any of the three fresh hardware arms.
  host=A/'t1-pw2-default-roleview-state-v1-raw/run/01-N1/00-T1'
  for n in('requests.jsonl','inputs.jsonl','protocol.jsonl','engine.log','info.json','identity.json','runtime-environment.json'):
   copy(host/n,'host-fixtures/current-PW2/00-T1/'+n)
  p=(STATE/'policy.py').read_text()
  p=replace(p,'"""One numerical policy: v4 PW2/default CPU. Only role views vary by arm."""',
   '"""Current default PW2. Role views ON in all arms; v4 bridge and v5 HC OFF/ON."""')
  p=replace(p,"SOURCE='5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934'",
   "SOURCE='5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934'\nV5_ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'\nELFS={'B0':ELF,'C0':V5_ELF,'N1':V5_ELF}\nARMS=('B0','C0','N1')\nHC_FLAGS=('STRATA_UD_T1_HC_N4_SHORT','STRATA_HC_BF16_N4_SHORT','STRATA_HC_BF16_N4_DIRECT_SHORT')")
  p=replace(p," 'STRATA_UD_T1_HC_N4_SHORT','STRATA_HTTP_T1_PW2_BUDGET_NATURAL_DONE',",
   " 'STRATA_HC_BF16_N4_SHORT_SHADOW','STRATA_HC_BF16_N4_SHADOW','STRATA_HC_BF16_N4','STRATA_HTTP_T1_PW2_BUDGET_NATURAL_DONE',")
  p=replace(p,"def extra_flags(role):\n assert role in(0,1)\n return {'STRATA_UD_T1_CPU_ROLE_VIEW':str(role),'STRATA_STATE_HASH':'1',",
   "def extra_flags(arm):\n assert arm in ARMS\n flags={'STRATA_UD_T1_CPU_ROLE_VIEW':'1','STRATA_STATE_HASH':'1',")
  p=replace(p,"  'STRATA_PIPELINE_LOG':'1','STRATA_PIPELINE_SWITCH':'/t1-work/pipeline-switch.txt'}",
   "  'STRATA_PIPELINE_LOG':'1','STRATA_PIPELINE_SWITCH':'/t1-work/pipeline-switch.txt'}\n flags.update({k:'1'if arm=='N1'else'0'for k in HC_FLAGS})\n return flags")
  (STAGE/'policy.py').write_text(p)
  w=(STATE/'wire.py').read_text()
  w=replace(w,"assert json.loads(os.environ['T1_EXTRA_FLAGS'])==policy.extra_flags(role)",
   "assert role==1 and json.loads(os.environ['T1_EXTRA_FLAGS'])==policy.extra_flags(os.environ['T1_ARM'])")
  w=replace(w,"   if role==1:\n    rp=Path(os.environ['T1_REFERENCE_REQUESTS']);ip=Path(os.environ['T1_REFERENCE_INPUTS'])",
   "   if os.environ['T1_ARM']!='B0':\n    rp=Path(os.environ['T1_REFERENCE_REQUESTS']);ip=Path(os.environ['T1_REFERENCE_INPUTS'])")
  w=w.replace('earlier fresh role-OFF PW2 arm in this run','earlier fresh v4 role-ON B0 PW2 arm in this run')
  w=w.replace('completed role-OFF control','completed v4 role-ON B0 control')
  w=w.replace('matched role-OFF forced request','matched v4 B0 forced request')
  w=w.replace('DEFAULT_PW2_ROLEVIEW_STATE_ARM_MEASURED','DEFAULT_PW2_HC_STATE_ARM_MEASURED')
  (STAGE/'wire.py').write_text(w)
  c=(STATE/'checks.py').read_text()
  c=replace(c,'import helpers as h,policy','import helpers as h,policy,hc_evidence')
  c=replace(c,'def evidence(out,role):\n work=',"def evidence(out,arm):\n assert arm in policy.ARMS\n role=1\n work=")
  c=replace(c,"assert json.loads((work/'identity.json').read_text())['elf']==policy.ELF",
   "assert json.loads((work/'identity.json').read_text())['elf']==policy.ELFS[arm]")
  c=replace(c," assert not set(actual['controlled'])&set(policy.FORBIDDEN)",
   " assert not set(actual['controlled'])&set(policy.FORBIDDEN)\n for k in policy.HC_FLAGS:assert actual['controlled'].get(k,'0')==('1'if arm=='N1'else'0')\n hc=hc_evidence.evidence(out,arm)\n if arm=='N1':assert hc['actual_short_T']==[184,240,404]and hc['shadow_words']==0")
  c=replace(c," return dict(rows=rows,inputs=inputs,raw_state=raw,committed_state=core,dispatch=dispatch,",
   " return dict(arm=arm,HC=hc,actual_ELF=policy.ELFS[arm],rows=rows,inputs=inputs,raw_state=raw,committed_state=core,dispatch=dispatch,")
  c=c.replace('matched role OFF/ON actual inputs differ','matched B0/C0/N1 actual inputs differ')
  (STAGE/'checks.py').write_text(c)
  driver=r'''#!/usr/bin/env python3
"""Actual v4 bridge, v5 OFF, v5 HC ON; all role-ON/default-PW2."""
from pathlib import Path
import json,os,subprocess,sys,traceback
import helpers as h,policy,checks
D=Path(__file__).resolve().parent
R=Path('/home/radneon/strata-rd/ud-loopfast-20261203')
P=Path('/home/radneon/strata-rd/qwen38-looped-20261201')
REL=Path('/home/radneon/strata/releases/gfx906-ud-loopfast-i15-ef72eed8-20261203')
def put(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def metadata():
 v4=json.loads((D/'build-v4/build-receipt.json').read_text());v5=json.loads((D/'build-v5/build-receipt.json').read_text())
 assert v4['status']=='CANONICAL_T1_V4_CPU_BUILD_BYTE_PARITY_PASS'and v4['ELF']==policy.ELF
 assert v4['commit']=='9b506394674ac6165c06005c78295221365a50fa'
 assert v4['all_nine_static_libraries_byte_identical_to_I15_and_isolated_v4']
 assert v5['status']=='T1_HC_SHORT_HOST_ADMISSION_BUILD_PASS'and v5['ELF']==policy.V5_ELF
 assert v5['only_prefill_library_changed']and v5['existing_N4_kernel_object_byte_identical']
 for key,b in(('v4',v4),('v5',v5)):
  assert h.sha(D/('build-'+key)/'source-receipt.json')==b['source_receipt_sha256']
 prior=json.loads((D/'prerequisites/default-pw2-state-root.json').read_text())
 clean=json.loads((D/'prerequisites/clean-HC-root.json').read_text())
 shadow=json.loads((D/'prerequisites/serial-HC-shadow-root.json').read_text())
 assert prior['status']=='ROOT_T1_DEFAULT_PW2_ROLEVIEW_STATE_FUNCTIONAL_PASS'and prior['serving_ELF']==policy.ELF
 assert clean['native_ELF']==policy.V5_ELF and clean['core_signatures_all_four_exact']and clean['replayed_native_requests']==56
 assert clean['original_harness_status']=='T1_HC_SHORT_PW2_ABBA_EXACT_FAIL'
 assert shadow['status']=='ROOT_T1_HC_SHORT_SHADOW_STATE_REPLAY_PASS'and shadow['candidate_ELF']==policy.V5_ELF
 assert shadow['HC']['S1']['shadow_words']==1044096
 pins=json.loads((D/'t1-lease-pins.json').read_text())
 assert pins['selected']['ELF']==policy.ELF and not pins['automatic_I15_fallback']
 return v4,v5,pins
def preflight(fixture):
 assert not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE')
 m=json.loads((D/'manifest.json').read_text());assert m['frozen']and m['schema']=='t1-hc-short-default-pw2-state-v1'
 for n,pin in m['files'].items():
  assert not Path(n).is_absolute()and '..'not in Path(n).parts and not(D/n).is_symlink()
  assert h.sha(D/n)==pin,n
 v4,v5,pins=metadata()
 selected=Path(pins['selected']['release'])/'strata';assert h.sha(selected)==policy.ELF
 for key,b in(('v4',v4),('v5',v5)):
  B=Path(b['build_directory'])
  assert h.sha(B/'strata')==b['ELF']
  assert h.sha(B/'build-receipt.json')==h.sha(D/('build-'+key)/'build-receipt.json')
  assert h.sha(B/'source-receipt.json')==b['source_receipt_sha256']
  libs=b['complete_static_libraries']if key=='v4'else b['libraries']
  for n,pin in libs.items():assert h.sha(B/n)==pin,n
 assert h.sha(Path(v4['source_directory'])/'src/program/generate.cpp')==policy.SOURCE
 source=json.loads((D/'v5-source-pins.json').read_text())
 for n,pin in source['runtime_sources'].items():assert h.sha(Path(v5['source_directory'])/n)==pin,n
 assert h.sha(Path(v5['build_directory'])/'CMakeFiles/strata_prefill.dir/src/prefill/hc_bf16_n4.cu.o')==v5['N4_kernel_object_sha256']
 assert h.sha(fixture)==policy.FIXTURE and h.sha(R/'long-context-fixture-v1/prompts.json')==policy.LONG_FIXTURE
 assert h.sha(REL/'expert-profile.bin')==policy.PROFILE and h.sha(REL/'strata')==policy.BASE_ELF
 assert h.sha(REL/'pack/SHA256SUMS')=='291637bd225177f0533e51c97636dc5ec2fa72e83def5476fb45438e8d0f35fe'
 return {'B0':selected,'C0':Path(v5['build_directory'])/'strata','N1':Path(v5['build_directory'])/'strata'}
def main():
 root,fixture,*base=sys.argv[1:];root=Path(root);assert root.parent==P;root.mkdir(exist_ok=True,parents=True)
 (D/'last-run').write_text(str(root)+'\n');completed=[];results=[]
 try:
  binaries=preflight(fixture)
  put(root/'preflight.json',dict(status='PINNED_DEFAULT_PW2_HC_STATE_PREFLIGHT_PASS',ELFs=policy.ELFS,
   role_ON_all=True,IQ_overrides_absent=True,selected_T1_recovery_owned_by_lease=True))
  for index,arm in enumerate(policy.ARMS):
   h.retire();out=root/f'{index:02d}-{arm}';out.mkdir()
   put(root/'progress.json',dict(active=out.name,completed=completed))
   env={k:v for k,v in os.environ.items()if not k.startswith('T1_')}
   env.update(T1_ARM=arm,T1_ELF=policy.ELFS[arm],T1_BINARY=str(binaries[arm]),
    T1_EXTRA_FLAGS=json.dumps(policy.extra_flags(arm)),T1_ROLE='1',T1_PW='2',PYTHONDONTWRITEBYTECODE='1')
   if arm!='B0':
    env['T1_REFERENCE_REQUESTS']=str(root/'00-B0/00-T1/requests.jsonl')
    env['T1_REFERENCE_INPUTS']=str(root/'00-B0/00-T1/inputs.jsonl')
   subprocess.run([sys.executable,'-B',str(D/'wire.py'),str(out),fixture,*base],env=env,check=True,timeout=3000)
   h.retire();e=checks.evidence(out,arm);results.append(dict(arm=arm,evidence=e));completed.append(out.name)
   put(root/'summary-partial.json',dict(status='RUNNING',results=results))
  a,b,c=[r['evidence']for r in results]
  comparisons={'v4_to_v5_OFF':checks.compare(a,b),'v5_OFF_to_ON':checks.compare(b,c),'v4_to_v5_ON':checks.compare(a,c)}
  put(root/'summary.json',dict(status='T1_HC_DEFAULT_PW2_STATE_FUNCTIONAL_PASS',packet='t1-hc-short-default-pw2-state-v1',
   ELFs=policy.ELFS,results=results,comparisons=comparisons,requests=69,owners=4,layers=48,
   configured_context=393216,qualified_working_context=262144,INT8_resident=32768,role_ON_all=True,
   numerical_policy='v4 B0 versus v5 C0/N1; same PW2/spec6/W2/default CPU/old static profile/owned4K/pipe0',
   actual_MTP_accept_reject_forced_nonterminal_rollback=True,STOP_decode_and_PP_drain_reset_followups_exact=True,
   live_prefix_and_parked_snapshot_readbacks=True,semantic64K_and256K=True,
   HC_short_T=[184,240,404],HC_shadow_enabled=False,HC_requested_scratch_bytes=0,
   committed_state_fields=list(policy.COMMITTED),full_physical_state_bitwise_qualified=False,
   raw_MTP_bitwise_qualified=False,first_logits_qualified=False,AgentOps_qualified=False,
   production_promoted=False,clean_timing=False,boundary_VRAM_only=True))
 except BaseException as e:
  put(root/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),completed=completed));raise
if __name__=='__main__':main()
'''
  (STAGE/'driver.py').write_text(driver)
  host=r'''#!/usr/bin/env python3
"""NC-only current-PW2 state replay, source guards and all three command builders."""
from pathlib import Path
import ast,copy,importlib.util,json,os,subprocess,sys
import helpers as h,policy,checks,driver
D=Path(__file__).resolve().parent
def function(path,name):
 t=ast.parse(path.read_bytes());return ast.dump(next(n for n in t.body if isinstance(n,ast.FunctionDef)and n.name==name),include_attributes=False)
def main():
 for p in D.rglob('*.py'):ast.parse(p.read_bytes(),filename=str(p.relative_to(D)))
 for n in('lease.sh','run-job.sh'):subprocess.run(['sh','-n',str(D/n)],check=True)
 driver.metadata()
 for n,pin in json.loads((D/'lease-binding/kit-manifest.json').read_text())['files'].items():assert h.sha(D/n)==pin,n
 for f in('state','state_diff','compare'):
  assert function(D/'checks.py',f)==function(D/'state-donor/checks.py',f)if f!='compare'else True
 # Comparison body is identical except the explanatory role-OFF/ON string.
 old=(D/'state-donor/checks.py').read_text().split('def compare(a,b):',1)[1]
 new=(D/'checks.py').read_text().split('def compare(a,b):',1)[1]
 assert new==old.replace('matched role OFF/ON actual inputs differ','matched B0/C0/N1 actual inputs differ')
 # Complete request schedule, budgets, stop thresholds and semantic goldens are exact.
 old=(D/'state-donor/wire.py').read_text().split("   gen('warm-I06'",1)[1].split("   send('QUIT')",1)[0]
 new=(D/'wire.py').read_text().split("   gen('warm-I06'",1)[1].split("   send('QUIT')",1)[0]
 assert new==old.replace('matched role-OFF forced request','matched v4 B0 forced request')
 actual=checks.evidence(D/'host-fixtures/current-PW2','B0');comparison=checks.compare(actual,actual)
 assert comparison['exact_matched_non_cancel_requests']==21 and comparison['all_committed_target_owners_exact']
 assert len(actual['rows'])==23 and not actual['HC']['enabled']
 base=json.loads((D/'host-fixtures/base-command.json').read_text());saved=dict(os.environ);commands=[];proofs=[]
 try:
  os.environ.update(STRATA_IQ_MT_MIN='1',STRATA_KNOWN_PP4='1',STRATA_HC_BF16_N4_SHORT_SHADOW='1',ROCP_TOOL_ATTACH='1')
  for arm in policy.ARMS:
   os.environ.update(T1_ARM=arm,T1_ELF=policy.ELFS[arm],T1_BINARY='/t1-host-fixture/'+arm+'/strata',
    T1_EXTRA_FLAGS=json.dumps(policy.extra_flags(arm)),T1_ROLE='1',T1_PW='2')
   spec=importlib.util.spec_from_file_location('wire_'+arm,D/'wire.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
   cmd,child,proof=mod.command(base);commands.append(cmd);proofs.append(proof)
   assert not any(k.startswith(policy.PREFIXES)for k in child)
   assert not set(proof['flags'])&set(policy.FORBIDDEN)
   assert proof['flags']['STRATA_UD_T1_CPU_ROLE_VIEW']=='1'
   assert proof['flags']['STRATA_KNOWN_PP4']=='0'
   assert cmd[cmd.index('--spec')+1]=='6'and cmd[cmd.index('--pipeline-windows')+1]=='2'
   assert cmd[cmd.index('--mtp-max-t')+1]=='2'and cmd[cmd.index('--prefill')+1]=='4096'
   assert '--no-prefill-borrow'in cmd and '--prefill-pipe'not in cmd
   assert cmd[cmd.index('--vram-reserve-mib')+1]=='1600'and cmd[cmd.index('--vram-reserve-later-mib')+1]=='2300'
   for key in policy.HC_FLAGS:assert proof['flags'][key]==('1'if arm=='N1'else'0')
 finally:os.environ.clear();os.environ.update(saved)
 for proof in proofs[1:]:
  a=dict(proofs[0]['flags']);b=dict(proof['flags'])
  for k in policy.HC_FLAGS:a.pop(k);b.pop(k)
  assert a==b
 assert policy.COMMITTED==('L','gdn','ple','tail','pooled','kv','dead','ple_prev')
 assert policy.MATCHED_KEYS==('tag','n','cap','ckpt','requested_pw','force_miss','tokens','text','finish','resume','reused','read_n','accepted','offered','chunk','experts_streamed','pp_progress')
 return dict(status='NC_HC_DEFAULT_PW2_STATE_HOST_PASS',actual_default_PW2_requests_replayed=23,
  matched_comparison_replayed=True,current_committed_state_oracle_unchanged=True,request_schedule_and_budgets_unchanged=True,
  all_three_commands_role_ON_PW2_default_CPU=True,only_HC_flags_and_pinned_ELF_differ=True,
  all_four_bound_lease_files_exact=True,no_GPU_or_MI50_or_HTTP_or_build_action=True,
  actual_HC_state_results_pending=True,AgentOps_qualified=False)
if __name__=='__main__':print(json.dumps(main(),indent=2))
'''
  (STAGE/'host_check.py').write_text(host)
  (STAGE/'README_RU.md').write_text("""# HC short: current default PW2 state qualification

Три свежих процесса: B0 selected canonical v4/HC OFF, C0 v5/HC OFF,
N1 v5/HC ON. Role views ON, default CPU grouping (IQ overrides absent),
PW2/spec6/MTPW2, old static15944 slots, owned4096/pipe0, INT8resident32768,
configured393216/working256K, reserves1600/2300 unchanged.

Используется в точности23-request schedule qualified default-PW2 role-view gate:
ordinary accept/reject, actual forced nonterminal wrong guesses, STOP decode and
PP/drain/reset, fresh resets after long context, live prefix, parked four-owner
snapshot and MTP readback, pooled boundaries244/10260,64K and256K semantic answers.
C0/N1 обязаны совпасть с actual inputs/outputs earlier fresh B0, затем сравниваются
committed target state и завершённые physical boundaries. Старые strict raw FAIL
не переписываются; raw MTP/stale/dead spare observations сохраняются отдельно.
Никакой universal physical-state или first-logits квалификации не заявляется.

НовыеHCflags только N1; SHADOW absent. Actual direct short T184/240/404,
four-owner drain and zero requested HC scratch mandatory. All-state diagnostic
timings не performance benchmark. ЧистыйABBA уже отдельно показал короткийPP gain.
ПослеPASS нужен matched frozen AgentOps gate перед production enablement.

Manifest pins bytes; NC source modes preserved in input tar. Deployed data-filter
regular-file permission normalization не объявляется source-byte mutation.
Bound selected-T1 lease/recovery exact; автоматического I15fallback нет.
Подготовитель и host_check толькоNC; не запускаютGPU/HTTP/MI50/build.
""")
  copy(Path(__file__),'inputs/prepare.py')
  put(STAGE/'provenance.json',dict(schema=NAME,copied=copied,arms=['B0','C0','N1'],
   role_ON_all=True,original_state_scope_and_budgets_unchanged=True,new_PW2_HC_qualification_pending=True,
   legacy_strict_failures_preserved=True,source_frozen_manifest_pins={
    'state':'f6f5049bc1bafd94dc7c4a94068e57592cfc0bd09971e949c7d101ce044a4f2b',
    'HC':'4fce4bfd1c7043b11bfec10d8af0033bbc7d1da27744073087295b9c09837b34'},
   no_GPU_or_MI50_action=True))
  host_review=json.loads(subprocess.check_output([sys.executable,'-B',str(STAGE/'host_check.py')],text=True,timeout=60))
  assert host_review['status']=='NC_HC_DEFAULT_PW2_STATE_HOST_PASS';put(STAGE/'host-review.json',host_review)
  for p in STAGE.rglob('*.py'):ast.parse(p.read_bytes())
  assert not list(STAGE.rglob('__pycache__'))
  files={str(p.relative_to(STAGE)):sha(p)for p in sorted(STAGE.rglob('*'))if p.is_file()}
  modes={str(p.relative_to(STAGE)):oct(p.stat().st_mode&0o777)for p in sorted(STAGE.rglob('*'))if p.is_file()}
  put(STAGE/'manifest.json',dict(schema=NAME,frozen=True,files=files,modes=modes));STAGE.rename(OUT)
  with tarpath.open('xb')as target:
   with gzip.GzipFile(filename='',fileobj=target,mode='wb',mtime=0)as gz:
    with tarfile.open(fileobj=gz,mode='w',format=tarfile.PAX_FORMAT)as t:
     for p in sorted(OUT.rglob('*')):
      if not p.is_file():continue
      info=t.gettarinfo(str(p),arcname=str(p.relative_to(OUT)));info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
      with p.open('rb')as f:t.addfile(info,f)
  with tarfile.open(tarpath,'r:gz')as t:
   members=t.getmembers();assert len(members)==len(files)+1
   for f in members:
    assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts
    assert t.extractfile(f).read()==(OUT/f.name).read_bytes()and(f.mode&0o777)==((OUT/f.name).stat().st_mode&0o777)
  result=dict(name=NAME,status='FROZEN_NC_HC_DEFAULT_PW2_STATE_HOST_PASS',sha256=sha(tarpath),
   bytes=tarpath.stat().st_size,manifest_sha256=sha(OUT/'manifest.json'),payload_files=len(files),tar_members=len(files)+1,
   host_review_sha256=sha(OUT/'host-review.json'),GPU_launched=False)
  put(receipt,result);print(json.dumps(result))
 except BaseException as e:
  failure=A/(NAME+'-preparation-failure.json');assert not failure.exists()
  put(failure,dict(error=repr(e),traceback=traceback.format_exc(),stage=str(STAGE),GPU_launched=False));raise
if __name__=='__main__':main()

