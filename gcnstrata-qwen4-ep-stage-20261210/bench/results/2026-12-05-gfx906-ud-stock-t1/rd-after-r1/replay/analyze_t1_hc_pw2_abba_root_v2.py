#!/usr/bin/env python3
"""Root replay of frozen HC clean PW2 screen; keep its original strict FAIL."""
from pathlib import Path
import hashlib,json,math,statistics,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-hc-short-pw2-abba-v2';D=A/N;RAW=A/(N+'-raw')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x)for x in Path(p).read_text().splitlines()if x]
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
assert not sys.flags.optimize
receipt=read(A/(N+'-archive-receipt.json'));archive=A/(N+'-receipts.tar.gz')
assert receipt['sha256']==sha(archive)=='8dbf2138b374923b4378f106eb9641b7aec1e29f67ea5371fb8a85caf6034070'
assert archive.stat().st_size==receipt['bytes']==1018492 and receipt['files']==166
assert receipt['job_exit']==receipt['lease_exit']=='1'
raw_hashes={}
with tarfile.open(archive,'r:gz')as t:
 for f in t:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts
  assert f.name not in raw_hashes
  data=t.extractfile(f).read();pin=hashlib.sha256(data).hexdigest()
  assert len(data)==f.size and sha(RAW/f.name)==pin,f.name
  raw_hashes[f.name]=pin
assert len(raw_hashes)==receipt['files']
assert {str(p.relative_to(RAW))for p in RAW.rglob('*')if p.is_file()}==set(raw_hashes)
h=RAW/'harness';run=RAW/'run';manifest=read(D/'manifest.json')
assert sha(h/'manifest.json')==sha(D/'manifest.json')=='4fce4bfd1c7043b11bfec10d8af0033bbc7d1da27744073087295b9c09837b34'
for n,pin in manifest['files'].items():assert sha(h/n)==sha(D/n)==pin,n
assert len(manifest['files'])==69
assert all((h/n).read_text().strip()=='1'for n in('job.exit','lease.exit'))
policy_path=A/'t1_hc_pw2_abba_root_analysis_policy_v1.json';policy=read(policy_path)
assert policy['status']=='PREREGISTERED_ROOT_ANALYSIS_BEFORE_FOUR_ARM_RESULT'
assert policy['packet']==N and policy['manifest_sha256']==sha(D/'manifest.json')
CORE=('tag','n','cap','ckpt','input_ids_sha256','tokens','text','finish','resume','reused','read_n','accepted','offered','chunk','experts_streamed','pp_progress')
WORK=('cache_hits','cache_lookups','ram_blobs','file_blobs','offloaded')
assert list(CORE)==policy['core_signature_fields']and list(WORK)==policy['executed_work_fields_retained_separately']
assert policy['comparison_pairs']==[[0,1],[3,2]]and policy['warmup_indices_excluded_from_timing_summary']==[0,1]
sys.path.insert(0,str(D));import checks,protocol,runtime as rc
assert rc.ELF=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
fixture=read(D/'prompt-ids.json');native_args=read(D/'native-args.json')
arms=[];all_native=[];core_signatures=[];protocol_count=0;baseline_env=None
labels=['00-C0','01-N1','02-N1','03-C0']
for index,label in enumerate(labels):
 arm=rc.ARMS[index];out=run/label/'00-T1';native=rows(out/'requests.jsonl');inputs=rows(out/'inputs.jsonl');wire=rows(out/'protocol.jsonl')
 evidence=checks.validate(out,arm)
 assert evidence==read(out/'runtime-evidence.json')
 identity=read(out/'identity.json');assert identity['elf']==rc.ELF and identity['host_pid']>1
 assert identity['container_id']==(out/'container.cid').read_text().strip()
 command=read(out/'command.json');configuration=read(out/'configuration.json')
 assert command[command.index('--entrypoint')+3:]==['--serve']+native_args
 assert configuration['inference_args']==native_args and not configuration['loop_adapter']
 assert configuration['stock_T1']and configuration['PW2']and not configuration['reserves_changed']
 assert '--loop-adapter'not in command and '--prefill-pipe'not in command and '--no-prefill-borrow'in command
 actual_env=read(out/'runtime-environment.json')
 env=rc.controls(command);assert env==actual_env['controlled']==configuration['controlled_native_env']
 expected={k:v for k,v in rc.flags(arm).items()if k.startswith(rc.PREFIXES)}
 expected['HIP_VISIBLE_DEVICES']='0,1,2,3';assert env==expected
 assert not any(k in env for k in rc.FORBIDDEN)and not any(k.startswith('STRATA_STATE_HASH')for k in env)
 invariant=dict(env)
 for k in rc.HC_FLAGS:assert invariant.pop(k)==('1'if arm=='N1'else'0')
 if baseline_env is None:baseline_env=invariant
 else:assert invariant==baseline_env
 info={}
 for x in wire:
  if x['tag']is None and x['line'].startswith('INFO '):
   info.update(v.split('=',1)for v in x['line'].split()[1:]if '='in v)
 assert info==read(out/'info.json')and 'loop_passes'not in info
 for k,v in dict(context='393216',kv='int8',kv_resident='32768',spec='6',mtp_max='2',lookup='0',prefill_cap='4096',prefill_stages='4',prefill_pipe='0',expert_slots='15944').items():assert info[k]==v
 quit=read(out/'protocol-pass.json');assert quit['natural_quit']and quit['natural_eof']and quit['quit_exit']==0
 assert not(out/'failure.json').exists()
 compact=[]
 for j,(r,inp)in enumerate(zip(native,inputs)):
  tag,key,n,cap,ckpt=checks.PLAN[j];ids=fixture[key][:n]
  assert inp['ids']==ids and inp['n']==n and inp['cap']==cap and inp['ckpt']==ckpt
  assert inp['options']=='seed=12345 temperature=0 penalty_last_n=128 penalty_repeat=1.08 spec_min_p=0'
  pin=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
  assert pin==inp['ids_sha256']==r['input_ids_sha256']
  events=[x for x in wire if x['tag']==tag];it=iter(events)
  def take():
   e=next(it);return e['t'],e['line'].split()
  parsed=protocol.receive(take,n,cap);assert list(it)==[]
  for k,v in parsed.items():
   if k not in('first_monotonic','last_monotonic','done_monotonic'):assert r[k]==v,(label,tag,k)
  assert math.isclose(r['decode_emission_ms'],1000*(parsed['last_monotonic']-parsed['first_monotonic']),abs_tol=1e-8)
  assert math.isclose(r['drain_tail_ms'],1000*(parsed['done_monotonic']-parsed['last_monotonic']),abs_tol=1e-8)
  assert math.isclose(r['wall_ms']-r['ttft_ms'],1000*(parsed['done_monotonic']-parsed['first_monotonic']),abs_tol=1e-8)
  ts=[e for e in events if e['line'].startswith('T ')];done=[e for e in events if e['line'].startswith('DONE ')]
  assert len(done)==1 and len(ts)==len(r['tokens'])
  assert r['times_ns']['first_T']==ts[0]['clocks']['monotonic_ns']and r['times_ns']['last_T']==ts[-1]['clocks']['monotonic_ns']
  assert r['times_ns']['DONE']==done[0]['clocks']['monotonic_ns']
  assert r['times_ns']['gen_sent']<r['times_ns']['first_T']<=r['times_ns']['last_T']<=r['times_ns']['DONE']
  assert r['warmup']==(j<2)
  assert math.isclose(r['pp_native_tps'],1000*r['read_n']/r['pp_ms'],rel_tol=1e-12)
  assert math.isclose(r['tg_native_tps'],1000*len(r['tokens'])/r['tg_ms'],rel_tol=1e-12)
  protocol_count+=1
  compact.append(dict(tag=tag,input_tokens=n,prompt_read=r['read_n'],output_tokens=len(r['tokens']),
   input_ids_sha256=pin,output_ids_sha256=digest(r['tokens']),text_sha256=hashlib.sha256(r['text'].encode()).hexdigest(),
   core_signature_sha256=digest({k:r[k]for k in CORE}),MTP=[r['accepted'],r['offered']],
   executed_work={k:r[k]for k in WORK},pp_progress=r['pp_progress']))
 mem=rows(out/'resources.jsonl');assert len(mem)==15
 assert [x['tag']for x in mem]==['READY']+[p[0]for p in checks.PLAN]
 assert all(x['boundary_only']and x['not_peak']and x['kfd_pid']==identity['host_pid']for x in mem)
 mins={c:min((x['gpus'][c]['mem_info_vram_total']-x['gpus'][c]['mem_info_vram_used'])/2**20 for x in mem)for c in mem[0]['gpus']}
 core_signatures.append([{k:r[k]for k in CORE}for r in native]);all_native.append(native)
 arms.append(dict(label=label,HC_enabled=arm=='N1',actual_ELF=identity['elf'],natural_quit=True,
  requests=compact,actual_HC=evidence['HC'],actual_PW2=evidence['PW2_dispatch'],
  owner_slots=evidence['owner_slots'],remount_checkpoint=10233,remount_read=7,
  boundary_min_free_MiB=mins,peak_memory_claim=False))
assert protocol_count==56
core_differences=[];work_differences=[];strict_differences=[]
for i in range(1,4):
 for a,b in zip(all_native[0],all_native[i]):
  for key in checks.SIG:
   if a[key]!=b[key]:
    d=dict(label=labels[i],tag=a['tag'],field=key,OFF=a[key],candidate=b[key]);strict_differences.append(d)
    if key in CORE:core_differences.append(d)
    if key in WORK:work_differences.append(d)
assert not core_differences and core_signatures.count(core_signatures[0])==4
assert strict_differences==work_differences and set(x['field']for x in strict_differences)=={'cache_hits','cache_lookups'}
summary=read(run/'summary.json');failure=read(run/'failure.json')
assert summary['status']=='T1_HC_SHORT_PW2_ABBA_EXACT_FAIL'and summary['requests']==56
assert summary['exact_non_warm_and_warm_outputs_input_cache_MTP']is False
assert summary['mismatches']==strict_differences
assert failure['completed']==labels and 'same-v5 HC changed output/input/cache/MTP evidence'in failure['error']
assert failure['owned_cleanup']['container_already_absent']
for i,r in enumerate(summary['results']):
 assert r['label']==labels[i]and r['rows']==all_native[i]
timing={}
fields=('pp_ms','ttft_ms','tg_ms','tg_native_tps','wall_ms','decode_emission_ms','drain_tail_ms')
for j,plan in enumerate(checks.PLAN):
 if j<2:continue
 values=[x[j]for x in all_native];metrics={}
 for k in fields:
  off=[values[i][k]for i in(0,3)];on=[values[i][k]for i in(1,2)]
  pairs=[]
  for c,n in((0,1),(3,2)):
   a,b=values[c][k],values[n][k]
   pairs.append(dict(control=labels[c],candidate=labels[n],control_value=a,candidate_value=b,
    candidate_minus_control=b-a,candidate_percent=100*(b/a-1)if a else None))
  metrics[k]=dict(OFF=off,ON=on,OFF_mean=statistics.mean(off),ON_mean=statistics.mean(on),pairs=pairs)
  if k!='tg_native_tps':
   assert summary['timings'][plan[0]]['metrics'][k]['OFF']==off and summary['timings'][plan[0]]['metrics'][k]['ON']==on
 timing[plan[0]]=dict(prompt_tokens=plan[2],prompt_read=values[0]['read_n'],output_tokens=len(values[0]['tokens']),
  MTP=[values[0]['accepted'],values[0]['offered']],metrics=metrics)
selected_elf='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
compose='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
selection=read(h/'lease-selection.json');recovery=read(h/'lease-recovery.json');restore_selection=read(run/'lease-restore-selection.json')
assert selection['selected']['ELF']==selected_elf and not selection['automatic_I15_fallback']
assert recovery==dict(actual_ELF=selected_elf,automatic_I15_fallback=False,experiment_success=False,inner_exit=1,selected_compose_sha256=compose,status='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT')
assert restore_selection==dict(automatic_I15_fallback=False,compose_sha256=compose,empty_KFD=True,selected_ELF=selected_elf,selection_unchanged=True)
identities={}
for loc in('harness/lease-before-identity.json','run/lease-before-under-lock.json','run/lease-restored-under-lock.json','harness/lease-restored-identity.json'):
 v=read(RAW/loc);assert v['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'
 assert v['actual_elf']==selected_elf and v['commit']=='9b506394674ac6165c06005c78295221365a50fa'
 assert v['compose_sha256']==compose and v['qualification_sha256']=='b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554'
 assert v['config_sha256']=='b6bc36d5f70912ae91f8358512993d772193fb69316f300f15b295fc568afafc'
 assert v['exact_native_args']and v['exact_control_environment']and v['physical_expert_slots']==checks.SLOTS
 assert v['logical_layers']==48 and v['owners']==4 and not v['loop_adapter']and v['native_MTP_width']==2
 health=v['authenticated_health'];assert health['loaded']and not health['busy']and health['queued']==0
 assert health['authenticated']and health['unauthenticated']==401
 assert all(x['readonly']for x in v['readonly_mounts'])
 identities[loc]=v
assert selected_elf in(run/'restored').read_text()
assert 'Authenticated text smoke passed; unauthenticated API rejected'in(run/'restore.log').read_text()
report=dict(status='ROOT_T1_HC_PW2_ABBA_CORE_REPLAY_PASS_STRICT_WORK_COUNTER_FAIL_RETAINED',
 packet=N,archive_sha256=receipt['sha256'],archive_bytes=receipt['bytes'],archive_files=len(raw_hashes),
 input_manifest_sha256=sha(D/'manifest.json'),preregistered_analysis_policy_sha256=sha(policy_path),
 run_directory=(h/'last-run').read_text().strip(),job_exit=1,lease_exit=1,
 original_harness_status=summary['status'],original_strict_mismatches=strict_differences,
 core_signatures_all_four_exact=True,core_differences=core_differences,executed_work_differences=work_differences,
 counter_differences_are_not_correctness_pass=True,individual_counter_causal_attribution_claim=False,
 replayed_native_requests=protocol_count,native_ELF=rc.ELF,actual_HC_on_four_owners=True,
 no_new_HC_requested_scratch=True,no_global_device_allocation_claim=True,
 source_and_library_evidence=read(run/'prerequisites.json'),
 all_four_native_args_and_control_environment_verified=True,all_four_natural_quit=True,
 performance_scope='two paired fresh processes, OFF/ON/ON/OFF, first two requests excluded; no confidence interval',
 timings=timing,arms=arms,actual_selected_T1_recovery=True,recovery=recovery,recovery_identities=identities,
 clean_of_state_shadow_logits_internal_profiler=True,DECODE_TIMING=True,
 full_PW2_hidden_state_qualified=False,AgentOps_qualified=False,long_context_256K_qualified=False,
 production_promoted=False,selected_production_ELF=selected_elf,
 next_if_gain=policy['required_next_if_gain'],raw_files=raw_hashes)
out=A/(N+'-root-analysis.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),native_requests=protocol_count,
 strict_work_mismatches=len(strict_differences),core_mismatches=len(core_differences),
 selected_T1_recovered=True,short_PP=[
 dict(tag=t,OFF_ms=timing[t]['metrics']['pp_ms']['OFF_mean'],ON_ms=timing[t]['metrics']['pp_ms']['ON_mean'],
 pairs_percent=[x['candidate_percent']for x in timing[t]['metrics']['pp_ms']['pairs']])
 for t in('coding-C04-512','coding-C01-256','append-32','append-97','append-141','append-405','append-512','append-4096','cold-16384-fallback')])))

