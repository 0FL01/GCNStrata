#!/usr/bin/env python3
"""Independent root raw-wire/identity replay of fresh-process KNOWN_PP4 ABBA."""
from pathlib import Path
import hashlib,json,math,statistics,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-known-pp4-native-abba-v3';D=A/N;RAW=A/(N+'-raw');run=RAW/'run';h=RAW/'harness'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return[json.loads(x)for x in Path(p).read_text().splitlines()if x]
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
assert not sys.flags.optimize
receipt=read(A/(N+'-archive-receipt.json'));archive=A/(N+'-receipts.tar.gz')
assert receipt['sha256']==sha(archive)=='58ba714ce687cc133fcbcb059971659a511f344963d123689933378286db151d'
assert archive.stat().st_size==receipt['bytes']==1728253 and receipt['files']==247
assert receipt['job_exit']==receipt['lease_exit']=='0'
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
manifest=read(D/'manifest.json')
assert sha(h/'manifest.json')==sha(D/'manifest.json')=='887adf05d12fedcd44ab479a17a7d9f0016c06ebd98300c24e541ce1e68bf681'
for n,pin in manifest['files'].items():assert sha(h/n)==sha(D/n)==pin,n
assert len(manifest['files'])==91
assert all((h/n).read_text().strip()=='0'for n in('job.exit','lease.exit'))
assert sha(A/(N+'-root-review.json'))=='12275d8dcf300767f6241d16b595d6cebaf392524c530b5c81b4ef61ffaf6579'
sys.path.insert(0,str(D));import checks,protocol,runtime as rc,driver
assert rc.ELF=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
assert rc.metadata()['status']=='CANONICAL_SELECTED_V4_SOURCE_METADATA_PASS'
assert read(run/'prerequisites.json')['canonical_build_libraries']==rc.BUILD['complete_static_libraries']
CORE=('tag','n','cap','ckpt','input_ids_sha256','tokens','text','finish','resume','reused','read_n','accepted','offered','chunk','pp_progress')
WORK=('cache_hits','cache_lookups','ram_blobs','file_blobs','file_MB','offloaded','experts_streamed')
assert CORE==checks.SIG and WORK==checks.PHYSICAL
fixture=read(D/'prompt-ids.json');native_args=read(D/'native-args.json');summary=read(run/'summary.json')
assert summary['status']=='T1_KNOWN_PP4_CLEAN_ABBA_LOGICAL_EXACT_PASS'and summary['requests']==36
assert summary['fresh_native_processes']==8 and not summary['mismatches']and not(run/'failure.json').exists()
assert summary['timings']==driver.timing(summary['results'])
logical_differences,work_differences=driver.compare(summary['results'])
assert not logical_differences and work_differences==summary['physical_accounting_deltas']
labels=['00-C0','01-N1','02-N1','03-C0'];processes=[];count=0;cids=set();base_env=None;all_rows={}
for index,label in enumerate(labels):
 arm=rc.ARMS[index];assert summary['results'][index]['label']==label
 for subindex,suite in enumerate(checks.SUITES):
  out=run/label/f'{subindex:02d}-{suite}';plan=checks.PLANS[suite]
  native=rows(out/'requests.jsonl');inputs=rows(out/'inputs.jsonl');wire=rows(out/'protocol.jsonl')
  evidence=checks.validate(out,arm,suite);assert evidence==read(out/'runtime-evidence.json')
  sr=summary['results'][index]['processes'][suite];assert sr['rows']==native and sr['evidence']==evidence
  identity=read(out/'identity.json');assert identity['elf']==rc.ELF and identity['host_pid']>1
  cid=identity['container_id'];assert cid==(out/'container.cid').read_text().strip()and cid not in cids;cids.add(cid)
  command=read(out/'command.json');configuration=read(out/'configuration.json')
  assert command[command.index('--entrypoint')+3:]==['--serve']+native_args
  assert configuration['inference_args']==native_args and not configuration['loop_adapter']
  assert configuration['stock_T1']and configuration['PW2']and not configuration['reserves_changed']
  assert '--loop-adapter'not in command and '--prefill-pipe'not in command and '--no-prefill-borrow'in command
  assert str(rc.BINARY)+':/stock-t1-engine:ro'in command
  actual_env=read(out/'runtime-environment.json');env=rc.controls(command)
  assert env==actual_env['controlled']==configuration['controlled_native_env']
  expected={k:v for k,v in rc.flags(arm).items()if k.startswith(rc.PREFIXES)}
  expected['HIP_VISIBLE_DEVICES']='0,1,2,3';assert env==expected
  assert not any(k in env for k in rc.FORBIDDEN)and not any(k.startswith('STRATA_STATE_HASH')for k in env)
  invariant=dict(env);assert invariant.pop(rc.FLAG)==('1'if arm=='N1'else'0')
  if base_env is None:base_env=invariant
  else:assert invariant==base_env
  info={}
  for x in wire:
   if x['tag']is None and x['line'].startswith('INFO '):info.update(v.split('=',1)for v in x['line'].split()[1:]if '='in v)
  assert info==read(out/'info.json')and 'loop_passes'not in info
  for k,v in dict(context='393216',kv='int8',kv_resident='32768',spec='6',mtp_max='2',lookup='0',prefill_cap='4096',prefill_stages='4',prefill_pipe='0',expert_slots='15944').items():assert info[k]==v
  quit=read(out/'protocol-pass.json');assert quit['natural_quit']and quit['natural_eof']and quit['quit_exit']==0
  assert quit['suite']==suite and quit['requests']==len(plan)and not(out/'failure.json').exists()
  compact=[]
  for j,(r,inp)in enumerate(zip(native,inputs)):
   tag,key,n,cap,ckpt=plan[j];ids=fixture[key][:n]
   assert inp['ids']==ids and inp['n']==n and inp['cap']==cap and inp['ckpt']==ckpt and inp['suite']==suite
   assert inp['options']=='seed=12345 temperature=0 penalty_last_n=128 penalty_repeat=1.08 spec_min_p=0'
   pin=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
   assert pin==inp['ids_sha256']==r['input_ids_sha256']
   events=[x for x in wire if x['tag']==tag];it=iter(events)
   def take():
    e=next(it);return e['t'],e['line'].split()
   parsed=protocol.receive(take,n,cap);assert list(it)==[]
   for k,v in parsed.items():
    if k not in('first_monotonic','last_monotonic','done_monotonic'):assert r[k]==v,(label,suite,tag,k)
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
   compact.append(dict(tag=tag,input_tokens=n,prompt_read=r['read_n'],output_tokens=len(r['tokens']),
    input_ids_sha256=pin,output_ids_sha256=digest(r['tokens']),text_sha256=hashlib.sha256(r['text'].encode()).hexdigest(),
    core_signature_sha256=digest({k:r[k]for k in CORE}),MTP=[r['accepted'],r['offered']],
    executed_work={k:r[k]for k in WORK},pp_progress=r['pp_progress']))
   count+=1
  mem=rows(out/'resources.jsonl');assert len(mem)==len(plan)+1
  assert [x['tag']for x in mem]==['READY']+[p[0]for p in plan]
  assert all(x['boundary_only']and x['not_peak']and x['kfd_pid']==identity['host_pid']for x in mem)
  mins={c:min((x['gpus'][c]['mem_info_vram_total']-x['gpus'][c]['mem_info_vram_used'])/2**20 for x in mem)for c in mem[0]['gpus']}
  all_rows[label,suite]=native
  processes.append(dict(label=label,suite=suite,KNOWN_PP4=arm=='N1',actual_ELF=identity['elf'],container_id=cid,
   requests=compact,actual_known=evidence['known_PP4_dispatch'],actual_PW2=evidence['PW2_decode_dispatch'],
   owner_slots=evidence['owner_slots'],boundary_min_free_MiB=mins,peak_memory_claim=False,natural_quit=True))
assert count==36 and len(cids)==8
for suite in checks.SUITES:
 reference=[{k:r[k]for k in CORE}for r in all_rows[labels[0],suite]]
 for label in labels[1:]:assert reference==[{k:r[k]for k in CORE}for r in all_rows[label,suite]]
timings={}
for suite in checks.SUITES:
 timings[suite]={}
 for j,plan in enumerate(checks.PLANS[suite]):
  if j<2:continue
  values=[all_rows[label,suite][j]for label in labels];metrics={}
  for key in ('pp_ms','ttft_ms','tg_ms','tg_native_tps','wall_ms','decode_emission_ms','drain_tail_ms'):
   off=[values[i][key]for i in(0,3)];on=[values[i][key]for i in(1,2)]
   pairs=[dict(control=labels[c],candidate=labels[n],control_value=values[c][key],candidate_value=values[n][key],
    candidate_minus_control=values[n][key]-values[c][key],candidate_percent=100*(values[n][key]/values[c][key]-1)if values[c][key]else None)for c,n in((0,1),(3,2))]
   metrics[key]=dict(OFF=off,ON=on,OFF_mean=statistics.mean(off),ON_mean=statistics.mean(on),pairs=pairs)
   if key!='tg_native_tps':
    old=summary['timings'][suite][plan[0]]['metrics'][key];assert old['OFF']==off and old['ON']==on
  timings[suite][plan[0]]=dict(prompt_tokens=plan[2],prompt_read=values[0]['read_n'],output_tokens=len(values[0]['tokens']),
   MTP=[values[0]['accepted'],values[0]['offered']],metrics=metrics)
compose='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
selection=read(h/'lease-selection.json');recovery=read(h/'lease-recovery.json')
assert selection['selected']['ELF']==rc.ELF and not selection['automatic_I15_fallback']
assert recovery==dict(actual_ELF=rc.ELF,automatic_I15_fallback=False,experiment_success=True,inner_exit=0,
 selected_compose_sha256=compose,status='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT')
assert read(run/'lease-restore-selection.json')==dict(automatic_I15_fallback=False,compose_sha256=compose,
 empty_KFD=True,selected_ELF=rc.ELF,selection_unchanged=True)
identities={}
for loc in('harness/lease-before-identity.json','run/lease-before-under-lock.json','run/lease-restored-under-lock.json','harness/lease-restored-identity.json'):
 v=read(RAW/loc);assert v['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'
 assert v['actual_elf']==rc.ELF and v['commit']==rc.COMMIT
 assert v['compose_sha256']==compose and v['qualification_sha256']=='b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554'
 assert v['config_sha256']=='b6bc36d5f70912ae91f8358512993d772193fb69316f300f15b295fc568afafc'
 assert v['exact_native_args']and v['exact_control_environment']and v['physical_expert_slots']==checks.SLOTS
 assert v['logical_layers']==48 and v['owners']==4 and not v['loop_adapter']and v['native_MTP_width']==2
 health=v['authenticated_health'];assert health['loaded']and not health['busy']and health['queued']==0
 assert health['authenticated']and health['unauthenticated']==401
 assert all(x['readonly']for x in v['readonly_mounts']);identities[loc]=v
assert rc.ELF in(run/'restored').read_text()
assert 'Authenticated text smoke passed; unauthenticated API rejected'in(run/'restore.log').read_text()
report=dict(status='ROOT_T1_KNOWN_PP4_NATIVE_ABBA_LOGICAL_EXACT_AND_SHORT_PP_GAIN',packet=N,
 archive_sha256=receipt['sha256'],archive_bytes=receipt['bytes'],archive_files=len(raw_hashes),
 input_manifest_sha256=sha(D/'manifest.json'),run_directory=(h/'last-run').read_text().strip(),job_exit=0,lease_exit=0,
 replayed_native_requests=count,fresh_processes=len(cids),actual_ELF=rc.ELF,commit=rc.COMMIT,
 logical_fields=list(CORE),logical_differences=[],physical_fields=list(WORK),physical_work_differences=work_differences,
 physical_work_not_cross_arm_exact_gate=True,individual_counter_causal_attribution_claim=False,
 all_native_args_actual_env_INFO_and_frozen_source_build_verified=True,
 performance_scope='two paired fresh processes per fixture, OFF/ON/ON/OFF, two warm requests excluded; no confidence interval',
 timings=timings,processes=processes,actual_selected_T1_recovery=True,recovery=recovery,recovery_identities=identities,
 actual_known_width=6,actual_KNOWN_positive_ranges=[[6749,6811],[6812,6839]],
 positive32_no_streamed_experts=True,negative97_bulk_fallback_verified=True,
 new_kernel_or_precision_or_CPU_grouping_change=False,clean_of_state_shadow_logits_internal_profiler=True,DECODE_TIMING=True,
 hidden_state_qualified=False,partial_known_STOP_qualified=False,AgentOps_qualified=False,long_context_256K_qualified=False,
 production_promoted=False,next=['Known-prefill owner state and MTP commit/rollback parity','Witness partial known segment STOP/drain/reset/remount',
 '256K unchanged fallback and authenticated frozen AgentOps qualification'],raw_files=raw_hashes)
out=A/(N+'-root-analysis.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),native_requests=count,fresh_processes=len(cids),
 selected_T1_recovered=True,timings={suite:{tag:{k:[v['metrics'][k]['OFF_mean'],v['metrics'][k]['ON_mean']]for k in('pp_ms','ttft_ms','tg_ms','wall_ms')}
 for tag,v in tests.items()}for suite,tests in timings.items()})))
