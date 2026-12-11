#!/usr/bin/env python3
"""Independent NC-only raw replay of HC clean ABBA; never launches hardware.

Original strict FAIL stays FAIL. A separately preregistered logical/protocol
scope is evaluated without treating asynchronous work counters as state.
"""
from pathlib import Path
import argparse,collections,hashlib,json,math,re,statistics,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
NAME='t1-hc-short-pw2-abba-v2';RAW=A/(NAME+'-raw');H=RAW/'harness';RUN=RAW/'run';PACKET=A/NAME
POLICY=A/'t1_hc_pw2_abba_root_analysis_policy_v1.json'
POLICY_SHA='b61043430c6a027ec9e2aec83c179d3730a43739c8a64b4a7ff5f0cd02eb2e2a'
MANIFEST='4fce4bfd1c7043b11bfec10d8af0033bbc7d1da27744073087295b9c09837b34'
ARCHIVE='8dbf2138b374923b4378f106eb9641b7aec1e29f67ea5371fb8a85caf6034070'
ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
SELECTED='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
EXPERT_SOURCE=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204/src/core/expert_source.cpp')
EXPERT_SHA='2f46fd0ab6f7644aa2f1007ae94fe727b807eba5150eade9d41e121319f66643'
LABELS=['00-C0','01-N1','02-N1','03-C0'];FACTORS=(20,26,26,24)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return[json.loads(s)for s in Path(p).read_text().splitlines()if s]
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def blob(x):return(json.dumps(x,indent=2,sort_keys=True)+'\n').encode()
def section(log,tag):
 a='T1_REQUEST_START '+tag+'\n';b='T1_REQUEST_END '+tag+'\n';assert log.count(a)==log.count(b)==1
 start=log.index(a);return log[start:log.index(b,start)]
def decode_done(messages,row):
 seq=[x for x in messages if x.get('tag')==row['tag']and x.get('line')];words=[x['line'].split()for x in seq]
 token_messages=[x for x in seq if x['line'].startswith('T ')];tokens=[int(x['line'].split()[1])for x in token_messages]
 assert tokens==row['tokens']and len(tokens)<=row['cap']and all(0<=t<248320 for t in tokens)
 done=[x for x in seq if x['line'].startswith('DONE ')];assert len(done)==1;d=done[0]['line'].split();assert len(d)==18
 resume=[int(x[1])for x in words if x[0]=='RESUME'];reuse=[int(x[1])for x in words if x[0]=='REUSED']
 assert resume==reuse==[row['resume']]==[int(d[8])]
 assert int(d[1])==len(tokens)and int(d[2])==row['n']and d[5]==row['finish']
 values=dict(pp_ms=float(d[3]),tg_ms=float(d[4]),accepted=int(d[6]),offered=int(d[7]),cache_hits=int(d[9]),
  cache_lookups=int(d[10]),ram_blobs=int(d[11]),file_blobs=int(d[12]),file_MB=float(d[13]),read_n=int(d[14]),offloaded=int(d[15]))
 values.update({k:int(v)for k,v in(x.split('=',1)for x in d[16:])})
 for k,v in values.items():assert row[k]==v,(row['tag'],k)
 pp=[[int(x[1]),int(x[2])]for x in words if x[0]=='PP'];assert pp==row['pp_progress']
 assert row['read_n']==row['n']-row['resume']and 0<=row['accepted']<=row['offered']
 assert row['finish']in('stop','length')and(row['finish']!='length'or len(tokens)==row['cap'])
 assert row['tg_native_tps']==1000*len(tokens)/row['tg_ms']
 first,last,end=token_messages[0]['t'],token_messages[-1]['t'],done[0]['t']
 assert row['decode_emission_ms']==1000*(last-first)and row['drain_tail_ms']==1000*(end-last)
 assert math.isclose(first-row['ttft_ms']/1000,end-row['wall_ms']/1000,rel_tol=0,abs_tol=1e-9)
 assert row['times_ns']['first_T']==token_messages[0]['clocks']['monotonic_ns']
 assert row['times_ns']['last_T']==token_messages[-1]['clocks']['monotonic_ns']
 assert row['times_ns']['DONE']==done[0]['clocks']['monotonic_ns']
 return dict(tag=row['tag'],tokens=len(tokens),DONE_fields=len(d),input_read=row['read_n'],MTP=[row['accepted'],row['offered']])
def hc_independent(log,rows,on):
 names=('HC_N4_SHORT_PREPARE','HC_N4_T1_PREPARE','HC_N4_T1_RELEASE','HC_N4_SHORT')
 groups={n:[dict(re.findall(r'(\w+)=([^\s]+)',x))for x in log.splitlines()if x.startswith(n+' ')]for n in names}
 assert 'HC_N4_ALLOC'not in log
 if not on:
  assert not any(groups.values());return dict(enabled=False,HC_dispatch_absent=True)
 expected=collections.Counter()
 for row in rows:
  before=row['resume']
  for after,total in row['pp_progress']:
   n=after-before;assert total==row['n']and n>0
   if n>64:expected[n if n<=512 else 0]+=1
   before=after
 assert dict(expected)=={0:9,240:3,184:1,96:1,140:1,404:1,511:1}
 for name in names[:3]:
  assert len(groups[name])==4 and sorted(int(x['owner'])for x in groups[name])==list(range(4))
 for x in groups['HC_N4_T1_PREPARE']:
  assert x['layers']==('0:10','10:23','23:36','36:48')[int(x['owner'])]
  assert x['tmax']=='4096'and x['requested_device_bytes']=='0'and x['all_owner_drain']=='1'
 for x in groups['HC_N4_SHORT_PREPARE']:
  assert x['enabled']==x['supported']==x['direct']=='1'and x['shadow']=='0'
  assert x['scratch']=='call_scoped_lo'and x['requested_device_bytes']=='0'and x['max_t']=='512'
 for x in groups['HC_N4_T1_RELEASE']:assert x['drained_runs']=='12'and x['requested_device_bytes']=='0'
 parsed=[{k:int(v)for k,v in x.items()}for x in groups['HC_N4_SHORT']]
 actual={(x['owner'],x['T']):x for x in parsed};assert len(actual)==len(parsed)==28
 for owner,factor in enumerate(FACTORS):
  for t,batches in expected.items():
   x=actual[owner,t];assert x['calls']==factor*batches and x['shadow']==x['words']==x['requested_device_bytes']==0
   assert x['takes']==x['direct_takes']==(x['calls']if t else 0)
   assert x['fallback']==(x['calls']if t==0 else 0)
 return dict(enabled=True,short_T=sorted(t for t in expected if t),actual_short_batches=8,actual_large_fallback_batches=9,
  actual_prefill_requests=12,owner_call_factors=list(FACTORS),direct_takes=sum(x['takes']for x in parsed),
  fallback_calls=sum(x['fallback']for x in parsed),counters=parsed,all_owners_released_after_drain=True,
  requested_HC_device_bytes=0,SHADOW_words=0,global_peak_or_no_allocation_claim=False)
def metrics(all_rows,policy):
 result={};pairs=policy['comparison_pairs']
 for i,base in enumerate(all_rows[0]):
  if i in policy['warmup_indices_excluded_from_timing_summary']:continue
  rs=[rows[i]for rows in all_rows];entry={}
  for field in('pp_ms','ttft_ms','tg_ms','tg_native_tps','wall_ms','decode_emission_ms','drain_tail_ms'):
   values=[r[field]for r in rs];off=[values[i]for i in(0,3)];on=[values[i]for i in(1,2)]
   entry[field]=dict(values=values,OFF_mean=statistics.mean(off),ON_mean=statistics.mean(on),
    mean_delta=statistics.mean(on)-statistics.mean(off),mean_percent=100*(statistics.mean(on)/statistics.mean(off)-1)if statistics.mean(off)>0 else None,
    pairs=[dict(control=LABELS[c],candidate=LABELS[n],OFF=values[c],ON=values[n],delta=values[n]-values[c],
     percent=100*(values[n]/values[c]-1)if values[c]>0 else None)for c,n in pairs])
  result[base['tag']]=dict(input_tokens=base['n'],prompt_read=base['read_n'],output_tokens=len(base['tokens']),
   actual_PP_parts=base['pp_progress'],HC_short_dispatch_possible=base['tag']in('coding-C04-512','coding-C01-256','append-97','append-141','append-405','append-512','snapshot-detour'),
   metrics=entry)
 return result
def main():
 assert sha(POLICY)==POLICY_SHA;policy=read(POLICY)
 assert policy['status']=='PREREGISTERED_ROOT_ANALYSIS_BEFORE_FOUR_ARM_RESULT'and policy['packet']==NAME
 assert policy['manifest_sha256']==sha(H/'manifest.json')==sha(PACKET/'manifest.json')==MANIFEST
 manifest=read(H/'manifest.json');assert manifest['frozen']and manifest['schema']==NAME
 launcher=A/'launch_t1_packet.py';collector=A/'collect_t1_packet.py'
 assert sha(launcher)=='453d493c78a7dc115ac25dc4a095c8e141179ab252eb13a01bb4c6be97163719'
 assert sha(collector)=='2202729fab4f20cbdf9de8800dc3a487196bcd2d66ca4a48465407f060020d02'
 assert "t.extractall(D,filter='data')"in launcher.read_text()and"t.extractall(out,filter='data')"in collector.read_text()
 staged_mode_changes=[]
 for n,pin in manifest['files'].items():
  assert sha(H/n)==sha(PACKET/n)==pin and oct((PACKET/n).stat().st_mode&0o777)==manifest['modes'][n],n
  ti=tarfile.TarInfo(n);ti.type=tarfile.REGTYPE;ti.mode=int(manifest['modes'][n],8)
  expected_mode=tarfile.data_filter(ti,str(H)).mode
  assert (H/n).stat().st_mode&0o777==expected_mode,n
  if expected_mode!=ti.mode:staged_mode_changes.append(dict(path=n,NC_input_mode=oct(ti.mode),staged_mode=oct(expected_mode)))
 archive=A/(NAME+'-receipts.tar.gz');a=read(A/(NAME+'-archive-receipt.json'))
 assert sha(archive)==a['sha256']==ARCHIVE and archive.stat().st_size==a['bytes']==1018492
 files={str(p.relative_to(RAW)):sha(p)for p in sorted(RAW.rglob('*'))if p.is_file()};assert len(files)==a['files']==166
 assert all(not(RAW/n).is_symlink()for n in files)
 seen=set();collection_mode_changes=[]
 with tarfile.open(archive,'r:gz')as t:
  for m in t:
   assert m.isfile()and m.name not in seen and m.name in files and not Path(m.name).is_absolute()and '..'not in Path(m.name).parts
   expected_mode=tarfile.data_filter(m,str(RAW)).mode
   assert t.extractfile(m).read()==(RAW/m.name).read_bytes()and expected_mode==(RAW/m.name).stat().st_mode&0o777,m.name
   if expected_mode!=m.mode:collection_mode_changes.append(dict(path=m.name,remote_tar_mode=oct(m.mode),NC_collected_mode=oct(expected_mode)))
   seen.add(m.name)
 assert seen==set(files)
 assert (H/'job.exit').read_text().strip()==(H/'lease.exit').read_text().strip()==a['job_exit']==a['lease_exit']=='1'
 sys.path.insert(0,str(H));import checks,protocol,runtime,hc_evidence
 # All imported modules have been reviewed; imports only define helpers/read local pinned JSON.
 summary=read(RUN/'summary.json');failure=read(RUN/'failure.json')
 assert summary['status']=='T1_HC_SHORT_PW2_ABBA_EXACT_FAIL'and summary['exact_non_warm_and_warm_outputs_input_cache_MTP']is False
 assert failure['completed']==summary['labels']==LABELS and 'same-v5 HC changed output/input/cache/MTP evidence'in failure['error']
 assert summary['ELF']==ELF and summary['requests']==56
 all_rows=[];arms=[];input_files=[];envs=[];commands=[];pids=[]
 fixture=read(H/'prompt-ids.json');base_args=read(H/'native-args.json');config_env=read(H/'env.json')
 for index,label in enumerate(LABELS):
  out=RUN/label/'00-T1';arm=label.split('-')[1];on=arm=='N1';rows=records(out/'requests.jsonl');inputs=records(out/'inputs.jsonl')
  messages=records(out/'protocol.jsonl');log=(out/'engine.log').read_text();ident=read(out/'identity.json');info=read(out/'info.json')
  command=read(out/'command.json');configuration=read(out/'configuration.json');actual=read(out/'runtime-environment.json')
  assert ident['elf']==ELF and ident['container_id']==(out/'container.cid').read_text().strip()and ident['host_pid']>0
  assert len(ident['container_id'])==64;owner=read(out/'container-owner.json')
  assert command[command.index('--name')+1]==owner['name']and label in owner['label']
  assert configuration['inference_args']==base_args==command[command.index('--entrypoint')+4:]
  assert runtime.controls(command)==configuration['controlled_native_env']==actual['controlled']
  expected={k:v for k,v in config_env.items()if k.startswith(runtime.PREFIXES)}
  expected.update({k:'1'if on else'0'for k in runtime.HC_FLAGS});expected['HIP_VISIBLE_DEVICES']='0,1,2,3'
  assert actual['controlled']==expected and not any(k in actual['controlled']for k in runtime.FORBIDDEN)
  assert not any(k.startswith('STRATA_STATE_HASH')for k in actual['controlled'])
  assert info['expert_slots']=='15944'and info['prefill_cap']=='4096'and info['prefill_pipe']=='0'and info['spec']=='6'and info['mtp_max']=='2'
  assert info['context']=='393216'and info['kv_resident']=='32768'and info['kv']=='int8'
  evidence=checks.validate(out,arm);assert evidence==read(out/'runtime-evidence.json')
  quit=read(out/'protocol-pass.json');assert quit['requests']==14 and quit['natural_quit']and quit['natural_eof']and quit['quit_exit']==0
  assert len(rows)==len(inputs)==14 and [r['warmup']for r in rows]==[True,True]+[False]*12
  reparsed=[]
  for r,inp in zip(rows,inputs):
   ids=fixture[r['input_case']][:r['n']]
   assert ids==inp['ids']and inp['ids_sha256']==r['input_ids_sha256']==hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
   assert inp['options']=='seed=12345 temperature=0 penalty_last_n=128 penalty_repeat=1.08 spec_min_p=0'
   reparsed.append(decode_done(messages,r))
   seq=iter(x for x in messages if x.get('tag')==r['tag']and x.get('line'))
   parsed=protocol.receive(lambda:(lambda x:(x['t'],x['line'].split()))(next(seq)),r['n'],r['cap'])
   for k,v in parsed.items():
    if not k.endswith('_monotonic'):assert r[k]==v,(label,r['tag'],k)
  hc=hc_independent(log,rows,on)
  if on:assert hc['direct_takes']==evidence['HC']['short_direct_takes']==768
  memory=records(out/'resources.jsonl');assert len(memory)==15 and [x['tag']for x in memory]==['READY']+[r['tag']for r in rows]
  for x in memory:
   assert x['kfd_pid']==ident['host_pid']and x['boundary_only']and x['not_peak']and set(x['gpus'])=={'card1','card2','card3','card4'}
   assert all(0<v['mem_info_vram_used']<v['mem_info_vram_total']for v in x['gpus'].values())
  ledger={card:dict(ready_bytes=memory[0]['gpus'][card]['mem_info_vram_used'],
   minimum_sampled_bytes=min(x['gpus'][card]['mem_info_vram_used']for x in memory),
   maximum_sampled_bytes=max(x['gpus'][card]['mem_info_vram_used']for x in memory),
   minimum_sampled_free_bytes=min(x['gpus'][card]['mem_info_vram_total']-x['gpus'][card]['mem_info_vram_used']for x in memory))for card in memory[0]['gpus']}
  assert summary['results'][index]['rows']==rows and summary['results'][index]['evidence']==evidence
  all_rows.append(rows);input_files.append(sha(out/'inputs.jsonl'));envs.append(actual['controlled']);commands.append(command);pids.append(ident['host_pid'])
  arms.append(dict(label=label,ELF=ident['elf'],native_requests=14,natural_QUIT_and_EOF=True,HC=hc,
   native_PROTOCOL_replay=reparsed,owner_slots=evidence['owner_slots'],resource_ledger_boundary_not_peak=ledger,
   decode_dispatch=evidence['PW2_dispatch'],parked_remount_read=evidence['remount_read']))
 assert len(set(input_files))==1 and len(set(pids))==4
 for env in envs[1:]:assert{k:v for k,v in env.items()if k not in runtime.HC_FLAGS}=={k:v for k,v in envs[0].items()if k not in runtime.HC_FLAGS}
 core=policy['core_signature_fields'];work=policy['executed_work_fields_retained_separately'];core_diffs=[];work_diffs=[];strict=[]
 assert set(core)|set(work)==set(checks.SIG)and not(set(core)&set(work))
 for label,rows in zip(LABELS[1:],all_rows[1:]):
  for a,b in zip(all_rows[0],rows):
   for k in checks.SIG:
    if a[k]!=b[k]:
     item=dict(label=label,tag=a['tag'],field=k,OFF=a[k],candidate=b[k]);strict.append(item)
     (core_diffs if k in core else work_diffs).append(item)
 assert strict==summary['mismatches']and not core_diffs and len(work_diffs)==20
 assert set(x['field']for x in work_diffs)=={'cache_hits','cache_lookups'}and any(x['label']=='03-C0'for x in work_diffs)
 assert sha(EXPERT_SOURCE)==EXPERT_SHA
 source=H/'source/src/program/generate.cpp';s=source.read_text();expert=EXPERT_SOURCE.read_text()
 for t in('const int64_t decode_hits0 = drive.d.cache_hits;', 'const int64_t decode_look0 = drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused;',
          'if ((doomed && !pump0(D)) || !pump0(A) || !pump0(B))', 'const int64_t req_hits = drive.d.cache_hits - decode_hits0;'):
  assert t in s,t
 assert 'if (kind[i] == 0) ++d.cache_hits;'in expert and '++d.cache_refused;'in expert
 pins=read(H/'t1-lease-pins.json');assert pins['selected']['ELF']==SELECTED and not pins['automatic_I15_fallback']
 recovery=read(H/'lease-recovery.json');restore=read(RUN/'lease-restore-selection.json')
 assert recovery['status']=='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT'and recovery['actual_ELF']==SELECTED
 assert recovery['experiment_success']is False and recovery['inner_exit']==1 and recovery['automatic_I15_fallback']is False
 assert restore['empty_KFD']and restore['selection_unchanged']and restore['selected_ELF']==SELECTED and not restore['automatic_I15_fallback']
 identities={}
 for rel in('harness/lease-before-identity.json','run/lease-before-under-lock.json','run/lease-restored-under-lock.json','harness/lease-restored-identity.json'):
  x=read(RAW/rel);assert x['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'and x['actual_elf']==SELECTED
  assert x['commit']==pins['selected']['commit']and x['release']==pins['selected']['release']
  for k in('compose_sha256','config_sha256','qualification_sha256'):assert x[k]==pins['selected'][k]
  health=x['authenticated_health'];assert health['authenticated']and health['unauthenticated']==401 and health['loaded']and not health['busy']and health['queued']==0
  assert x['exact_native_args']and x['exact_control_environment']and x['logical_layers']==48 and x['owners']==4 and not x['loop_adapter']
  identities[rel]=dict(sha256=sha(RAW/rel),kfd_pid=x['kfd_pid'],ELF=x['actual_elf'],authenticated_idle=True)
 assert identities['run/lease-before-under-lock.json']['kfd_pid']!=identities['run/lease-restored-under-lock.json']['kfd_pid']
 assert 'Authenticated text smoke passed; unauthenticated API rejected'in(RUN/'restore.log').read_text()
 timings=metrics(all_rows,policy)
 return dict(status='INDEPENDENT_HC_PW2_ABBA_LOGICAL_PROTOCOL_REPLAY_PASS_STRICT_FAIL_PRESERVED',packet=NAME,
  analysis_policy_sha256=POLICY_SHA,analysis_policy_status=policy['status'],manifest_sha256=MANIFEST,
  archive_sha256=ARCHIVE,archive_bytes=1018492,archive_regular_files=166,frozen_payloads_verified=len(manifest['files']),
  stage_mode_normalization=dict(policy='actual launch and collection use tarfile.extractall(filter=data)',
   launcher_sha256=sha(launcher),collector_sha256=sha(collector),changes=staged_mode_changes,collection_changes=collection_mode_changes,
   file_bytes_and_hash_guards_unchanged=True,source_modes_checked_against_NC_input_then_expected_staged_mode=True),
  original_strict_result=summary['status'],original_job_exit=1,original_lease_exit=1,original_strict_mismatches=strict,
  preserved_failure_sha256=sha(RUN/'failure.json'),scoped_core_fields=core,core_mismatches=core_diffs,
  core_exact_all_four=True,all_56_native_requests_replayed=True,full_input_IDs_byte_identical_across_arms=True,
  work_counter_fields=work,work_counter_differences=work_diffs,OFF_repeat_also_has_work_differences=True,
  counter_source=dict(generate_sha256=sha(source),expert_source_sha256=EXPERT_SHA,
   snapshots='generate.cpp:16539-16565: counter baseline starts after PP',
   speculative_service='generate.cpp:16898-16940,17175-17188: doomed work is served, committed model state is rewound',
   increments='expert_source.cpp:4070-4081: cache hit/refused counts increment while expert jobs are served',
   DONE='generate.cpp:17821-17837: request counter deltas, prompt chunk/streamed remain separate',
   inference='Source supports path-dependent physical-work accounting. No direct causal launch trace or authoritative hidden-state observation is present in this clean run.'),
  arms=arms,pairs=policy['comparison_pairs'],timings=timings,warmup_excluded=[0,1],
  performance_scope='Two paired repeats, descriptive only; no confidence interval, no sum of overlapping CPU/GPU waits.',
  restored_selected_T1=dict(recovery=recovery,restore_selection=restore,identities=identities),
  known_limitations=['No hidden-state hashes, shadow arithmetic, partial STOP or256K in this clean run.',
   'No frozen AgentOps task execution or tests-pass gate in this native screen.',
   'Zero HC requested scratch is an actual component counter; VRAM samples are request boundaries, not peaks or a global no-allocation proof.',
   'Original strict FAIL remains unchanged; scoped replay does not relabel the frozen run.'],
  HC_production_qualification=False,full_PW2_HC_state_qualification=False,AgentOps_qualification=False,
  prior_production_selection_unchanged=True,raw_files=files,reviewer_hardware_MI50_HTTP_build_or_runtime_actions=False)
def markdown(report):
 lines=['# Независимое HC PW2 ABBA v2 review','','**TL;DR:** все56 запросов совпали по заранее выделенному logical/protocol oracle. Исходный строгий FAIL сохранён:20 различий cache_hits/lookups, включая два OFF-повтора.','',
  '## Что проверено','',
  'Архив8dbf2138…:1,018,492B/166files; все frozen payloads, native DONE/T/PP, полные input IDs, finish/MTP/reuse/chunk/streamed, actual env/ELF и четыре независимых процесса сверены. Job1/lease1 остаются исходным результатом.','',
  'HC ON: на каждом из4owners фактически вызван direct путь для T96/140/184/240/404/511. За arm768direct calls и864fallback calls,12drained Prefill requests. HC scratch requested_device_bytes=0; SHADOW/state profiler отсутствуют. OFF не имеет HC dispatch.','',
  '## Две пары, без warmup','',
  'Значения ниже — ON−OFF; отрицательное время означает сокращение. Это два наблюдения, не доверительный интервал. PP и decode не суммируются как независимые устранимые затраты.','']
 for tag in('coding-C04-512','coding-C01-256','append-97','append-141','append-405','append-512','append-4096','snapshot-remount','cold-16384-fallback'):
  x=report['timings'][tag]['metrics'];pp=x['pp_ms'];tt=x['ttft_ms'];tg=x['tg_ms'];wall=x['wall_ms']
  def pair(v):return'/'.join(f'{z["delta"]:+.3f}'for z in v['pairs'])
  lines.append(f'- {tag}: PP{pair(pp)}ms; TTFT{pair(tt)}ms; nativeTG{pair(tg)}ms; wall{pair(wall)}ms. Средний PP{pp["OFF_mean"]:.2f}→{pp["ON_mean"]:.2f}ms ({pp["mean_percent"]:+.3f}%).')
 lines+=['','## Граница вывода','',
  'Повторяемый локальный PP выигрыш есть на коротких batched prompt частях; величина обычно около50–70ms. Decode control не показывает устойчивого улучшения в обеих парах. На длинном fallback эффект отсутствует на фоне вариации.','',
  'cache_hits/lookups увеличиваются по фактически обслуженным expert jobs, включая работу speculative/doomed ветвей. Snapshot/rollback восстанавливают model state; эти accumulators не являются committed state. Clean run сам по себе не доказывает hidden-state equality, поэтому scoped core PASS не заменяет state/STOP/256K/AgentOps qualification.','',
  'Штатное recovery подтверждено до/после и подgpu.lock: selected commit9b506394, ELF404b…, config/compose/qualification pins exact, authenticated health loaded/idle, unauthenticated401. I15 не выбран автоматически.','',
  'Полный воспроизводимый report сохраняет166raw hashes, все20original mismatches, actual owner counters, VRAM boundary ledger и обе пары по каждому измеренному запросу.']
 return'\n'.join(lines)+'\n'
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--write',action='store_true');args=parser.parse_args();report=main()
 if args.write:
  for p,data in((A/(NAME+'-independent-review.json'),blob(report)),(A/(NAME+'-independent-review_RU.md'),markdown(report).encode())):
   if p.exists():assert p.read_bytes()==data,'existing independent report differs'
   else:
    with p.open('xb')as f:f.write(data)
 print(json.dumps({k:report[k]for k in('status','archive_regular_files','original_strict_result','core_exact_all_four','all_56_native_requests_replayed','HC_production_qualification')}))
