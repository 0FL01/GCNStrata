#!/usr/bin/env python3
"""Root replay of profile numerical placement screen, no exact cross-policy claim."""
from pathlib import Path
import hashlib,json,math,statistics,struct,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-profile-transplant-native-v2';D=A/N;RAW=A/(N+'-raw')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x)for x in Path(p).read_text().splitlines()if x]
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
assert not sys.flags.optimize
receipt=read(A/(N+'-archive-receipt.json'));archive=A/(N+'-receipts.tar.gz')
assert receipt['sha256']==sha(archive)=='002e543bde1b8ec8d1e8fe5cd4bcff6d249033f8562d5046af5781998ba7ef41'
assert archive.stat().st_size==receipt['bytes']==1325455 and receipt['files']==185
assert receipt['job_exit']==receipt['lease_exit']=='0'
raw_hashes={}
with tarfile.open(archive,'r:gz')as t:
 for f in t:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts and f.name not in raw_hashes
  data=t.extractfile(f).read();pin=hashlib.sha256(data).hexdigest()
  assert len(data)==f.size and sha(RAW/f.name)==pin;raw_hashes[f.name]=pin
assert len(raw_hashes)==185 and {str(p.relative_to(RAW))for p in RAW.rglob('*')if p.is_file()}==set(raw_hashes)
h=RAW/'harness';run=RAW/'run';m=read(D/'manifest.json')
assert sha(h/'manifest.json')==sha(D/'manifest.json')=='05e0aeeffce879e893dcc38b5c75653581f927eb6499ce232ac9caf8004d3b86'
assert len(m['files'])==85
for n,pin in m['files'].items():assert sha(h/n)==sha(D/n)==pin,n
assert all((h/n).read_text().strip()=='0'for n in('job.exit','lease.exit'))
assert not(run/'failure.json').exists()
sys.path.insert(0,str(D));import checks,protocol,runtime as rc
profile_proof=rc.profile_proof();pins=read(D/'profiles/pins.json')
assert pins=={'C0':'7f2f9d765097d6e9f031f4ae013386515e073e21db7e10313c73c29857b7daf7','N1':'1f7aa0949e310394dba2da8a289184ba1893d77993b06cdb4399492435b0cfcd'}
pairs={}
for arm in('C0','N1'):
 b=(D/'profiles'/(arm+'.bin')).read_bytes();assert hashlib.sha256(b).hexdigest()==pins[arm]
 assert struct.unpack_from('<4s5I',b)==(b'STRP',1,48,512,24576,24576)
 p=[struct.unpack_from('<HH',b,24+4*i)for i in range(24576)]
 assert len(set(p))==24576 and set(p)=={(l,e)for l in range(48)for e in range(512)}
 inv=struct.unpack_from('<24576i',b,24+4*24576)
 assert all(inv[l*512+e]==i for i,(l,e)in enumerate(p));pairs[arm]=p
assert [l for l,e in pairs['C0']]==[l for l,e in pairs['N1']]
resident_replacements=[]
cuts=(0,10,23,36,48)
for owner,slots in enumerate(checks.SLOTS):
 old=[p for p in pairs['C0']if cuts[owner]<=p[0]<cuts[owner+1]][:slots]
 new=[p for p in pairs['N1']if cuts[owner]<=p[0]<cuts[owner+1]][:slots]
 assert [l for l,e in old]==[l for l,e in new]
 resident_replacements.append(len(set(new)-set(old)))
assert resident_replacements==[344,656,638,593]and sum(resident_replacements)==2231
fixture=read(D/'prompt-ids.json');native_args=read(D/'native-args.json')
arms=[];all_native=[];all_inputs=[];protocol_count=0;baseline_env=None
labels=['00-C0','01-N1','02-N1','03-C0']
for index,label in enumerate(labels):
 arm=rc.ARMS[index];out=run/label/'00-T1';native=rows(out/'requests.jsonl');inputs=rows(out/'inputs.jsonl');wire=rows(out/'protocol.jsonl')
 evidence=checks.validate(out,arm);assert evidence==read(out/'runtime-evidence.json')
 identity=read(out/'identity.json');assert identity['elf']==rc.ELF and identity['host_pid']>1
 assert identity['container_id']==(out/'container.cid').read_text().strip()
 command=read(out/'command.json');configuration=read(out/'configuration.json')
 expected_args=list(native_args);expected_args[expected_args.index('--expert-profile')+1]=rc.profile_arg(arm)
 assert command[command.index('--entrypoint')+3:]==['--serve']+expected_args
 assert configuration['inference_args']==expected_args and configuration['profile_sha256']==pins[arm]
 actual_native=read(out/'actual-native-args.json');actual_args=actual_native['args']
 assert actual_args[1:]==['--serve']+expected_args
 assert actual_native['profile_sha256']==pins[arm]and actual_native['profile_container_path']==rc.profile_arg(arm)
 assert not configuration['loop_adapter']and configuration['stock_T1']and configuration['PW2']and not configuration['reserves_changed']
 assert '--loop-adapter'not in command and '--prefill-pipe'not in command and '--no-prefill-borrow'in command
 env=rc.controls(command);actual_env=read(out/'runtime-environment.json')
 assert env==actual_env['controlled']==configuration['controlled_native_env']
 expected={k:v for k,v in rc.flags(arm).items()if k.startswith(rc.PREFIXES)};expected['HIP_VISIBLE_DEVICES']='0,1,2,3'
 assert env==expected and all(env[k]=='0'for k in rc.HC_FLAGS)
 assert actual_env['expert_profile_sha256']==pins[arm]and not actual_env['HC_short']and not actual_env['SHADOW']
 assert not any(k in env for k in rc.FORBIDDEN)and not any(k.startswith('STRATA_STATE_HASH')for k in env)
 if baseline_env is None:baseline_env=env
 else:assert baseline_env==env
 info={}
 for x in wire:
  if x['tag']is None and x['line'].startswith('INFO '):info.update(v.split('=',1)for v in x['line'].split()[1:]if '='in v)
 assert info==read(out/'info.json')and 'loop_passes'not in info
 for k,v in dict(context='393216',kv='int8',kv_resident='32768',spec='6',mtp_max='2',lookup='0',prefill_cap='4096',prefill_stages='4',prefill_pipe='0',expert_slots='15944').items():assert info[k]==v
 quit=read(out/'protocol-pass.json');assert quit['natural_quit']and quit['natural_eof']and quit['quit_exit']==0
 assert not(out/'failure.json').exists()
 compact=[]
 for j,(r,inp)in enumerate(zip(native,inputs)):
  tag,key,n,cap,ckpt=checks.PLAN[j];ids=fixture[key][:n]
  assert inp['ids']==ids and inp['n']==n and inp['cap']==cap and inp['ckpt']==ckpt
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
  assert r['warmup']==(j<2)and math.isclose(r['tg_native_tps'],1000*len(r['tokens'])/r['tg_ms'],rel_tol=1e-12)
  protocol_count+=1
  compact.append(dict(tag=tag,input_tokens=n,prompt_read=r['read_n'],output_tokens=len(r['tokens']),
   input_ids_sha256=pin,output_ids_sha256=digest(r['tokens']),text_sha256=hashlib.sha256(r['text'].encode()).hexdigest(),
   MTP=[r['accepted'],r['offered']],cache_hits=r['cache_hits'],cache_lookups=r['cache_lookups'],
   executed_cache_misses=r['cache_lookups']-r['cache_hits'],experts_streamed=r['experts_streamed']))
 mem=rows(out/'resources.jsonl');assert len(mem)==15
 assert [x['tag']for x in mem]==['READY']+[p[0]for p in checks.PLAN]
 assert all(x['boundary_only']and x['not_peak']and x['kfd_pid']==identity['host_pid']for x in mem)
 mins={c:min((x['gpus'][c]['mem_info_vram_total']-x['gpus'][c]['mem_info_vram_used'])/2**20 for x in mem)for c in mem[0]['gpus']}
 all_native.append(native);all_inputs.append(inputs)
 arms.append(dict(label=label,profile_sha256=pins[arm],actual_ELF=identity['elf'],native_requests=compact,
  actual_dispatch=evidence,natural_quit=True,boundary_min_free_MiB=mins,peak_memory_claim=False))
assert protocol_count==56 and all(x==all_inputs[0]for x in all_inputs)
for a,b in((0,3),(1,2)):assert checks.signature(all_native[a])==checks.signature(all_native[b])
summary=read(run/'summary.json')
assert summary['status']=='T1_PROFILE_TRANSPLANT_NATIVE_REPEAT_PASS'and summary['within_profile_repeat_outputs_input_MTP_exact']and not summary['mismatches']
assert summary['profile_proof']==profile_proof and summary['requests']==56
cross=[];timings={}
for j,plan in enumerate(checks.PLAN):
 values=[x[j]for x in all_native];a,b=values[:2]
 cross.append(dict(tag=a['tag'],output_tokens=[len(a['tokens']),len(b['tokens'])],tokens_equal=a['tokens']==b['tokens'],
  first_token_difference=next((k for k,(x,y)in enumerate(zip(a['tokens'],b['tokens']))if x!=y),None),
  MTP_old_new=[[a['accepted'],a['offered']],[b['accepted'],b['offered']]],
  executed_cache_misses=[r['cache_lookups']-r['cache_hits']for r in values],
  cpu_role_jobs=[sum(arms[i]['actual_dispatch']['PW2_dispatch'][plan[0]]['CPU_role_jobs'])for i in range(4)],
  speculative_windows=[arms[i]['actual_dispatch']['PW2_dispatch'][plan[0]]['pipeline_speculative']for i in range(4)]))
 if j<2:continue
 metrics={}
 for k in('pp_ms','ttft_ms','tg_ms','tg_native_tps','wall_ms','decode_emission_ms','drain_tail_ms'):
  off=[values[i][k]for i in(0,3)];on=[values[i][k]for i in(1,2)]
  pairs_report=[]
  for c,n in((0,1),(3,2)):
   x,y=values[c][k],values[n][k]
   pairs_report.append(dict(control=labels[c],candidate=labels[n],control_value=x,candidate_value=y,
    candidate_minus_control=y-x,candidate_percent=100*(y/x-1)if x else None))
  metrics[k]=dict(OLD=off,NEW=on,OLD_mean=statistics.mean(off),NEW_mean=statistics.mean(on),pairs=pairs_report)
  if k!='tg_native_tps':assert summary['timings'][plan[0]]['metrics'][k]['OFF']==off and summary['timings'][plan[0]]['metrics'][k]['ON']==on
 timings[plan[0]]=dict(prompt_tokens=plan[2],prompt_read=a['read_n'],output_tokens=[len(r['tokens'])for r in values],
  cross_profile_tokens_equal=a['tokens']==b['tokens'],metrics=metrics)
selected='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
recovery=read(h/'lease-recovery.json');assert recovery['status']=='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT'
assert recovery['actual_ELF']==selected and recovery['experiment_success']and recovery['inner_exit']==0 and not recovery['automatic_I15_fallback']
assert recovery['selected_compose_sha256']=='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
identities={}
for loc in('harness/lease-before-identity.json','run/lease-before-under-lock.json','run/lease-restored-under-lock.json','harness/lease-restored-identity.json'):
 v=read(RAW/loc);health=v['authenticated_health']
 assert v['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'and v['actual_elf']==selected
 assert v['compose_sha256']==recovery['selected_compose_sha256']and v['exact_native_args']and v['exact_control_environment']
 assert v['owners']==4 and v['logical_layers']==48 and not v['loop_adapter']and v['native_MTP_width']==2
 assert v['physical_expert_slots']==checks.SLOTS
 assert health['loaded']and not health['busy']and health['queued']==0 and health['authenticated']and health['unauthenticated']==401
 identities[loc]=v
assert selected in(run/'restored').read_text()and 'Authenticated text smoke passed; unauthenticated API rejected'in(run/'restore.log').read_text()
report=dict(status='ROOT_T1_PROFILE_NATIVE_REPEAT_REPLAY_PASS_NUMERICAL_PLACEMENT_NOT_QUALIFIED',
 packet=N,archive_sha256=receipt['sha256'],archive_bytes=receipt['bytes'],archive_files=185,manifest_sha256=sha(D/'manifest.json'),
 job_exit=0,lease_exit=0,run_directory=(h/'last-run').read_text().strip(),native_ELF=rc.ELF,replayed_native_requests=56,
 within_profile_repeat_exact=True,cross_profile_exact_claim=False,profile_pins=pins,profile_proof=profile_proof,
 resident_replacements_by_owner=resident_replacements,resident_replacements_total=2231,
 owner_slots=checks.SLOTS,requested_geometry_unchanged=True,physical_memory_peak_claim=False,
 same_control_environment_all_arms=True,all_HC_flags_OFF=True,actual_profile_cmdline_and_file_hash_verified=True,
 cross_profile=cross,timings=timings,arms=arms,
 timing_scope='two paired fresh processes; same prompt/cap but placement can change output and MTP; descriptive, not CI or AgentOps gain',
 cache_counter_scope='executed served and doomed work; denominators depend on trajectory and scheduling, not accepted-only routing',
 actual_selected_T1_recovery=True,recovery=recovery,recovery_identities=identities,
 all_four_natural_quit=True,full_hidden_state_qualified=False,AgentOps_qualified=False,long_context_256K_qualified=False,
 production_promoted=False,next='Frozen real AgentOps including heldouts and quality/work accounting before selecting numerical placement',
 raw_files=raw_hashes)
out=A/(N+'-root-analysis.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),native_requests=56,
 profile_changed_tokens=[x['tag']for x in cross if not x['tokens_equal']],
 selected_T1_recovered=True,metrics=[dict(tag=t,PP_old=timings[t]['metrics']['pp_ms']['OLD_mean'],
 PP_new=timings[t]['metrics']['pp_ms']['NEW_mean'],TG_old=timings[t]['metrics']['tg_native_tps']['OLD_mean'],
 TG_new=timings[t]['metrics']['tg_native_tps']['NEW_mean'],wall_old=timings[t]['metrics']['wall_ms']['OLD_mean'],
 wall_new=timings[t]['metrics']['wall_ms']['NEW_mean'])for t in('coding-C04-512','coding-C01-256','append-32','append-97','append-4096','cold-16384-fallback')])))

