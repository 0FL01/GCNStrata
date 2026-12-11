#!/usr/bin/env python3
"""Root replay of three-arm current-PW2 HC state qualification; no performance claim."""
from pathlib import Path
import hashlib,json,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-hc-short-default-pw2-state-v2';D=A/N;RAW=A/(N+'-raw')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x)for x in Path(p).read_text().splitlines()if x]
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
assert not sys.flags.optimize
receipt=read(A/(N+'-archive-receipt.json'));archive=A/(N+'-receipts.tar.gz')
assert sha(archive)==receipt['sha256']and archive.stat().st_size==receipt['bytes']
assert receipt['job_exit']==receipt['lease_exit']=='0'
raw_hashes={}
with tarfile.open(archive,'r:gz')as t:
 for f in t:
  assert f.isfile()and not Path(f.name).is_absolute()and '..'not in Path(f.name).parts and f.name not in raw_hashes
  data=t.extractfile(f).read();pin=hashlib.sha256(data).hexdigest()
  assert len(data)==f.size and sha(RAW/f.name)==pin,f.name
  raw_hashes[f.name]=pin
assert len(raw_hashes)==receipt['files']
assert {str(p.relative_to(RAW))for p in RAW.rglob('*')if p.is_file()}==set(raw_hashes)
h=RAW/'harness';run=RAW/'run';manifest=read(D/'manifest.json')
assert sha(h/'manifest.json')==sha(D/'manifest.json')=='a82c4b9a47f6fe765bf31a046913bf1bf51f7e2c6121738ad998889503f95fe9'
assert len(manifest['files'])==64
for n,pin in manifest['files'].items():assert sha(h/n)==sha(D/n)==pin,n
assert all((h/n).read_text().strip()=='0'for n in('job.exit','lease.exit'))
assert not(run/'failure.json').exists()
sys.path.insert(0,str(D));import checks,policy,protocol,driver
driver.metadata()
arms=[];evs=[];protocol_count=0;state_count=0;baseline_env=None
native_args=read(D/'native-args.json');base_flags=read(D/'env.json')
for label,arm in(('00-B0','B0'),('01-C0','C0'),('02-N1','N1')):
 out=run/label;work=out/'00-T1';ev=checks.evidence(out,arm);evs.append(ev)
 wire=rows(work/'protocol.jsonl');native=rows(work/'requests.jsonl');inputs=rows(work/'inputs.jsonl')
 assert len(native)==len(inputs)==23 and read(out/'summary.json')['status']=='DEFAULT_PW2_HC_STATE_ARM_MEASURED'
 assert read(out/'summary.json')['rows']==native
 ident=read(work/'identity.json');assert ident['elf']==policy.ELFS[arm]and ident['pid']>1
 assert not(out/'failure.json').exists()
 command=read(work/'command.json');configuration=read(work/'configuration.json')
 assert command[command.index('--entrypoint')+3:]==['--serve']+native_args
 assert '--loop-adapter'not in command and '--prefill-pipe'not in command and '--no-prefill-borrow'in command
 assert configuration['stock_serving']and not configuration['loop_adapter']
 env=read(work/'runtime-environment.json');flags=dict(base_flags,**policy.extra_flags(arm))
 assert env['controlled']==configuration['flags']==flags
 expected={k:v for k,v in flags.items()if k.startswith(policy.PREFIXES)}
 expected['HIP_VISIBLE_DEVICES']='0,1,2,3';assert env['engine_prefixed']==expected
 actual={}
 entry=command.index('--entrypoint');i=0
 while i<entry:
  if command[i]in('-e','--env'):
   k,sep,v=command[i+1].partition('=');assert sep
   if k.startswith(policy.PREFIXES):assert k not in actual;actual[k]=v
   i+=2
  else:i+=1
 assert actual==expected
 invariant=dict(expected)
 for k in policy.HC_FLAGS:assert invariant.pop(k)==('1'if arm=='N1'else'0')
 if baseline_env is None:baseline_env=invariant
 else:assert invariant==baseline_env
 info={}
 for x in wire:
  if x['tag']is None and x['line'].startswith('INFO '):
   info.update(v.split('=',1)for v in x['line'].split()[1:]if '='in v)
 assert info==read(work/'info.json')
 condensed=[]
 for row,inp in zip(native,inputs):
  events=[x for x in wire if x['tag']==row['tag']];it=iter(events)
  def take():
   e=next(it);return e['t'],e['line'].split()
  parsed=protocol.receive(take,row['n'],row['cap']);assert list(it)==[]
  for k,v in parsed.items():
   if k not in('first_monotonic','last_monotonic','done_monotonic'):assert row[k]==v,(label,row['tag'],k)
  assert len([x for x in events if x['line'].startswith('T ')])==len(row['tokens'])
  assert len([x for x in events if x['line'].startswith('DONE ')])==1
  protocol_count+=1;state_count+=len(ev['raw_state'][row['tag']])
  compact={k:v for k,v in row.items()if k not in('tokens','text','raw_DONE','pp_progress')}
  compact.update(output_tokens=len(row['tokens']),output_ids_sha256=digest(row['tokens']),
   input_ids_sha256=inp['ids_sha256'],text_sha256=hashlib.sha256(row['text'].encode()).hexdigest(),
   pp_progress_sha256=digest(row['pp_progress']))
  condensed.append(compact)
 mem=rows(work/'resources.jsonl');assert len(mem)==24 and all(x['boundary_only']for x in mem)
 mins={c:min((x['gpus'][c]['mem_info_vram_total']-x['gpus'][c]['mem_info_vram_used'])/2**20 for x in mem)for c in mem[0]['gpus']}
 assert ev['actual_role_view_jobs']>0
 arms.append(dict(label=label,arm=arm,actual_ELF=ident['elf'],native_requests=condensed,HC=ev['HC'],
  actual_role_view_jobs=ev['actual_role_view_jobs'],within_policy_resets=ev['within_policy_resets'],
  live_prefix_identities=ev['live_prefix_identities'],snapshot_readbacks=ev['snapshot_readbacks'],
  forced_nonterminal_wrong_guesses=len(ev['forced_nonterminal_wrong_guess_verdicts']),
  normal_vs_forced_diagnostic=ev['normal_vs_forced_diagnostic'],boundary_min_free_MiB=mins,peak_memory_claim=False))
comparisons={'v4_to_v5_OFF':checks.compare(evs[0],evs[1]),'v5_OFF_to_ON':checks.compare(evs[1],evs[2]),'v4_to_v5_ON':checks.compare(evs[0],evs[2])}
summary=read(run/'summary.json')
assert summary['status']=='T1_HC_DEFAULT_PW2_STATE_FUNCTIONAL_PASS'and summary['comparisons']==comparisons
assert summary['requests']==protocol_count==69
for k in('actual_MTP_accept_reject_forced_nonterminal_rollback','STOP_decode_and_PP_drain_reset_followups_exact','live_prefix_and_parked_snapshot_readbacks','semantic64K_and256K'):assert summary[k]is True
assert not evs[0]['HC']['enabled']and not evs[1]['HC']['enabled']
assert evs[2]['HC']['enabled']and evs[2]['HC']['actual_short_T']==[184,234,240,398]and evs[2]['HC']['shadow_words']==0
selected_elf=policy.ELF;compose='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
selection=read(h/'lease-selection.json');recovery=read(h/'lease-recovery.json')
assert selection['selected']['ELF']==selected_elf and not selection['automatic_I15_fallback']
assert recovery==dict(actual_ELF=selected_elf,automatic_I15_fallback=False,experiment_success=True,inner_exit=0,selected_compose_sha256=compose,status='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT')
assert read(run/'lease-restore-selection.json')==dict(automatic_I15_fallback=False,compose_sha256=compose,empty_KFD=True,selected_ELF=selected_elf,selection_unchanged=True)
identities={}
for loc in('harness/lease-before-identity.json','run/lease-before-under-lock.json','run/lease-restored-under-lock.json','harness/lease-restored-identity.json'):
 v=read(RAW/loc);assert v['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'
 assert v['actual_elf']==selected_elf and v['commit']=='9b506394674ac6165c06005c78295221365a50fa'
 assert v['compose_sha256']==compose and v['qualification_sha256']=='b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554'
 assert v['config_sha256']=='b6bc36d5f70912ae91f8358512993d772193fb69316f300f15b295fc568afafc'
 assert v['exact_native_args']and v['exact_control_environment']and v['physical_expert_slots']==policy.SLOTS
 assert v['logical_layers']==48 and v['owners']==4 and not v['loop_adapter']and v['native_MTP_width']==2
 health=v['authenticated_health'];assert health['loaded']and not health['busy']and health['queued']==0
 assert health['authenticated']and health['unauthenticated']==401
 assert all(x['readonly']for x in v['readonly_mounts']);identities[loc]=v
assert selected_elf in(run/'restored').read_text()
assert 'Authenticated text smoke passed; unauthenticated API rejected'in(run/'restore.log').read_text()
report=dict(status='ROOT_T1_HC_DEFAULT_PW2_STATE_FUNCTIONAL_PASS',packet=N,
 archive_sha256=receipt['sha256'],archive_bytes=receipt['bytes'],archive_files=len(raw_hashes),
 input_manifest_sha256=sha(D/'manifest.json'),run_directory=(h/'last-run').read_text().strip(),
 job_exit=0,lease_exit=0,replayed_native_requests=protocol_count,replayed_owner_states=state_count,
 ELFs=policy.ELFS,configured_context=393216,qualified_working_context=262144,INT8_resident=32768,owners=4,layers=48,
 actual_input_ids_protocol_and_state_replayed=True,same_policy_HC_exact=True,
 v4_bridge_to_v5_default_OFF_exact=True,committed_state_fields=list(policy.COMMITTED),
 comparisons=comparisons,arms=arms,actual_selected_T1_recovery=True,recovery=recovery,recovery_identities=identities,
 all_role_ON=True,CPU_grouping='default2, IQ overrides absent',PW2=True,spec_capacity=6,MTP_drafts=2,
 actual_HC_short_T=[184,234,240,398],HC_requested_scratch_bytes=0,
 full_physical_state_bitwise_claim=False,raw_MTP_bitwise_claim=False,first_logits_claim=False,
 normal_vs_forced_exactness_claim=False,clean_timing_claim=False,AgentOps_claim=False,production_promoted=False,
 raw_files=raw_hashes)
out=A/(N+'-root-analysis.json');assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out),native_requests=protocol_count,
 owner_states=state_count,raw_differences={k:len(v['raw_differences'])for k,v in comparisons.items()},
 actual_selected_T1_recovery=True,HC=evs[2]['HC'])))

