#!/usr/bin/env python3
"""Independent root replay of heap-held versus heap-phase C3; no speed qualification."""
from pathlib import Path
import hashlib,json,re,statistics,sys,tarfile
A=Path(__file__).resolve().parent;NAME='t1-qengine-c-phase-heap-diagnostic-v3'
D=A/(NAME+'-raw');H=D/'harness';R=D/'run'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(x)for x in Path(p).read_text().splitlines()if x]
ar=read(A/(NAME+'-archive-receipt.json'));arc=A/(NAME+'-receipts.tar.gz')
assert sha(arc)==ar['sha256']=='f044d36d508879d0bd3142fa59d710bd36ed3c8dec71b243a884dde9106b8f88'
count=0
with tarfile.open(arc)as t:
 for m in t.getmembers():
  if not m.isfile():continue
  p=Path(m.name);assert not p.is_absolute()and '..'not in p.parts
  assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==sha(D/p),m.name;count+=1
assert count==ar['files']==230
assert (H/'job.exit').read_text().strip()==(H/'lease.exit').read_text().strip()=='0'
assert sha(H/'manifest.json')=='94ac10f5e50cc57b6ad1a5f4f89011a72d3189e83bb9075b041878ec005f5180'
manifest=read(H/'manifest.json');assert len(manifest['files'])==127
for n,h in manifest['files'].items():assert sha(H/n)==h,n
sys.path.insert(0,str(H));import checks,policy,witness_evidence as witness,stage_ledger_core as ledger
rows=[];inputs=[];states=[];raw_states=[];envs=[];witnesses=[];ledgers=[];resources=[];protocol_counts=[]
order=[('00-C0','C0',1),('01-N1','N1',0),('02-N1','N1',0),('03-C0','C0',1)]
for label,arm,hold in order:
 out=R/label;work=out/'00-T1';rs=records(work/'requests.jsonl');ins=records(work/'inputs.jsonl');log=(work/'engine.log').read_text()
 identity=read(work/'identity.json');assert identity['elf']==policy.ELF=='64f6440b92b2a819f525705a2edd53e9bf7e6dfe8b25ff3ce0c4e68d958eb05d'
 env=read(work/'runtime-environment.json')['controlled'];envs.append(env)
 assert env['STRATA_KNOWN_PP4']=='0'and env['STRATA_UD_T1_PP_STAGE_BACKING']==env['STRATA_UD_T1_PP_STAGE_WITNESS']==env['STRATA_UD_T1_PP_STAGE_HEAP']=='1'
 assert env['STRATA_UD_T1_PP_STAGE_HOLD']==str(hold)
 assert list(map(int,re.findall(r'expert cache (\d+) slots',log)))==[4271,4026,4098,3549]
 assert 'non-finite logits'not in log and len(rs)==len(ins)==7
 proto=records(work/'protocol.jsonl');done=[x for x in proto if x['line'].startswith('DONE ')]
 assert len(done)==7 and not any(' nonfinite 'in x['line']for x in done)
 ss={};raw={}
 for row,inp,ending in zip(rs,ins,done):
  assert row['tag']==inp['tag']==ending['tag']and row['n']==len(inp['ids'])
  assert row['finish']=='length'and len(row['tokens'])==row['cap']==inp['cap']
  assert ending['line']==row['raw_DONE']
  assert inp['ids_sha256']==hashlib.sha256(','.join(map(str,inp['ids'])).encode()).hexdigest()
  raw[row['tag']],ss[row['tag']]=checks.state(checks.section(log,row['tag']),row)
 rows.append(rs);inputs.append(ins);states.append(ss);raw_states.append(raw);protocol_counts.append(len(done))
 w=witness.validate(out,arm,checks.section);assert w['within_retirement_hashes_unchanged']and w['observed_prefill_residuals_finite'];witnesses.append(w)
 lg=ledger.validate(work,arm,[(x['tag'],)for x in ins],checks.section)
 for owner,v in lg['owners'].items():
  assert v['initial_allocated_requested_bytes']==423624704 and len(v['phases'])==7
  assert [x['rows']for x in v['phases']]==[6144,240,15636,15636,15636,15636,240]
  assert v['final_allocated_requested_bytes']==(423624704 if hold else 0)
 ledgers.append(lg);resources.append(records(work/'resources.jsonl'))
assert all(x==inputs[0]for x in inputs)
assert envs[0]==envs[3]and envs[1]==envs[2]
assert {k:(envs[0].get(k),envs[1].get(k))for k in envs[0].keys()|envs[1].keys()if envs[0].get(k)!=envs[1].get(k)}=={'STRATA_UD_T1_PP_STAGE_HOLD':('1','0')}
comparisons=[];wc=[]
for ai in (1,2,3):
 for left,right in zip(rows[0],rows[ai]):
  tag=left['tag'];logical=[key for key in policy.MATCHED_KEYS if left[key]!=right[key]]
  c=dict(reference='00-C0',arm=order[ai][0],tag=tag,output_count=len(left['tokens']),output_ids_exact=left['tokens']==right['tokens'],
   logical_differing_fields=logical,committed_state_differences=checks.state_diff(states[0][tag],states[ai][tag]),
   raw_state_differences=checks.state_diff(raw_states[0][tag],raw_states[ai][tag]))
  assert c['output_ids_exact']and not logical and not c['committed_state_differences']and not c['raw_state_differences'],c
  comparisons.append(c)
 c=witness.compare(witnesses[0],witnesses[ai]);assert c['boundary_hashes_equal']and not c['differences'];wc.append(dict(arm=order[ai][0],comparison=c))
before=read(H/'lease-before-identity.json');recovery=read(H/'lease-restored-identity.json')
for value in(before,recovery):
 assert value['actual_elf']=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
 assert value['commit']=='d3d6d78cf139495a93c4ebeeaf8a603375d0d8ae'
 assert value['compose_sha256']=='ca943b8dc518912c685da50f21cab43f4631d32e0a4e7b99c376370038b593c7'
 assert value['KNOWN_PP4']is True and value['qualified_policy']=='stock_T1_KNOWN_R3'
 assert value['authenticated_health']['loaded']and value['authenticated_health']['authenticated']and value['authenticated_health']['unauthenticated']==401
 assert value['authenticated_health']['busy']is False and value['authenticated_health']['queued']==0
timings=[]
for ri,row in enumerate(rows[0]):
 arms=[{k:rs[ri][k]for k in('pp_ms','tg_ms','wall_ms','accepted','offered')}for rs in rows]
 control={k:statistics.mean((arms[0][k],arms[3][k]))for k in('pp_ms','tg_ms','wall_ms')}
 dynamic={k:statistics.mean((arms[1][k],arms[2][k]))for k in control}
 timings.append(dict(tag=row['tag'],input_tokens=row['n'],actual_output_tokens=row['cap'],arms=arms,held_mean=control,dynamic_mean=dynamic,
  percent_change={k:(dynamic[k]/control[k]-1)*100 for k in control},diagnostic_only=True))
resource_deltas=[]
for ri,a in enumerate(resources[0]):
 entries=[rs[ri]for rs in resources];assert all(x['tag']==a['tag']for x in entries)
 deltas={c:statistics.mean((entries[0]['gpus'][c]['mem_info_vram_used'],entries[3]['gpus'][c]['mem_info_vram_used']))-
  statistics.mean((entries[1]['gpus'][c]['mem_info_vram_used'],entries[2]['gpus'][c]['mem_info_vram_used']))for c in a['gpus']}
 resource_deltas.append(dict(tag=a['tag'],held_minus_dynamic_mean_sysfs_vram_used_bytes=deltas))
physical=[]
for ai,lg in enumerate(ledgers):
 physical.append(dict(arm=order[ai][0],owners={o:dict(startup_requested_bytes=v['initial_allocated_requested_bytes'],
  startup_observed_physical_charge=v['initial_observed_physical_charge'],final_requested_bytes=v['final_allocated_requested_bytes'],
  retirement_free_deltas=[x['retirement_observed_free_delta']for x in v['phases']],
  allocated_requested_bytes=[x['allocated_requested_bytes']for x in v['phases']],
  all_phase_addresses_equal_startup=v['all_active_addresses_equal_startup_observed'])for o,v in lg['owners'].items()}))
assert not (R/'failure.json').exists()
result=dict(status='ROOT_C3_HEAP_HELD_VS_PHASE_28_REQUESTS_EXACT_DIAGNOSTIC_PASS',archive=ar,
 all_archive_files_rehashed=count,manifest_sha256=sha(H/'manifest.json'),manifest_files_rehashed=len(manifest['files']),candidate_ELF=policy.ELF,
 fresh_processes=4,order=[x[0]for x in order],native_requests_replayed=sum(protocol_counts),all_requests_generated_full_caps=True,
 one_ENV_delta_only='STRATA_UD_T1_PP_STAGE_HOLD',same_actual_source_ELF=True,KNOWN_OFF_all=True,
 completed_comparisons=comparisons,witness_by_arm=witnesses,witness_comparisons=wc,
 phase_ledger_by_arm=ledgers,physical_observations=physical,boundary_sysfs_deltas=resource_deltas,
 diagnostic_timings=timings,selected_R3_recovered=recovery,recovery_identity_sha256=sha(H/'lease-restored-identity.json'),
 inference=dict(observed_VMM_reset_failure_not_reproduced_with_heap_backing=True,
  prior_VMM_mapping_capacity_and_lifetime_interaction_remains_open=True,ROCm_VMM_fault_not_proven=True,
  heap_alloc_free_synchronization_and_address_behavior_differ_from_VMM=True,physical_heap_free_observation_is_separate_from_requested_bytes=True),
 observer_limits=dict(last_prefill_residual_row_only=239,hashes_not_collision_free=True,
  native_R_MTP_indexer_first_logits_unobserved=True,witness_timing_neutral=False,
  memory_boundary_not_continuous_peak=True,actual_resident_ID_equality_not_measured=True),
 original_VMM_clean_output_and_nonfinite_FAIL_preserved=True,C_not_qualified=True,KNOWN_R3_excludes_C=True,
 speed_or_quality_gain_claim=False,next_gate='unobserved clean same-ELF heap-held/phase ABBA followed by STOP/drain/reset/remount/256K state qualification',
 analysis_script_sha256=sha(__file__))
out=A/(NAME+'-root-analysis.json');out.open('x').write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(path=str(out),sha256=sha(out),status=result['status'],requests=result['native_requests_replayed'],
 comparisons=len(comparisons),all_output_logical_committed_raw_states_exact=True,all_witness_hashes_equal=True,
 recovery_identity_sha256=result['recovery_identity_sha256'],physical_observations=physical,boundary_sysfs_deltas=resource_deltas)))
