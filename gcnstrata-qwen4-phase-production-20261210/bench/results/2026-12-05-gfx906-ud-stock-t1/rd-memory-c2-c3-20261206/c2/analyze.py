#!/usr/bin/env python3
"""Rehash C2 raw receipts; localize the preserved native FAIL to observed PP boundaries."""
from pathlib import Path
import hashlib,json,re,sys,tarfile
A=Path(__file__).resolve().parent;NAME='t1-qengine-c-hold-diagnostic-v2'
D=A/(NAME+'-raw');H=D/'harness';R=D/'run'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(x)for x in Path(p).read_text().splitlines()if x]
ar=read(A/(NAME+'-archive-receipt.json'));arc=A/(NAME+'-receipts.tar.gz')
assert sha(arc)==ar['sha256']=='c5618e0da06241e2d4e22534d52d7d4a12a510b21236faa0af071e73be1cc873'
count=0
with tarfile.open(arc)as t:
 for m in t.getmembers():
  if not m.isfile():continue
  p=Path(m.name);assert not p.is_absolute()and '..'not in p.parts
  assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==sha(D/p),m.name;count+=1
assert count==ar['files']==189
assert (H/'job.exit').read_text().strip()==(H/'lease.exit').read_text().strip()=='1'
assert sha(H/'manifest.json')=='1fcccd97d1ba6c105ea871e3e5240d8620a4aab977d161f01f158a175875907b'
for n,h in read(H/'manifest.json')['files'].items():assert sha(H/n)==h,n
sys.path.insert(0,str(H));import checks,policy,witness_evidence as witness,stage_ledger_core as ledger
def section_including_failed(log,tag):
 start='T1_REQUEST_START '+tag+'\n';end='T1_REQUEST_END '+tag+'\n'
 assert log.count(start)==1
 if log.count(end):return checks.section(log,tag)
 assert tag=='reset-C04-256'and 'non-finite logits (#879)'in log
 part=log[log.index(start):];assert part.count('T1_REQUEST_START ')==1
 return part
rows=[];inputs=[];states=[];raw_states=[];logs=[];envs=[];witnesses=[];ledgers=[];resources=[]
for label,arm,hold in [('00-C0','C0',1),('01-N1','N1',0)]:
 out=R/label;work=out/'00-T1';rs=records(work/'requests.jsonl');ins=records(work/'inputs.jsonl');log=(work/'engine.log').read_text();logs.append(log)
 identity=read(work/'identity.json');assert identity['elf']==policy.ELF=='cfa4d074710c4ecf1c40bdf04f0a6fb70b6d82ec75731aa49cd05f40c68eca46'
 env=read(work/'runtime-environment.json')['controlled'];envs.append(env)
 assert env['STRATA_KNOWN_PP4']=='0'and env['STRATA_UD_T1_PP_STAGE_BACKING']==env['STRATA_UD_T1_PP_STAGE_WITNESS']=='1'
 assert env['STRATA_UD_T1_PP_STAGE_HOLD']==str(hold)
 assert list(map(int,re.findall(r'expert cache (\d+) slots',log)))==[4271,4026,4098,3549]
 ss={};raw={}
 for row,inp in zip(rs,ins):
  assert row['tag']==inp['tag']and row['n']==len(inp['ids'])
  assert row['finish']=='length'and len(row['tokens'])==row['cap']==inp['cap']
  assert inp['ids_sha256']==hashlib.sha256(','.join(map(str,inp['ids'])).encode()).hexdigest()
  raw[row['tag']],ss[row['tag']]=checks.state(checks.section(log,row['tag']),row)
 rows.append(rs);inputs.append(ins);states.append(ss);raw_states.append(raw)
 witnesses.append(witness.validate(out,arm,section_including_failed))
 lg=ledger.validate(work,arm,[(x['tag'],)for x in ins],section_including_failed)
 for owner,v in lg['owners'].items():
  assert v['initial_observed_physical_charge']==423624704 and len(v['phases'])==7
  assert [x['rows']for x in v['phases']]==[6144,240,15636,15636,15636,15636,240]
  for phase in v['phases']:
   assert phase['retirement_observed_free_delta']==(0 if hold else phase['mapped_bytes'])
 ledgers.append(lg);resources.append(records(work/'resources.jsonl'))
assert len(rows[0])==7 and len(rows[1])==6 and inputs[0]==inputs[1]
assert [x['tag']for x in rows[0]][:6]==[x['tag']for x in rows[1]]
assert {k:(envs[0].get(k),envs[1].get(k))for k in envs[0].keys()|envs[1].keys()if envs[0].get(k)!=envs[1].get(k)}=={'STRATA_UD_T1_PP_STAGE_HOLD':('1','0')}
comparisons=[]
for left,right in zip(*rows):
 tag=left['tag'];logical=[key for key in policy.MATCHED_KEYS if left[key]!=right[key]]
 comparisons.append(dict(tag=tag,output_count=len(left['tokens']),output_ids_exact=left['tokens']==right['tokens'],
  first_outputs=[left['tokens'][:5],right['tokens'][:5]],logical_differing_fields=logical,
  committed_state_differences=checks.state_diff(states[0][tag],states[1][tag]),
  raw_state_differences=checks.state_diff(raw_states[0][tag],raw_states[1][tag]),
  diagnostic_timing_only=[{k:x[k]for k in('pp_ms','tg_ms','wall_ms')}for x in(left,right)]))
protocol=records(R/'01-N1/00-T1/protocol.jsonl')
bad=[x for x in protocol if x['line'].startswith('DONE ')and ' nonfinite 'in x['line']]
assert len(bad)==1 and bad[0]['tag']=='reset-C04-256'and bad[0]['line'].startswith('DONE 0 241 ')
assert 'non-finite logits (#879) in a decode window at position 240 (row 0)'in logs[1]
assert not any(x['tag']=='reset-C04-256'and x['line'].startswith('T ')for x in protocol)
assert 'non-finite logits'not in logs[0]
assert not (R/'02-N1').exists()and not (R/'03-C0').exists()
assert all(x['within_retirement_hashes_unchanged']for x in witnesses)
assert witnesses[0]['observed_prefill_residuals_finite']and not witnesses[1]['observed_prefill_residuals_finite']
wc=witness.compare(*witnesses)
assert all(x['tag']=='reset-C04-256'and x['owner']in(1,2,3)for x in wc['differences'])
assert not wc['boundary_hashes_equal']
for phase in ('before_retire','after_retire'):
 observed=[x['residual_nonfinite']for x in witnesses[1]['records']['reset-C04-256']if x['phase']==phase]
 assert observed==[0,10240,10240,10240]
before=read(H/'lease-before-identity.json') if (H/'lease-before-identity.json').exists() else read(R/'lease-before-under-lock.json')
recovery=read(H/'lease-restored-identity.json')
for value in(before,recovery):
 assert value['actual_elf']=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
 assert value['commit']=='d3d6d78cf139495a93c4ebeeaf8a603375d0d8ae'
 assert value['compose_sha256']=='ca943b8dc518912c685da50f21cab43f4631d32e0a4e7b99c376370038b593c7'
 assert value['KNOWN_PP4']is True and value['qualified_policy']=='stock_T1_KNOWN_R3'
 assert value['authenticated_health']['loaded']and value['authenticated_health']['busy']is False and value['authenticated_health']['queued']==0
resource_deltas=[]
for a,b in zip(*resources):
 assert a['tag']==b['tag']
 resource_deltas.append(dict(tag=a['tag'],held_minus_dynamic_vram_used={c:a['gpus'][c]['mem_info_vram_used']-b['gpus'][c]['mem_info_vram_used']for c in a['gpus']}))
result=dict(status='ROOT_C2_VMM_DYNAMIC_NONFINITE_BEFORE_RETIRE_OWNER1_FAIL_PRESERVED',archive=ar,
 all_archive_files_rehashed=count,manifest_sha256=sha(H/'manifest.json'),candidate_ELF=policy.ELF,
 completed_requests=[7,6],planned_requests=28,remaining_two_arms_not_run=True,
 completed_comparisons=comparisons,failed_request=dict(tag='reset-C04-256',input_tokens=241,cap=256,generated=0,
 raw_DONE=bad[0]['line'],nonfinite_logits_count=None,guard_issue=879,first_native_window_position=240,row=0),
 actual_engine_failure_not_just_observer_failure=True,raw_failure_sha256=sha(R/'failure.json'),
 witness_by_arm=witnesses,witness_comparison=wc,phase_ledger_by_arm=ledgers,boundary_sysfs_deltas=resource_deltas,
 inference=dict(first_observed_bad_owner=1,first_observed_bad_layer_range=[10,23],
 owner0_boundary_hashes_match_held_control=True,nonfinite_already_observed_before_current_retirement=True,
 current_retirement_did_not_change_observed_hashes=True,
 prior_phase_mapping_or_other_state_damage_not_excluded=True,precise_faulting_layer_or_kernel_unknown=True,
 ROCm_VMM_fault_not_proven=True,heap_backing_is_next_bounded_discriminator=True),
 observer_limits=dict(last_prefill_residual_row_only=239,hashes_not_collision_free=True,
 native_R_MTP_indexer_first_logits_unobserved=True,witness_timing_neutral=False,
 memory_boundary_not_continuous_peak=True,actual_resident_ID_equality_not_measured=True),
 original_clean_output_and_original_nonfinite_FAIL_preserved=True,C_not_qualified=True,KNOWN_R3_excludes_C=True,
 speed_or_quality_gain_claim=False,selected_R3_recovered=recovery,
 recovery_identity_sha256=sha(H/'lease-restored-identity.json'),analysis_script_sha256=sha(__file__))
out=A/(NAME+'-root-analysis.json');out.open('x').write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(path=str(out),sha256=sha(out),status=result['status'],
 comparisons=[dict(tag=x['tag'],output_exact=x['output_ids_exact'],logical_differences=x['logical_differing_fields'],
 committed_differences=len(x['committed_state_differences']),raw_differences=len(x['raw_state_differences']))for x in comparisons],
 failure=result['failed_request'],inference=result['inference'],recovery_identity_sha256=result['recovery_identity_sha256'])))
