#!/usr/bin/env python3
"""Preserve actual C nonfinite FAIL and compare only completed diagnostic records."""
from pathlib import Path
import hashlib,json,re,sys,tarfile
A=Path(__file__).resolve().parent;NAME='t1-qengine-c-stage-prefix-diagnostic-v1';D=A/(NAME+'-raw');H=D/'harness';R=D/'run'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(x)for x in Path(p).read_text().splitlines()if x]
ar=read(A/(NAME+'-archive-receipt.json'));arc=A/(NAME+'-receipts.tar.gz')
assert sha(arc)==ar['sha256']=='6c9bf4c22208f9db2d06471a2401749938cbb8eac4ca2b05fc894a809635c209'
count=0
with tarfile.open(arc)as t:
 for m in t.getmembers():
  if not m.isfile():continue
  p=Path(m.name);assert not p.is_absolute()and '..'not in p.parts
  assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==sha(D/p),m.name;count+=1
assert count==ar['files']==240
assert (H/'job.exit').read_text().strip()==(H/'lease.exit').read_text().strip()=='1'
assert sha(H/'manifest.json')=='9c8d6348457601fd93835488f57f5c35b2ef775365bf0aeaa638419daca82def'
for n,h in read(H/'manifest.json')['files'].items():assert sha(H/n)==h,n
sys.path.insert(0,str(H));import checks,policy
rows=[];inputs=[];states=[];raw_states=[];logs=[]
for arm in('00-C0','01-N1'):
 O=R/arm/'00-T1';rs=records(O/'requests.jsonl');ins=records(O/'inputs.jsonl');log=(O/'engine.log').read_text();logs.append(log)
 assert read(O/'identity.json')['elf']=='927af2df74d3e69beaeef449d13737f1bd0b588761903f68c12bddb2d985cf80'
 env=read(O/'runtime-environment.json')['controlled'];assert env['STRATA_KNOWN_PP4']=='0'
 assert env['STRATA_UD_T1_PP_STAGE_BACKING']==('0'if arm=='00-C0'else'1')
 assert list(map(int,re.findall(r'expert cache (\d+) slots',log)))==[4271,4026,4098,3549]
 ss={};raw={}
 for row,inp in zip(rs,ins):
  assert row['tag']==inp['tag']and row['n']==len(inp['ids'])
  assert inp['ids_sha256']==hashlib.sha256(','.join(map(str,inp['ids'])).encode()).hexdigest()
  raw[row['tag']],ss[row['tag']]=checks.state(checks.section(log,row['tag']),row)
 rows.append(rs);inputs.append(ins);states.append(ss);raw_states.append(raw)
assert len(rows[0])==7 and len(rows[1])==6 and inputs[0]==inputs[1]
assert [x['tag']for x in rows[0]][:6]==[x['tag']for x in rows[1]]
comparisons=[]
for left,right in zip(*rows):
 tag=left['tag'];logical=[]
 for key in policy.MATCHED_KEYS:
  if left[key]!=right[key]:logical.append(key)
 diffs=checks.state_diff(states[0][tag],states[1][tag]);raw=checks.state_diff(raw_states[0][tag],raw_states[1][tag])
 comparisons.append(dict(tag=tag,output_count=len(left['tokens']),output_ids_exact=left['tokens']==right['tokens'],
  first_outputs=[left['tokens'][:5],right['tokens'][:5]],logical_differing_fields=logical,
  committed_state_differences=diffs,raw_state_differences=raw))
protocol=records(R/'01-N1/00-T1/protocol.jsonl')
bad=[x for x in protocol if x['line'].startswith('DONE ')and ' nonfinite 'in x['line']]
assert len(bad)==1 and bad[0]['tag']=='reset-C04-256'and bad[0]['line'].startswith('DONE 0 241 ')
assert 'non-finite logits (#879) in a decode window at position 240 (row 0)'in logs[1]
assert not any(x['tag']=='reset-C04-256'and x['line'].startswith('T ')for x in protocol)
assert 'non-finite logits'not in logs[0]
events=[]
for line in logs[1].splitlines():
 if line.startswith('T1_PP_STAGE_BACKING '):
  x=dict(re.findall(r'(\w+)=(\S+)',line));events.append(x)
for owner in range(4):
 own=[x for x in events if int(x['owner'])==owner];assert len({x['addresses']for x in own})==1
 retired=[x for x in own if x['phase']=='retired'];assert len(retired)==7
 for x in retired:
  assert int(x['mapped_after'])==0 and int(x['free_after'])-int(x['free_before'])==int(x['mapped_before'])
recovery=read(H/'lease-restored-identity.json');assert recovery['actual_elf']=='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
assert recovery['authenticated_health']['busy']is False and recovery['authenticated_health']['queued']==0
result=dict(status='ROOT_C_BOUNDED_PREFIX_DIAGNOSTIC_NONFINITE_RESET_FAIL_PRESERVED',archive=ar,
 all_archive_files_rehashed=count,manifest_sha256=sha(H/'manifest.json'),candidate_ELF=policy.ELF,
 completed_requests=[7,6],planned_requests=28,remaining_two_arms_not_run=True,
 completed_comparisons=comparisons,failed_request=dict(tag='reset-C04-256',input_tokens=241,cap=256,generated=0,
  raw_DONE=bad[0]['line'],nonfinite_logits_count=None,guard_issue=879,first_window_position=240,row=0),
 actual_engine_failure_not_just_observer_failure=True,
 parser_failure_preserved=read(R/'01-N1/failure.json'),
 all_7_ON_phases_each_owner_physically_retired=True,stable_VA_each_owner=True,
 first_logits_unavailable=True,teacher_forced_inputs=False,cap_changes_decode_scheduling=True,
 original_clean_output_FAIL_preserved=True,C_not_qualified=True,KNOWN_R3_excludes_C=True,
 speed_or_quality_gain_claim=False,root_cause_not_yet_established=True,
 selected_R2_recovered=recovery,recovery_identity_sha256=sha(H/'lease-restored-identity.json'),
 analysis_script_sha256=sha(__file__),interpretation_correction=dict(original_analysis_sha256='c18efb6bd46b023f98f66b7e10604500b5c767c5b7e1e7b83c5bcb733c29e726',field='failed_request.nonfinite_logits',original_value=879,correction='Literal #879 is a historical guard/issue identifier; the nonfinite count is not measured. Raw FAIL and all comparisons unchanged.'))
out=A/(NAME+'-root-analysis-v2.json');out.open('x').write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(path=str(out),sha256=sha(out),status=result['status'],
 comparisons=[dict(tag=x['tag'],output_exact=x['output_ids_exact'],logical_differences=x['logical_differing_fields'],
 committed_differences=len(x['committed_state_differences']),raw_differences=len(x['raw_state_differences']))for x in comparisons],
 failure=result['failed_request'],recovery_identity_sha256=result['recovery_identity_sha256'])))
