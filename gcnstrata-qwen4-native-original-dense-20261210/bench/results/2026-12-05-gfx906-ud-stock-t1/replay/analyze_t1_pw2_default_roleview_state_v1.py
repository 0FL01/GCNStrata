#!/usr/bin/env python3
"""Root replay of completed default-PW2 role-view hardware state gate."""
from pathlib import Path
import hashlib,json,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-pw2-default-roleview-state-v1';D=A/N;RAW=A/(N+'-raw')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x)for x in Path(p).read_text().splitlines()if x]
assert not sys.flags.optimize
receipt=read(A/(N+'-archive-receipt.json'));archive=A/(N+'-receipts.tar.gz')
assert sha(archive)==receipt['sha256'] and archive.stat().st_size==receipt['bytes']
assert receipt['job_exit']==receipt['lease_exit']=='0'
raw_hashes={}
with tarfile.open(archive,'r:gz')as t:
 for x in t:
  assert x.isfile() and not Path(x.name).is_absolute() and '..'not in Path(x.name).parts
  assert x.name not in raw_hashes
  data=t.extractfile(x).read();digest=hashlib.sha256(data).hexdigest()
  assert len(data)==x.size and sha(RAW/x.name)==digest,x.name
  raw_hashes[x.name]=digest
assert len(raw_hashes)==receipt['files']
assert {str(p.relative_to(RAW))for p in RAW.rglob('*')if p.is_file()}==set(raw_hashes)
h=RAW/'harness';run=RAW/'run';manifest=read(D/'manifest.json')
assert sha(h/'manifest.json')==sha(D/'manifest.json')=='f6f5049bc1bafd94dc7c4a94068e57592cfc0bd09971e949c7d101ce044a4f2b'
for n,digest in manifest['files'].items():assert sha(h/n)==sha(D/n)==digest,n
assert all((h/n).read_text().strip()=='0'for n in ('job.exit','lease.exit'))
assert 'de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'in(run/'restored').read_text()
assert 'Authenticated text smoke passed'in(run/'restore.log').read_text()
assert not(run/'failure.json').exists()
sys.path.insert(0,str(D));import checks,policy,protocol
arms=[];evs=[];protocol_count=0;state_count=0
for arm,role in [('00-C0',0),('01-N1',1)]:
 out=run/arm;work=out/'00-T1';ev=checks.evidence(out,role);evs.append(ev)
 wire=rows(work/'protocol.jsonl');native=rows(work/'requests.jsonl');inputs=rows(work/'inputs.jsonl')
 assert read(out/'summary.json')['status']=='DEFAULT_PW2_ROLEVIEW_STATE_ARM_MEASURED'
 assert read(work/'identity.json')['elf']==policy.ELF
 condensed=[]
 for row,inp in zip(native,inputs):
  events=[x for x in wire if x['tag']==row['tag']];it=iter(events)
  def take():
   x=next(it);return x['t'],x['line'].split()
  parsed=protocol.receive(take,row['n'],row['cap']);assert list(it)==[]
  for k,v in parsed.items():
   if k in ('first_monotonic','last_monotonic','done_monotonic'):continue
   assert row[k]==v,(arm,row['tag'],k)
  protocol_count+=1
  state_count+=len(ev['raw_state'][row['tag']])
  compact={k:v for k,v in row.items()if k not in ('tokens','text','raw_DONE','pp_progress')}
  compact.update(output_tokens=len(row['tokens']),output_ids_sha256=hashlib.sha256(','.join(map(str,row['tokens'])).encode()).hexdigest(),input_ids_sha256=inp['ids_sha256'],text_sha256=hashlib.sha256(row['text'].encode()).hexdigest(),pp_progress_sha256=hashlib.sha256(json.dumps(row['pp_progress']).encode()).hexdigest())
  condensed.append(compact)
 mem=rows(work/'resources.jsonl');assert len(mem)==24
 mins={card:min((r['gpus'][card]['mem_info_vram_total']-r['gpus'][card]['mem_info_vram_used'])/2**20 for r in mem)for card in mem[0]['gpus']}
 arms.append(dict(arm=arm,role_view=bool(role),native_requests=condensed,
  actual_role_view_jobs=ev['actual_role_view_jobs'],within_policy_resets=ev['within_policy_resets'],
  live_prefix_identities=ev['live_prefix_identities'],snapshot_readbacks=ev['snapshot_readbacks'],
  forced_nonterminal_wrong_guesses=len(ev['forced_nonterminal_wrong_guess_verdicts']),
  normal_vs_forced_diagnostic=ev['normal_vs_forced_diagnostic'],
  boundary_min_free_MiB=mins,peak_memory_claim=False))
comparison=checks.compare(*evs)
summary=read(run/'summary.json')
assert summary['status']=='T1_DEFAULT_PW2_ROLEVIEW_STATE_FUNCTIONAL_PASS'
assert summary['comparison']==comparison and summary['requests']==46
for k in ('actual_MTP_accept_reject_forced_nonterminal_rollback','STOP_drain_reset_followups_exact','live_prefix_and_parked_snapshot_readbacks','semantic64K_and256K'):assert summary[k]is True,k
assert [x['actual_role_view_jobs']for x in evs][0]==0 and evs[1]['actual_role_view_jobs']>0
report=dict(status='ROOT_T1_DEFAULT_PW2_ROLEVIEW_STATE_FUNCTIONAL_PASS',packet=N,
 archive_sha256=receipt['sha256'],archive_bytes=receipt['bytes'],archive_files=len(raw_hashes),
 manifest_sha256=sha(D/'manifest.json'),serving_ELF=policy.ELF,source_sha256=policy.SOURCE,
 run=(h/'last-run').read_text().strip(),job_exit=0,lease_exit=0,actual_I15_restored=True,
 replayed_native_requests=protocol_count,replayed_owner_states=state_count,
 configured_context=393216,qualified_working_context=262144,owners=4,layers=48,
 committed_state_fields=list(policy.COMMITTED),comparison=comparison,arms=arms,
 actual_input_ids_protocol_and_state_replayed=True,same_policy_role_views_exact=True,
 numerical_policy='v4 / PW2 spec6 W2 / default CPU absent overrides / old profile / owned4K pipe0',
 full_physical_state_bitwise_claim=False,raw_MTP_bitwise_claim=False,first_logits_claim=False,
 normal_vs_forced_exactness_claim=False,clean_timing_claim=False,AgentOps_claim=False,
 production_promoted=False,raw_files=raw_hashes)
output=A/(N+'-root-analysis.json');assert not output.exists()
output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'status':report['status'],'output':str(output),'sha256':sha(output),
 'native_requests':protocol_count,'owner_states':state_count,'raw_difference_count':len(comparison['raw_differences'])}))
