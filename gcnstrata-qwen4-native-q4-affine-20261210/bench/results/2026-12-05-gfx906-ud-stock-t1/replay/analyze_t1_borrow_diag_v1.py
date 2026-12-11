#!/usr/bin/env python3
"""Preserve frozen borrow observer failure; independently locate its scope."""
from pathlib import Path
import hashlib,json,os,re
A=Path(os.environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent));P=A/'t1-prefill-borrow-diag-v1-raw';R=P/'run';O=R/'00-B1/00-T1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return[json.loads(x)for x in Path(p).read_text().splitlines()]
def fields(s):return dict(x.split('=',1)for x in s.split()if '='in x)
assert sha(P/'harness/manifest.json')=='696a75b1077df4e29f188281b947f6acf2f2d306c1a7e677c52416a001581025'
for n,h in read(P/'harness/manifest.json')['files'].items():assert sha(P/'harness'/n)==h
assert all((P/'harness'/n).read_text().strip()=='1'for n in('job.exit','lease.exit'))
failure=read(R/'failure.json')
assert failure['error']=="AssertionError(('coding-C04-256', 'reset-after-long-prefill', 'reset persistent state differs'))"
assert read(R/'00-B1/summary.json')['status']=='T1_BORROW_DIAGNOSTIC_ARM_MEASURED'
assert 'Running engine SHA256: de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'in(R/'restored').read_text()
assert 'Authenticated text smoke passed'in(R/'restore.log').read_text()
req=rows(O/'requests.jsonl');assert len(req)==15
log=(O/'engine.log').read_text();states={};logits={};idx=0;metrics=[]
protocol=rows(O/'protocol.jsonl')
for row in req:
 tag=row['tag'];wire=[x['line']for x in protocol if x['tag']==tag]
 assert [int(x[2:])for x in wire if x.startswith('T ')]==row['tokens']
 done=[x.split()for x in wire if x.startswith('DONE ')];assert len(done)==1;d=done[0]
 assert len(d)==18 and int(d[1])==len(row['tokens'])and int(d[2])==row['n']and d[5]==row['finish']
 assert float(d[3])==row['pp_ms']and float(d[4])==row['tg_ms']
 a=log.index('T1_REQUEST_START '+tag);z=log.index('T1_REQUEST_END '+tag,a);part=log[a:z];owners=[];pending=None
 for l in part.splitlines():
  if l.startswith('strata serve: STATE_HASH_OWNER '):pending=fields(l)
  elif l.startswith('strata serve: STATE_HASH '):assert pending;owners.append(dict(owner=pending,state=fields(l)));pending=None
 if row['finish']!='cancel':
  assert len(owners)==4 and [x['owner']['layers']for x in owners]==['0:10','10:23','23:36','36:48']
  states[tag]=owners
 if row['tokens']:
  p=O/('first-logits.'+str(idx));assert p.stat().st_size==248320*4;logits[tag]=sha(p);idx+=1
 refill=re.findall(r'strata trace: refilled ([0-9]+) slots on ([0-9]+) stage\(s\) in ([0-9.]+) ms',part)
 metrics.append(dict(tag=tag,n=row['n'],read_n=row['read_n'],output_tokens=len(row['tokens']),pp_ms=row['pp_ms'],tg_ms=row['tg_ms'],ttft_ms=row['ttft_ms'],accepted=row['accepted'],offered=row['offered'],refills=[dict(slots=int(n),owners=int(k),ms=float(t))for n,k,t in refill]))
assert len(list(O.glob('first-logits.*')))==idx
main=lambda s:[dict(owner={k:v for k,v in x['owner'].items()if k!='residual'},state={k:v for k,v in x['state'].items()if k not in('mtp','stale')})for x in s]
pairs=(('coding-C04-256','reset-after-decode-STOP'),('coding-C01-256','reset-after-prefill-STOP'),('coding-C04-256','reset-after-long-prefill'))
diff=[]
for first,after in pairs:
 assert main(states[first])==main(states[after])and logits[first]==logits[after]
 differences=[]
 for x,y in zip(states[first],states[after]):
  for field in ('owner','state'):
   for k,v in x[field].items():
    if v!=y[field][k]:differences.append(dict(owner=x['owner']['owner'],field=field,key=k,before=v,after=y[field][k]))
 diff.append(dict(first=first,after=after,main_state_exact=True,first_logits_exact=True,raw_differences=differences))
assert diff[-1]['raw_differences']==[dict(owner='3',field='state',key='mtp',before='2b6e97c0e5dc0e38',after='de5e2cf31c059f0b')]
checks=re.findall(r'strata serve: res check: ([0-9]+) windows, ([0-9]+) with mismatches \(([0-9]+) entries\), ([0-9]+) layer-windows with CPU experts and no activation published',log)
assert checks and all((int(b),int(c),int(d))==(0,0,0)for a,b,c,d in checks)
assert 'strata: res check: the read-back failed:'not in log and 'strata: res check: window 'not in log
assert not re.search(r'(?i)(illegal address|CUDA error|HIP error|ERR reading state fingerprint)',log)
rem=next(x for x in req if x['tag']=='snapshot-remount');assert rem['reused']>0 and rem['read_n']<rem['n']
a=log.index('T1_REQUEST_START snapshot-remount');z=log.index('T1_REQUEST_END snapshot-remount',a)
snap=[fields(x)for x in log[a:z].splitlines()if x.startswith('strata serve: PP4_SNAPSHOT_VERIFY')]
assert len(snap)==4 and all(x['readback']=='ok'for x in snap)
resources=rows(O/'resources.jsonl');cards=resources[0]['gpus']
free={k:min((s['gpus'][k]['mem_info_vram_total']-s['gpus'][k]['mem_info_vram_used'])/2**20 for s in resources)for k in cards}
slots=[int(x)for x in re.findall(r'expert cache ([0-9]+) slots',log)];assert len(slots)==4
cfg=read(O/'configuration.json');cmd=read(O/'command.json')
assert '--no-prefill-borrow'not in cmd and cmd[cmd.index('--prefill-pipe')+1]=='0'
assert cfg['flags']['STRATA_ADAPT_CHECKRES']=='1'and cfg['flags']['STRATA_TRACE']=='1'
assert read(O/'identity.json')['elf']=='5c0f8ce652d2baf5480241761a8705c63a8a12794f5c7720d99f78d6d4a18378'
out=dict(status='BORROW_MAIN_STATE_AND_RESET_LOGITS_EXACT_RAW_MTP_FRONTIER_UNRESOLVED',frozen_observer_pass=False,
 original_failure=failure,job_exit=1,lease_exit=1,qualified=False,production_promoted=False,selected_I15_restored=True,
 physical_slots=slots,total_slots=sum(slots),boundary_only_minimum_free_MiB=free,
 startup_loans=[s for s in log.splitlines()if 'prompt path borrows'in s or 'keeps its own prompt buffers'in s],
 reset_comparisons=diff,actual_residency_checks=[list(x)for x in checks],parked_remount=rem,
 rows=metrics,first_logits=logits,raw_state=states,
 raw_archive_sha256=read(A/'t1-prefill-borrow-diag-v1-archive-receipt.json')['sha256'],
 source_explanation='Cold reset zeroes main sessions but not separate MTP; final cap/EOS skips catch-up. This explains possible history-dependence, without localizing the differing bytes or proving no effect on future proposals.',
 next_gate='Versioned functional continuation/acceptance check after64K; retain this frozen raw-state assertion failure.',
 timing_scope='All timings observed with state hashes/residency readback/trace; no clean throughput or paired speedup claim. Refill already included in PP/TTFT.')
p=A/'t1-prefill-borrow-diag-v1-root-analysis.json';p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k not in('raw_state','first_logits','parked_remount')},ensure_ascii=False,indent=2))
