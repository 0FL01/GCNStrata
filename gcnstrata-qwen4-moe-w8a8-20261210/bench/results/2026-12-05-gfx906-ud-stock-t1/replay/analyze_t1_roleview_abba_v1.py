#!/usr/bin/env python3
"""Independent replay: raw wire, exact semantics, counters, source/build pins and ABBA."""
from pathlib import Path
import hashlib,json,re,statistics
A=Path(__import__('os').environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent));P=A/'t1-roleview-i15-abba-v1-raw';results=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return [json.loads(l)for l in Path(p).read_text().splitlines()]
manifest=json.loads((P/'harness/manifest.json').read_text())
for n,h in manifest['files'].items():assert sha(P/'harness'/n)==h,n
build=json.loads((P/'harness/build-receipt.json').read_text());summary=json.loads((P/'run/summary.json').read_text())
assert summary['status']=='T1_ROLEVIEW_ABBA_EXACT_PASS'
fields=('tag','n','cap','tokens','text','finish','resume','reused','read_n','accepted','offered','cache_hits','cache_lookups','offloaded','chunk','experts_streamed')
for i,arm in enumerate(('I0','C0','N1','N1','C0')):
 p=P/'run'/f'{i:02d}-{arm}'/'00-T1';r=rows(p/'requests.jsonl');wire=rows(p/'protocol.jsonl');log=(p/'engine.log').read_text();cfg=json.loads((p/'configuration.json').read_text())
 assert len(r)==4 and cfg['flags']['STRATA_ROUTE_TAIL_SKIP']=='0'
 identity=json.loads((p/'identity.json').read_text());assert identity['elf']==(build['base_ELF']if i==0 else build['ELF'])
 info=json.loads((p/'info.json').read_text());assert 'loop_passes'not in info and info['spec']=='2'and info['mtp_max']=='2'and info['lookup']=='0'
 sig=[{k:x[k]for k in fields}for x in r]
 if results:assert sig==results[0]['signature'],arm
 analysis=[]
 for x in r:
  w=[y for y in wire if y['tag']==x['tag']];tokens=[int(y['line'].split()[1])for y in w if y['line'].startswith('T ')];done=[y for y in w if y['line'].startswith('DONE ')];assert len(done)==1 and tokens==x['tokens']
  ids=[y for y in w if y['line'].startswith('T ')];native=1000*len(tokens)/x['tg_ms'];post=(len(tokens)-1)/(done[0]['t']-ids[0]['t'])if len(tokens)>1 else None
  a=log.index('T1_REQUEST_START '+x['tag']);b=log.index('T1_REQUEST_END '+x['tag'],a);part=log[a:b]
  m=re.search(r'strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window.*?jobs ([\d.]+) CPU ([\d.]+)',part);assert m
  counters=re.search(r'strata decode CPU role views: enabled=(\d) jobs=([0-9,]+) blob_bytes=(\d+)',part)
  cv=None
  if arm!='I0':
   assert counters;cv=dict(enabled=int(counters[1]),jobs=list(map(int,counters[2].split(','))),blob_bytes=int(counters[3]))
   assert cv['enabled']==int(arm=='N1')
   if arm=='N1':assert cv['blob_bytes']==0 and sum(cv['jobs'])>0
   else:assert cv['jobs']==[0]*5
  analysis.append(dict(tag=x['tag'],tg_ms=x['tg_ms'],tg_native_tps=native,tg_wire_postfirst_tps=post,pp_ms=x['pp_ms'],ttft_ms=x['ttft_ms'],output_tokens=len(tokens),accepted=x['accepted'],offered=x['offered'],cache_misses=x['cache_lookups']-x['cache_hits'],windows=int(m[1]),window_ms=float(m[4]),CPU_jobs_ms_per_window=float(m[5]),CPU_run_ms_per_window=float(m[6]),role_view=cv,reported_file_read_MB=x['file_MB']))
 results.append(dict(arm=arm,signature=sig,analysis=analysis))
measurements={}
for tag in('coding-C04-512','coding-C01-256'):
 rr=[next(r for r in x['analysis']if r['tag']==tag)for x in results]
 c=statistics.mean(rr[i]['tg_ms']for i in(1,4));n=statistics.mean(rr[i]['tg_ms']for i in(2,3));nt=rr[0]['output_tokens']
 measurements[tag]=dict(control_ms=c,candidate_ms=n,time_reduction_percent=100*(1-n/c),throughput_gain_percent=100*(c/n-1),control_native_tps=nt*1000/c,candidate_native_tps=nt*1000/n,ABBA_ms=[r['tg_ms']for r in rr[1:]],both_candidates_faster=max(rr[i]['tg_ms']for i in(2,3))<min(rr[i]['tg_ms']for i in(1,4)))
assert all(x['both_candidates_faster']for x in measurements.values())
out=dict(status='ROOT_T1_ROLEVIEW_ABBA_REPLAY_PASS',base_ELF=build['base_ELF'],candidate_ELF=build['ELF'],source_receipt_sha256=build['source_receipt_sha256'],libraries=build['libraries'],measurements=measurements,arms=[{k:v for k,v in x.items()if k!='signature'}for x in results],exact_outputs_MTP_cache=True,complete_native_requests=20,semantic_equality_checked_fields=fields,limits=['Two OFF/ON measurements per coding task; no statistical confidence interval claimed.','Role view blob_bytes is contiguous assembly. Native file_read_MB also accounts direct role ranges and is not physical disk or HBM traffic.','Performance observer contains counters only, no GPU event timing.','Full state, HTTP AgentOps and 256K candidate qualification are separate pending gates.'])
dest=A/'t1-roleview-i15-abba-v1-root-analysis.json';dest.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(path=str(dest),status=out['status'],measurements=measurements),indent=2))
