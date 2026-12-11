#!/usr/bin/env python3
"""Root replay of profile receipts. Inclusive stage waits are never summed with CPU costs."""
from pathlib import Path
import collections,hashlib,json,re,struct
A=Path(__import__('os').environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent))
P=A/'t1-stock-i15-profile-v1-raw/run/00-T1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return [json.loads(l)for l in Path(p).read_text().splitlines()]
requests=rows(P/'requests.jsonl');baseline={r['tag']:r for r in rows(A/'t1-stock-i15-baseline-v2-raw/run/00-T1/requests.jsonl')}
log=(P/'engine.log').read_text();analysis=[]
for r in requests:
 tag=r['tag'];start=log.index('T1_REQUEST_START '+tag);end=log.index('T1_REQUEST_END '+tag,start)
 lines=log[start:end].splitlines();times=[x for x in lines if x.startswith('strata decode timing:')]
 assert len(times)==1,tag
 stages=[x for x in lines if x.startswith('strata decode GPU stages')]
 assert len(stages)==4,tag
 m=re.search(r'(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = verify ([\d.]+).*?jobs ([\d.]+) CPU ([\d.]+)',times[0]);assert m
 vals=m.groups();windows=int(vals[0]);item={k:r[k]for k in('tag','n','cap','finish','accepted','offered','cache_hits','cache_lookups','file_MB','pp_ms','tg_ms','ttft_ms','wall_ms')}
 item.update(output_tokens=len(r['tokens']),native_tg_tps=1000*len(r['tokens'])/r['tg_ms'],windows=windows,avg_verification_rows=float(vals[1]),tokens_per_window=float(vals[2]),window_ms=float(vals[3]),verify_ms=float(vals[4]),CPU_jobs_ms_per_window=float(vals[5]),CPU_run_ms_per_window=float(vals[6]),gpu_stage_inclusive_ms=[float(re.search(r'total ([\d.]+) ms/window',s).group(1))for s in stages],GPU_stage_includes_CPU_waits=True)
 if tag in baseline:
  b=baseline[tag];keys=('tokens','finish','resume','reused','read_n','accepted','offered','cache_hits','cache_lookups')
  assert all(r[k]==b[k]for k in keys),tag
  item['baseline_semantics_identical']=True
 analysis.append(item)
data=(P/'routing.bin').read_bytes();at=0;counts=[[0]*512 for _ in range(48)];records=collections.Counter();kvalues=collections.Counter()
while at<len(data):
 layer,k=struct.unpack_from('<ii',data,at);at+=8;assert 0<=layer<48 and 1<=k<=64
 ids=struct.unpack_from('<'+'i'*k,data,at);at+=4*k;weights=struct.unpack_from('<'+'f'*k,data,at);at+=4*k
 assert all(0<=i<512 for i in ids)and all(w==0 for w in weights)
 for i in ids:counts[layer][i]+=1
 records[layer]+=1;kvalues[k]+=1
assert at==len(data)and len(set(records.values()))==1
routing=dict(bytes=len(data),sha256=sha(P/'routing.bin'),records=sum(records.values()),rows_per_layer=records[0],k_counts=dict(kvalues),unit_frequency_only=True,verification_rows_include_rejected_drafts=True,unique_experts_per_layer=[sum(x>0 for x in c)for c in counts],counts=counts)
out=dict(status='ROOT_T1_PROFILE_REPLAY_PASS',input_manifest_sha256=sha(A/'t1-stock-i15-profile-v1/manifest.json'),engine_log_sha256=sha(P/'engine.log'),requests=analysis,routing=routing,interpretation=['CPU jobs measures host preparation, including contiguous miss blob assembly when role views are disabled.','GPU stage profiles are inclusive of CPU wait kernels. Do not add them to CPU timings or count all wait time as removable.','Prefill host staging is accumulated worker time, not measured critical-path duration.','This observer run measures overhead and demand, not headline speed.','Routing is a small mixed set with 512 coding outputs, not a heldout placement corpus.'])
target=A/'t1-stock-i15-profile-v1-root-analysis.json';target.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(path=str(target),requests=analysis,routing={k:v for k,v in routing.items()if k!='counts'}),indent=2))
