#!/usr/bin/env python3
"""Independent native protocol, dispatch and timing replay of a fixed-allocation PW2 control."""
from pathlib import Path
import hashlib,json,math,re,sys
A=Path(__import__('os').environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent))
name=sys.argv[1]
PINS={'t1-pw2-sameplacement-v1':'bbe60e47c59b809bb51d0f90b069011cc7de44c377c99777f5b28295ce47b97e','t1-pw2-iq1-v1':'237a8011b928b732829f5bc81202ed834197a68fcb17b852f4a3ffe5787b47a0'}
assert name in PINS;iq1=name=='t1-pw2-iq1-v1';P=A/(name+'-raw');R=P/'run';O=R/'00-same-placement/00-T1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x)for x in Path(p).read_text().splitlines()]
assert sha(P/'harness/manifest.json')==PINS[name]
for n,h in read(P/'harness/manifest.json')['files'].items():assert sha(P/'harness'/n)==h,n
for n in ('job.exit','lease.exit'):assert(P/'harness'/n).read_text().strip()=='0'
assert 'de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'in(R/'restored').read_text()
assert 'Authenticated text smoke passed'in(R/'restore.log').read_text()
assert read(O/'identity.json')['elf']=='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
info=read(O/'info.json');assert info['spec']=='6'and info['mtp_max']=='2'and info['lookup']=='0'and info['prefill_stages']=='4'
assert info['context']=='393216'and info['kv_resident']=='32768'and info['kv']=='int8'
flags=read(O/'configuration.json')['flags'];env=read(O/'runtime-environment.json')
assert env['controlled']==flags and env['HIP_VISIBLE_DEVICES']=='0,1,2,3'and env['state_hash_and_first_logits_absent']
assert flags['STRATA_UD_T1_CPU_ROLE_VIEW']=='1'and flags['STRATA_PENALTY_PW2']=='1'and flags['STRATA_KNOWN_PP4']=='0'
assert flags.get('STRATA_IQ_MT_MIN')==('1'if iq1 else None)
command=read(O/'command.json')
for option,value in {'--pipeline-windows':'2','--spec':'6','--mtp-max-t':'2','--layer-split':'10,23,36','--vram-reserve-mib':'1600','--vram-reserve-later-mib':'2300','--pcie-frac':'0','--adapt-every':'0','--suffix-draft':'0'}.items():assert command[command.index(option)+1]==value
assert '--loop-adapter'not in command and '--no-prefill-borrow'in command
log=(O/'engine.log').read_text();slots=list(map(int,re.findall(r'expert cache (\d+) slots',log)))
assert slots==[4271,4026,4098,3549]and sum(slots)==int(info['expert_slots'])
observed=rows(O/'requests.jsonl');wire=rows(O/'protocol.jsonl');inputs=rows(O/'inputs.jsonl');summary=read(R/'summary.json')
assert len(observed)==len(inputs)==10
assert [r['requested_pw']for r in observed]==[0,2,0,0,2,2,2,2,0,0]
report_rows=[]
for r,inp in zip(observed,inputs):
 assert r['tag']==inp['tag']and r['n']==inp['n']and r['cap']==inp['cap']and inp['ckpt'] is False
 ww=[x for x in wire if x['tag']==r['tag']];tokens=[int(x['line'].split()[1])for x in ww if x['line'].startswith('T ')]
 assert tokens==r['tokens']and len(tokens)==r['cap']
 done=[x for x in ww if x['line'].startswith('DONE ')];assert len(done)==1
 w=done[0]['line'].split();assert len(w)==18
 parsed=dict(n=int(w[2]),pp_ms=float(w[3]),tg_ms=float(w[4]),finish=w[5],accepted=int(w[6]),offered=int(w[7]),reused=int(w[8]),cache_hits=int(w[9]),cache_lookups=int(w[10]),ram_blobs=int(w[11]),file_blobs=int(w[12]),file_MB=float(w[13]),read_n=int(w[14]),offloaded=int(w[15]))
 parsed.update({k:int(v)for k,v in(x.split('=',1)for x in w[16:])})
 assert all(r[k]==v for k,v in parsed.items())and int(w[1])==len(tokens)
 assert r['finish']=='length'and r['resume']==r['reused']==0 and r['read_n']==r['n']
 assert 0<=r['accepted']<=r['offered']and r['file_blobs']==0 and r['offloaded']==0
 assert math.isclose(r['tg_native_tps'],1000*len(tokens)/r['tg_ms'],rel_tol=1e-12)
 if len(tokens)>1:
  first=next(x['t']for x in ww if x['line'].startswith('T '));post=(len(tokens)-1)/(done[0]['t']-first)
  assert math.isclose(r['tg_wire_postfirst_tps'],post,rel_tol=1e-12)
 start=log.index('T1_REQUEST_START '+r['tag']);end=log.index('T1_REQUEST_END '+r['tag'],start);part=log[start:end]
 assert f"strata pipeline switch: pw={r['requested_pw']} "in part
 timing=re.findall(r'(?m)^strata decode timing: (\d+) windows, avg T ([0-9.]+), ([0-9.]+) tokens/window, ([0-9.]+) ms/window',part);assert len(timing)==1
 count,avg,width,latency=timing[0];assert int(count)>0 and 0<float(avg)<=2
 pipeline=re.findall(r'(?m)^strata pipeline: (\d+) windows in ([0-9.]+) ms \(([0-9.]+) ms/window\): (\d+) speculative, (\d+) on the path, (\d+) rolled back, (\d+) below the gate \(theta ([0-9.]+)\)$',part)
 if r['requested_pw']==2:
  assert len(pipeline)==1 and int(pipeline[0][0])==int(count)and 'decodes serially'not in part
  assert int(pipeline[0][3])==int(pipeline[0][4])+int(pipeline[0][5])
 else:assert not pipeline
 if not r['tag'].startswith('warm-'):assert 'strata verify: capturing the 'not in part
 views=re.findall(r'strata decode CPU role views: enabled=1 jobs=([0-9,]+) blob_bytes=(\d+)',part);assert len(views)==1 and int(views[0][1])==0
 report_rows.append(dict(tag=r['tag'],pw=r['requested_pw'],tokens=len(tokens),tokens_sha256=hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest(),
  prefill_ms=r['pp_ms'],decode_ms=r['tg_ms'],decode_tps=r['tg_native_tps'],accepted=r['accepted'],offered=r['offered'],
  decode_windows=int(count),target_average_rows=float(avg),tokens_per_window=float(width),effective_ms_per_window=float(latency),pipeline_counter=pipeline,
  CPU_role_jobs=list(map(int,views[0][0].split(','))),CPU_blob_bytes=0))
measurements={}
for case in ('C04','C01'):
 rr=[x for x in observed if x['tag'].endswith('-'+case)];assert len(rr)==4
 a=(rr[0]['tg_ms']+rr[3]['tg_ms'])/2;b=(rr[1]['tg_ms']+rr[2]['tg_ms'])/2
 exact=all(rr[0]['tokens']==x['tokens']for x in rr[1:]);repeat=rr[0]['tokens']==rr[3]['tokens']and rr[1]['tokens']==rr[2]['tokens'];assert repeat
 m=dict(ABBA_native_ms=[x['tg_ms']for x in rr],serial_tps=1000*len(rr[0]['tokens'])/a,pw2_tps=1000*len(rr[1]['tokens'])/b,time_reduction_percent=100*(1-b/a),all_tokens_exact=exact,same_mode_repeat_exact=repeat,different_token_counts=[sum(x!=y for x,y in zip(rr[0]['tokens'],r['tokens']))for r in rr])
 assert m==summary['measurements'][case]
 m['first_cross_mode_difference']=next((i for i,(x,y)in enumerate(zip(rr[0]['tokens'],rr[1]['tokens']))if x!=y),None)
 m['paired_latency_interpretation_valid']=exact
 measurements[case]=m
resources=rows(O/'resources.jsonl');free={}
for card in resources[0]['gpus']:
 free[card]=min((x['gpus'][card]['mem_info_vram_total']-x['gpus'][card]['mem_info_vram_used'])/2**20 for x in resources)
out=dict(status='ROOT_T1_PW2_RAW_REPLAY_PASS',packet=name,ELF=read(O/'identity.json')['elf'],native_MTP_width=2,verifier_capacity=6,
 physical_slots=slots,expert_cache_MiB=int(info['expert_cache_mib']),boundary_only_minimum_free_MiB=free,
 IQ_MT_MIN='1 explicit'if iq1 else'absent/default2',same_process_same_allocation_and_placement=True,
 exact_serial_pipeline_on_all_measured_cases=all(x['all_tokens_exact']for x in measurements.values()),
 measurements=measurements,rows=report_rows,manifest_sha256=PINS[name],archive_sha256=read(A/(name+'-archive-receipt.json'))['sha256'],
 run_directory=(P/'harness/last-run').read_text().strip(),state_qualified=False,AgentOps_qualified=False,production_promoted=False,
 limits=['Two timing repetitions per mode; no confidence interval.','Default2 cross-mode differences confound its descriptive throughput.','IQ1 exactness is within its explicitly changed CPU grouping policy; no equality claim to default2.','Boundary-only VRAM samples are not transient peak accounting.','CPU and GPU wait timers overlap and are not additive savings.'])
(A/(name+'-root-analysis.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k!='rows'},indent=2))
