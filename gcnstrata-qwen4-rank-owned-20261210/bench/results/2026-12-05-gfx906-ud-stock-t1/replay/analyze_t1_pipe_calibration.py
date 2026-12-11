#!/usr/bin/env python3
"""Independent replay of fixed-capacity PP calibration, including discarded warmups."""
from pathlib import Path
import hashlib,json,math,os,re,statistics,tarfile
A=Path(os.environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent))
NAME='t1-pipe-agentops-calibration-v2';P=A/(NAME+'-raw');H=P/'harness';R=P/'run';O=R/'PP4096/00-T1'
ELF='5c0f8ce652d2baf5480241761a8705c63a8a12794f5c7720d99f78d6d4a18378'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s]
receipt=read(A/(NAME+'-archive-receipt.json'));archive=A/(NAME+'-receipts.tar.gz')
assert sha(archive)==receipt['sha256'] and archive.stat().st_size==receipt['bytes']
members=set()
with tarfile.open(archive) as tar:
 for m in tar:
  if not m.isfile():continue
  assert not m.name.startswith('/') and '..' not in Path(m.name).parts
  members.add(m.name);assert hashlib.sha256(tar.extractfile(m).read()).hexdigest()==sha(P/m.name),m.name
assert members=={str(p.relative_to(P)) for p in P.rglob('*') if p.is_file()}
assert sha(H/'manifest.json')=='50af54ac7ce43e9629a77f5d985c93671dcdc0b9d146f392ddf4b874eab1e609'
for n,h in read(H/'manifest.json')['files'].items():assert sha(H/n)==h,n
assert all((H/n).read_text().strip()=='0' for n in ('job.exit','lease.exit'))
restore=read(H/'lease-restored-identity.json')
assert restore['actual_elf']=='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
assert restore['status']=='ACTUAL_SELECTED_NATIVE_AND_PYTHON_IDENTITY_PASS'
assert restore['authenticated_health']['authenticated'] and restore['authenticated_health']['unauthenticated']==401
assert 'Authenticated text smoke passed' in (R/'restore.log').read_text()
assert read(O/'identity.json')['elf']==ELF
info=read(O/'info.json');cmd=read(O/'command.json');cfg=read(O/'configuration.json');env=read(O/'runtime-environment.json')
assert env['controlled']==cfg['flags'] and env['owned_PP'] and env['requested_cap']==4096 and env['HIP_VISIBLE_DEVICES']=='0,1,2,3'
assert cfg['flags']['STRATA_UD_T1_CPU_ROLE_VIEW']=='1' and cfg['flags']['STRATA_ROUTE_TAIL_SKIP']=='0'
assert not any(k in cfg['flags'] for k in ('STRATA_IQ_MT_MIN','STRATA_IQ3S_MT1','STRATA_REFILL_PARTS','STRATA_STAGE_PIN','STRATA_IO_PREFETCH','STRATA_STATE_HASH','STRATA_PREFILL_TIMING'))
for k,v in {'context':'393216','kv':'int8','kv_resident':'32768','spec':'2','mtp_max':'2','lookup':'0','prefill_cap':'4096','prefill_stages':'4','prefill_pipe':'0'}.items():assert info[k]==v
for k,v in {'--prefill':'4096','--pipeline-windows':'0','--spec':'2','--mtp-max-t':'2','--layer-split':'10,23,36','--vram-reserve-mib':'1600','--vram-reserve-later-mib':'2300','--pcie-frac':'0','--adapt-every':'0','--suffix-draft':'0'}.items():assert cmd.count(k)==1 and cmd[cmd.index(k)+1]==v
assert '--loop-adapter' not in cmd and '--no-prefill-borrow' in cmd
log=(O/'engine.log').read_text();assert not re.search(r'(?i)(illegal address|CUDA error|HIP error|ERR reading state fingerprint)',log)
slots=[int(x) for x in re.findall(r'expert cache (\d+) slots',log)];assert slots==[4271,4097,4172,3626] and sum(slots)==int(info['expert_slots'])
prompts=read(H/'agentops-prompts.json');assert [p['n'] for p in prompts]==[3076,8338]
prompt_hashes={p['n']:hashlib.sha256(','.join(map(str,p['ids'])).encode()).hexdigest() for p in prompts}
assert prompt_hashes=={3076:'dd02a87ab1e1dbad7c10d3ba3bf6508e01beef9bb3f4e605ffd249d28977a75d',8338:'48b4bdc6f11ed22a88d7ed30db1b856cc4f6d971ad0da767d39a5fe4e3533aba'}
provenance=read(H/'prompt-provenance.json')
for p,h in provenance['source_pins'].items():assert sha(A/p)==h,p
def planned(n,ratio):
 cap=4096
 if ratio==0:return min(n,cap)
 def cost(c):return ((n+c-1)//c)*ratio+n+3*(ratio+min(c,n))
 today=min(n,cap);best=today;bc=tc=cost(today);kmin=(n+cap-1)//cap
 for k in range(kmin,max(kmin,min(64,(n+511)//512))+1):
  c=min(cap,max(512,(((n+k-1)//k+255)//256)*256));v=cost(c)
  if v<bc:best,bc=c,v
 return min(n,best if best<today and 100*bc<97*tc else cap)
rows=records(O/'requests.jsonl');inputs=records(O/'inputs.jsonl');wire=records(O/'protocol.jsonl');assert len(rows)==len(inputs)==80
derived=[]
for ix,(r,inp) in enumerate(zip(rows,inputs)):
 tag=r['tag'];assert (tag,r['n'],r['cap'])==(inp['tag'],inp['n'],inp['cap']) and not inp['ckpt']
 ratio=r['requested_pipe'];assert inp['options']=='seed=12345 temperature=0 penalty_last_n=128 penalty_repeat=1.08 spec_min_p=0 pipe='+str(ratio)
 assert r['cap']==1 and r['resume']==r['reused']==0 and r['read_n']==r['n'] and r['finish']=='length' and r['offloaded']==0
 if ix%2==0:assert tag.startswith('detour-') and ratio==0 and r['n']==241 and r['tokens']==[71093]
 else:assert rows[ix-1]['tag']=='detour-'+tag and inp['ids_sha256']==prompt_hashes[r['n']]
 events=[x for x in wire if x['tag']==tag];tokens=[int(x['line'][2:]) for x in events if x['line'].startswith('T ')]
 assert tokens==r['tokens'] and len(tokens)==1
 done=[x for x in events if x['line'].startswith('DONE ')];assert len(done)==1;d=done[0]['line'].split();assert len(d)==18 and int(d[1])==1
 parsed=dict(n=int(d[2]),pp_ms=float(d[3]),tg_ms=float(d[4]),finish=d[5],accepted=int(d[6]),offered=int(d[7]),reused=int(d[8]),cache_hits=int(d[9]),cache_lookups=int(d[10]),ram_blobs=int(d[11]),file_blobs=int(d[12]),file_MB=float(d[13]),read_n=int(d[14]),offloaded=int(d[15]));parsed.update({k:int(v) for k,v in (x.split('=',1) for x in d[16:])})
 assert all(r[k]==v for k,v in parsed.items()) and r['accepted']==r['offered']==0
 assert [x['line'] for x in events if x['line'].startswith('RESUME ')]==['RESUME 0']
 assert [[int(x['line'].split()[1]),int(x['line'].split()[2])] for x in events if x['line'].startswith('PP ')]==r['pp_progress']
 chunk=planned(r['n']-1,ratio);assert chunk==r['chunk'],(tag,chunk,r['chunk'])
 assert r['pp_progress']==[[min(i,r['n']-1),r['n']] for i in range(chunk,r['n']-1+chunk,chunk)]
 first=next(x['t'] for x in events if x['line'].startswith('T '));assert abs((done[0]['t']-first)*1000-(r['wall_ms']-r['ttft_ms']))<1e-6
 assert math.isclose(r['pp_tps'],1000*r['n']/r['pp_ms'],rel_tol=1e-12)
 if tag.startswith('round'):derived.append({k:r[k] for k in ('tag','requested_pipe','n','pp_ms','ttft_ms','wall_ms','chunk','experts_streamed','tokens','pp_progress')})
assert len(derived)==30
by={(r['tag'].split('-')[0],r['requested_pipe'],r['n']):r for r in derived};comparisons=[]
for ratio in (768,1536,3072,6144):
 pairs=[]
 for n in (3076,8338):
  control=[by[(f'round{i}',0,n)] for i in range(3)];candidate=[by[(f'round{i}',ratio,n)] for i in range(3)]
  changes=[100*(b['pp_ms']/a['pp_ms']-1) for a,b in zip(control,candidate)]
  pairs.append(dict(n=n,control_PP_ms=[x['pp_ms'] for x in control],candidate_PP_ms=[x['pp_ms'] for x in candidate],latency_change_percent=changes,median_change_percent=statistics.median(changes),all_three_faster=all(x<0 for x in changes),actual_chunks=[x['chunk'] for x in candidate],one_token_repeats_exact=len({tuple(x['tokens']) for x in candidate})==1,one_token_cross_policy_exact=all(a['tokens']==b['tokens'] for a,b in zip(control,candidate)),control_TTFT_ms=[x['ttft_ms'] for x in control],candidate_TTFT_ms=[x['ttft_ms'] for x in candidate],median_PP_tps=1000*n/statistics.median(x['pp_ms'] for x in candidate)))
 comparisons.append(dict(pipe=ratio,requests=pairs,eligible_for_next_screen=all(x['all_three_faster'] and x['median_change_percent'] < -3 for x in pairs)))
frozen=read(R/'summary.json')['comparisons']
for a,b in zip(frozen,comparisons):
 assert a['pipe']==b['pipe'] and a['eligible_for_next_screen']==b['eligible_for_next_screen']
 for x,y in zip(a['requests'],b['requests']):assert all(y[k]==v for k,v in x.items())
role=[dict(enabled=int(e),jobs=[int(v) for v in js.split(',')],blob_bytes=int(b)) for e,js,b in re.findall(r'strata decode CPU role views: enabled=(\d+) jobs=([0-9,]+) blob_bytes=(\d+)',log)]
assert len(role)==80 and all(x['enabled']==1 and x['blob_bytes']==0 for x in role)
mem=records(O/'resources.jsonl');assert len(mem)==81
bounds={card:min((x['gpus'][card]['mem_info_vram_total']-x['gpus'][card]['mem_info_vram_used'])/2**20 for x in mem) for card in mem[0]['gpus']}
out=dict(status='ROOT_T1_FIXED_CAPACITY_PIPE_CALIBRATION_REPLAY_PASS',packet=NAME,ELF=ELF,manifest_sha256=sha(H/'manifest.json'),archive_sha256=receipt['sha256'],archive_files_verified=len(members),requests_verified=80,measured_requests=30,warmup_and_detours_excluded=50,single_process_static_slots=slots,expert_cache_MiB=int(info['expert_cache_mib']),boundary_only_minimum_free_MiB=bounds,prompt_hashes=prompt_hashes,actual_PP_plans_match_source=True,rows=derived,comparisons=comparisons,selected_next_screen_pipe=768,selection_reason='All three paired rounds faster on both prompts; pipe768 is fastest on8338 and within1% of the fastest3076 policy. Capacity, expert placement and reserves unchanged.',numerical_policy=True,one_token_cross_policy_divergence_on_8338=True,selected_I15_recovered=True,limits=['Only two fixed real AgentOps prompt histories, cold cap1. No tools/tests, sustained decode, state or long context qualification.','Changing PP chunking changes numerical reduction/trajectory. The single next token at8338 differs; no bitwise optimization claim.','Pipe parameter is a cost ratio, not a token batch size.','Three paired rounds are a local calibration, not an E2E confidence interval.','Boundary VRAM samples are not a high-water mark. No HBM traffic measured.'],AgentOps_qualified=False,production_promoted=False)
(A/(NAME+'-root-analysis.json')).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ('rows',)},ensure_ascii=False,indent=2))
