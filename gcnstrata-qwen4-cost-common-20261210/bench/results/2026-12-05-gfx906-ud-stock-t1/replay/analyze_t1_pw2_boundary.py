#!/usr/bin/env python3
"""Replay raw QSA boundary continuations; retain original physical-state FAIL."""
from pathlib import Path
import hashlib,json,os,re,struct,tarfile
A=Path(os.environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent))
NAME='t1-pw2-iq1-boundary-v2';P=A/(NAME+'-raw');H=P/'harness';R=P/'run'
ELF='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
TAGS=['warm-I06','ragged-C04-cap2','short-to-L243','short-to-L244','snapshot-prime','snapshot-append405','snapshot-detour','snapshot-live-L10259','snapshot-live-L10260']
COMMITTED=('L','gdn','ple','tail','pooled','kv','dead','ple_prev')
OWNER=('owner','device','layers','qsa','gdn_rows')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s]
def fields(s):return dict(x.split('=',1) for x in s.split() if '=' in x)
def fnv(data):
 v=1469598103934665603
 for b in data:v=((v^b)*1099511628211)&((1<<64)-1)
 return f'{v:016x}'
receipt=read(A/(NAME+'-archive-receipt.json'));archive=A/(NAME+'-receipts.tar.gz')
assert sha(archive)==receipt['sha256'] and archive.stat().st_size==receipt['bytes']
members=set()
with tarfile.open(archive) as tar:
 for m in tar:
  if not m.isfile():continue
  assert not m.name.startswith('/') and '..' not in Path(m.name).parts
  members.add(m.name);assert hashlib.sha256(tar.extractfile(m).read()).hexdigest()==sha(P/m.name),m.name
assert members=={str(p.relative_to(P)) for p in P.rglob('*') if p.is_file()}
assert sha(H/'manifest.json')=='a7633aa3ef3c9f72aa2f15802d15332f66ec1bf1705a8a6b8abef35caaf8022c'
for n,h in read(H/'manifest.json')['files'].items():assert sha(H/n)==h,n
assert all((H/n).read_text().strip()=='0' for n in ('job.exit','lease.exit'))
restore=read(H/'lease-restored-identity.json')
assert restore['actual_elf']=='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
assert restore['status']=='ACTUAL_SELECTED_NATIVE_AND_PYTHON_IDENTITY_PASS'
assert restore['authenticated_health']['authenticated'] and restore['authenticated_health']['unauthenticated']==401
assert 'Authenticated text smoke passed' in (R/'restore.log').read_text()
old=A/'t1-pw2-iq1-state-v3-raw';assert all((old/'harness'/n).read_text().strip()=='1' for n in ('job.exit','lease.exit'))
assert 'cross-PW committed target state differs' in read(old/'run/failure.json')['error']
assert sha(A/'t1-pw2-iq1-state-v3-spare-review.json')=='e346845ddbbd385f7e20a54391c1a78b039ff53db4174b48826b412f80eabb22'
assert sha(A/'t1-pw2-iq1-state-v3-spare-review-addendum.json')=='9b747ac093504e1a8751222405e35f2bb2565b53a40ed34a425a44be17e42527'
reports=[]
for index,pw in enumerate((0,2)):
 O=R/f'{index:02d}-PW{pw}/00-T1';assert read(O/'identity.json')['elf']==ELF
 info=read(O/'info.json');cfg=read(O/'configuration.json');flags=cfg['flags'];env=read(O/'runtime-environment.json');cmd=read(O/'command.json')
 assert env['controlled']==flags and env['HIP_VISIBLE_DEVICES']=='0,1,2,3' and env['IQ_MT_MIN']=='1'
 for k,v in {'context':'393216','kv':'int8','kv_resident':'32768','spec':'6','mtp_max':'2','lookup':'0','prefill_cap':'4096','prefill_stages':'4','prefill_pipe':'0'}.items():assert info[k]==v
 for k,v in {'STRATA_UD_T1_CPU_ROLE_VIEW':'1','STRATA_IQ_MT_MIN':'1','STRATA_PENALTY_PW2':'1','STRATA_KNOWN_PP4':'0','STRATA_PIPELINE_COUPLED':'0','STRATA_MTP_STAGE0':'0','STRATA_STATE_HASH':'1','STRATA_STATE_HASH_ALL_OWNERS':'1','STRATA_ROUTE_TAIL_SKIP':'0'}.items():assert flags[k]==v
 for k,v in {'--pipeline-windows':'2','--spec':'6','--mtp-max-t':'2','--layer-split':'10,23,36','--vram-reserve-mib':'1600','--vram-reserve-later-mib':'2300','--pcie-frac':'0','--adapt-every':'0','--suffix-draft':'0'}.items():assert cmd.count(k)==1 and cmd[cmd.index(k)+1]==v
 assert '--loop-adapter' not in cmd and '--no-prefill-borrow' in cmd
 log=(O/'engine.log').read_text();assert not re.search(r'(?i)(illegal address|CUDA error|HIP error|ERR reading state fingerprint)',log)
 assert [int(x) for x in re.findall(r'expert cache (\d+) slots',log)]==[4271,4026,4098,3549]
 rr=rows(O/'requests.jsonl');ii=rows(O/'inputs.jsonl');wire=rows(O/'protocol.jsonl');assert [x['tag'] for x in rr]==[x['tag'] for x in ii]==TAGS
 raw={};scoped={};dispatch={};parts={};derived=[]
 for r,inp in zip(rr,ii):
  tag=r['tag'];assert r['requested_pw']==pw and r['force_miss']==0 and r['ckpt'] is (tag!='warm-I06')
  assert (r['n'],r['cap'],r['ckpt'])==(inp['n'],inp['cap'],inp['ckpt'])
  assert inp['n']==len(inp['ids']) and inp['ids_sha256']==hashlib.sha256(','.join(map(str,inp['ids'])).encode()).hexdigest()
  events=[x for x in wire if x['tag']==tag];tokens=[int(x['line'][2:]) for x in events if x['line'].startswith('T ')]
  assert tokens==r['tokens'] and all(0<=x<248320 for x in tokens)
  done=[x for x in events if x['line'].startswith('DONE ')];assert len(done)==1;d=done[0]['line'].split();assert len(d)==18 and len(tokens)==int(d[1])
  parsed=dict(n=int(d[2]),pp_ms=float(d[3]),tg_ms=float(d[4]),finish=d[5],accepted=int(d[6]),offered=int(d[7]),reused=int(d[8]),cache_hits=int(d[9]),cache_lookups=int(d[10]),ram_blobs=int(d[11]),file_blobs=int(d[12]),file_MB=float(d[13]),read_n=int(d[14]),offloaded=int(d[15]));parsed.update({k:int(v) for k,v in (x.split('=',1) for x in d[16:])})
  assert all(r[k]==v for k,v in parsed.items()) and r['resume']==r['reused'] and r['read_n']==r['n']-r['resume']
  assert r['finish'] in ('stop','length') and r['offloaded']==0 and r['stop_ms'] is None
  assert [int(x['line'].split()[1]) for x in events if x['line'].startswith('RESUME ')]==[r['resume']]
  assert [[int(x['line'].split()[1]),int(x['line'].split()[2])] for x in events if x['line'].startswith('PP ')]==r['pp_progress']
  start=log.index('T1_REQUEST_START '+tag+'\n');end=log.index('T1_REQUEST_END '+tag+'\n',start);part=log[start:end];parts[tag]=part
  assert f'strata pipeline switch: pw={pw} ' in part and ' force_miss=0 ' in part
  state=[];pending=None
  for line in part.splitlines():
   if line.startswith('strata serve: STATE_HASH_OWNER '):assert pending is None;pending=fields(line)
   elif line.startswith('strata serve: STATE_HASH '):assert pending is not None;state.append(dict(owner=pending,state=fields(line)));pending=None
  assert pending is None and len(state)==4
  assert [x['owner']['owner'] for x in state]==[x['owner']['device'] for x in state]==['0','1','2','3']
  assert [x['owner']['layers'] for x in state]==['0:10','10:23','23:36','36:48']
  assert [int(x['owner']['qsa']) for x in state]==[2,3,4,3] and [int(x['owner']['gdn_rows']) for x in state]==[8,10,9,9]
  L=r['n']-1+len(tokens)
  for x in state:
   assert set(x['owner'])==set(OWNER)|{'block_pos','residual'} and set(x['state'])==set(COMMITTED)|{'mtp','stale','pooled_full'}
   assert int(x['state']['L'])==L
   if tag in ('short-to-L244','snapshot-live-L10260'):assert x['owner']['block_pos']==fnv(struct.pack('<i',L-4)*int(x['owner']['qsa']))
  raw[tag]=state;scoped[tag]=[dict(owner={k:x['owner'][k] for k in OWNER},state={k:x['state'][k] for k in COMMITTED}) for x in state]
  pipeline=re.findall(r'(?m)^strata pipeline: (\d+) windows in ([0-9.]+) ms \(([0-9.]+) ms/window\): (\d+) speculative, (\d+) on the path, (\d+) rolled back, (\d+) below the gate \(theta ([0-9.]+)\)$',part)
  assert len(pipeline)==(1 if pw==2 else 0);dispatch[tag]=pipeline
  if pipeline:assert int(pipeline[0][3])==int(pipeline[0][4])+int(pipeline[0][5])
  derived.append(dict(tag=tag,L=L,n=r['n'],cap=r['cap'],output_tokens=len(tokens),tokens_sha256=hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest(),input_sha256=inp['ids_sha256'],resume=r['resume'],read_n=r['read_n'],PP_partition=r['pp_progress'],finish=r['finish'],accepted=r['accepted'],offered=r['offered']))
 by={x['tag']:x for x in rr};ip={x['tag']:x for x in ii}
 for first,after,L in [('ragged-C04-cap2','short-to-L243',242),('short-to-L243','short-to-L244',243),('snapshot-append405','snapshot-live-L10259',10258),('snapshot-live-L10259','snapshot-live-L10260',10259)]:
  assert ip[after]['ids']==ip[first]['ids']+by[first]['tokens'] and by[after]['resume']==L and by[after]['read_n']==1
 for tag in ('ragged-C04-cap2','snapshot-detour'):assert by[tag]['pp_progress']==[[234,241],[240,241]] and by[tag]['resume']==0
 assert scoped['ragged-C04-cap2']==scoped['snapshot-detour'] and by['ragged-C04-cap2']['tokens']==by['snapshot-detour']['tokens']
 for tag in ('short-to-L243','short-to-L244','snapshot-live-L10260'):assert 'conversation cache: restored ' not in parts[tag] and 'conversation cache: parked ' not in parts[tag]
 park=[fields(x) for x in parts['snapshot-detour'].splitlines() if x.startswith('strata trace: snapshot park')];assert len(park)==4 and all(x['tokens']=='10258' for x in park)
 snaps=[fields(x) for x in parts['snapshot-live-L10259'].splitlines() if x.startswith('strata serve: PP4_SNAPSHOT_VERIFY ')];assert len(snaps)==4 and all(x['tokens']=='10258' and x['readback']=='ok' for x in snaps)
 assert [x['draft'] for x in snaps]==['0','0','0','1']
 draft=[fields(x) for x in parts['snapshot-live-L10259'].splitlines() if x.startswith('strata serve: SNAPSHOT_VERIFY ')];assert len(draft)==1 and draft[0]['cells']=='10260' and draft[0]['mode']=='2'
 assert 'conversation cache: restored 10258 tokens (live)' in parts['snapshot-live-L10259']
 if pw==2:assert sum(int(x[3]) for v in dispatch.values() for x in v)>0 and sum(int(x[5]) for v in dispatch.values() for x in v)>0
 reports.append(dict(pw=pw,raw_state=raw,committed_state=scoped,dispatch=dispatch,snapshot_readbacks=snaps,rows=derived,actual_rows=rr,inputs=ii))
a,b=reports;assert a['inputs']==b['inputs'] and a['committed_state']==b['committed_state']
for x,y in zip(a['actual_rows'],b['actual_rows']):assert all(x[k]==y[k] for k in ('tag','n','cap','ckpt','tokens','text','finish','resume','reused','read_n','pp_progress'))
differences=[]
for tag in TAGS:
 for x,y in zip(a['raw_state'][tag],b['raw_state'][tag]):
  for group in ('owner','state'):
   for k,v in x[group].items():
    if v!=y[group][k]:differences.append(dict(tag=tag,owner=x['owner']['owner'],group=group,key=k,PW0=v,PW2=y[group][k]))
  if tag in ('short-to-L244','snapshot-live-L10260'):assert x['owner']['block_pos']==y['owner']['block_pos'] and x['state']['pooled_full']==y['state']['pooled_full']
  if tag=='snapshot-live-L10259':assert x['state']['pooled_full']==y['state']['pooled_full']
assert any(x['tag'] in ('ragged-C04-cap2','snapshot-append405') and x['key']=='pooled_full' for x in differences)
assert differences==read(R/'summary.json')['raw_differences']
for r in reports:r.pop('actual_rows');r.pop('inputs')
out=dict(status='ROOT_T1_PW2_IQ1_QSA_BOUNDARY_CONTINUATION_PASS',packet=NAME,ELF=ELF,manifest_sha256=sha(H/'manifest.json'),archive_sha256=receipt['sha256'],archive_files_verified=len(members),requests_verified=18,reports=reports,raw_differences=differences,original_strict_state_v3='FAIL preserved',committed_fields=list(COMMITTED),physical_frontier_difference_exercised=True,fixed_actual_inputs_and_outputs_exact=True,all_four_owners_committed_state_exact=True,canonical_spare_after_live_remount_exact=True,physical_rows_after_completed_L244_L10260_exact=True,source_scope='Pinned ordinary fast-select path; value noninterference of dirty spare, block_pos is write-only rotation record; no claim about generic --no-fast-select scorer.',selected_I15_recovered=True,raw_MTP_bitwise_qualified=False,full_physical_state_bitwise_qualified=False,first_logits_qualified=False,AgentOps_qualified=False,production_promoted=False,clean_timing=False)
(A/(NAME+'-root-analysis.json')).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ('reports','raw_differences')},ensure_ascii=False,indent=2))
