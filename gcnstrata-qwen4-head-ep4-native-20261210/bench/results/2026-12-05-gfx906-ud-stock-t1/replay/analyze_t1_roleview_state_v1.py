#!/usr/bin/env python3
"""Root replay from native wire/logs and binary logits; no imported gate assertions."""
from pathlib import Path
import hashlib,json,re
A=Path(__import__('os').environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent))
P=A/'t1-roleview-i15-state-v1-raw'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(x)for x in Path(p).read_text().splitlines()]
def fields(s):return dict(re.findall(r'(\w+)=([^\s]+)',s))
manifest=read(P/'harness/manifest.json')
for n,h in manifest['files'].items():assert sha(P/'harness'/n)==h,n
for n in ('job.exit','lease.exit'):assert(P/'harness'/n).read_text().strip()=='0'
build=read(P/'harness/build-receipt.json')
assert build['ELF']=='5c0f8ce652d2baf5480241761a8705c63a8a12794f5c7720d99f78d6d4a18378'
assert read(P/'run/summary.json')['status']=='T1_ROLEVIEW_FULL_STATE_PASS'
assert 'de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'in(P/'run/restored').read_text()
arms=[]
equal_fields=('tag','n','cap','tokens','text','finish','resume','reused','read_n','accepted','offered','cache_hits','cache_lookups','offloaded','chunk','experts_streamed')
for index,arm in enumerate(('C0','N1')):
 p=P/'run'/f'{index:02d}-{arm}'/'00-T1';rr=records(p/'requests.jsonl');ww=records(p/'protocol.jsonl');log=(p/'engine.log').read_text()
 assert len(rr)==13
 assert read(p/'identity.json')['elf']==build['ELF']
 cfg=read(p/'configuration.json');flags=cfg['flags']
 assert flags['STRATA_UD_T1_CPU_ROLE_VIEW']==str(int(arm=='N1'))
 for k,v in {'STRATA_ROUTE_TAIL_SKIP':'0','STRATA_STATE_HASH':'1','STRATA_STATE_HASH_ALL_OWNERS':'1','STRATA_PP4_SNAPSHOT_VERIFY':'1','STRATA_SNAPSHOT_VERIFY':'1'}.items():assert flags[k]==v,k
 info=read(p/'info.json');assert info['prefill_stages']=='4'and info['spec']=='2'and info['mtp_max']=='2'and info['lookup']=='0'and 'loop_passes'not in info
 states={};logits={};idx=0;snapshots={}
 for row in rr:
  tag=row['tag'];w=[x for x in ww if x['tag']==tag]
  ids=[int(x['line'].split()[1])for x in w if x['line'].startswith('T ')];assert ids==row['tokens']
  done=[x for x in w if x['line'].startswith('DONE ')];assert len(done)==1
  a=log.index('T1_REQUEST_START '+tag);b=log.index('T1_REQUEST_END '+tag,a);part=log[a:b];owner=None;items=[]
  for line in part.splitlines():
   if line.startswith('strata serve: STATE_HASH_OWNER '):assert owner is None;owner=fields(line)
   elif line.startswith('strata serve: STATE_HASH '):assert owner is not None;items.append(dict(owner=owner,state=fields(line)));owner=None
  assert owner is None
  if row['finish']!='cancel':
   assert len(items)==4,tag
   for key,want in {'owner':['0','1','2','3'],'device':['0','1','2','3'],'layers':['0:10','10:23','23:36','36:48'],'qsa':['2','3','4','3'],'gdn_rows':['8','10','9','9']}.items():assert [x['owner'][key]for x in items]==want,(tag,key)
   assert len({x['state']['L']for x in items})==1
   states[tag]=items
  if ids:
   f=p/f'first-logits.{idx}';assert f.stat().st_size==248320*4;logits[tag]=sha(f);idx+=1
  if tag=='snapshot-remount':
   sv=[fields(x)for x in part.splitlines()if x.startswith('strata serve: PP4_SNAPSHOT_VERIFY ')]
   assert len(sv)==4
   assert [x['layers']for x in sv]==['0:10','10:23','23:36','36:48']
   assert [x['draft']for x in sv]==['0','0','0','1']and all(x['readback']=='ok'for x in sv)
   mtp=[fields(x)for x in part.splitlines()if x.startswith('strata serve: SNAPSHOT_VERIFY ')]
   assert len(mtp)==1 and mtp[0]['mode']=='2'and mtp[0]['source']=='ram'
   assert 'conversation cache: restored 'in part
   assert row['reused']==10233 and row['read_n']==7 and row['n']==10240
   snapshots=dict(owners=sv,mtp=mtp[0],reuse=row['reused'],read=row['read_n'],text=row['text'])
 assert idx==12 and len(list(p.glob('first-logits.*')))==idx
 active={k:[dict(owner=x['owner'],state={a:b for a,b in x['state'].items()if a!='stale'})for x in vv]for k,vv in states.items()}
 bytag={x['tag']:x for x in rr}
 for first,after in [('coding-C04-256','reset-after-decode-STOP'),('coding-C01-256','reset-after-prefill-STOP')]:
  assert bytag[first]['tokens']==bytag[after]['tokens']and bytag[after]['resume']==0
  assert active[first]==active[after]and logits[first]==logits[after]
 assert bytag['STOP-decode']['finish']=='cancel'and 16<=len(bytag['STOP-decode']['tokens'])<=20
 assert bytag['STOP-prefill']['finish']=='cancel'and bytag['STOP-prefill']['read_n']<65536
 long=bytag['cold-262144'];assert long['n']==262144 and long['reused']==0
 assert json.loads(long['text'].replace('<|im_end|>',''))=={'revision':5,'route':'violet-delta','quota':7391}
 assert any(x['offered']>x['accepted']for x in rr),'rollback window coverage'
 arms.append(dict(arm=arm,rows=rr,state=states,active=active,logits=logits,snapshot=snapshots,info=info))
left,right=arms
for x,y in zip(left['rows'],right['rows']):
 assert x['tag']==y['tag']
 if x['finish']=='cancel':
  assert y['finish']=='cancel';n=min(len(x['tokens']),len(y['tokens']));assert x['tokens'][:n]==y['tokens'][:n]
 else:
  for k in equal_fields:assert x[k]==y[k],(x['tag'],k)
assert left['active']==right['active']and left['logits']==right['logits']
assert left['info']==right['info']
stale=[]
for tag in left['state']:
 for i,(x,y)in enumerate(zip(left['state'][tag],right['state'][tag])):
  if x['state']['stale']!=y['state']['stale']:stale.append(dict(tag=tag,owner=i,C0=x['state']['stale'],N1=y['state']['stale']))
out=dict(status='ROOT_T1_ROLEVIEW_STATE_REPLAY_PASS',candidate_ELF=build['ELF'],manifest_sha256=sha(P/'harness/manifest.json'),native_requests=26,noncancelled_owner_fingerprints=88,first_logits_dumps=24,actual_context=262144,all_owners_devices_layers_verified=True,exact_fields=equal_fields,exact_active_state=True,exact_first_logits=True,STOP_decode_prefill_reset=True,parked_remount_readback=True,MTP_accept_reject_coverage=True,remount=[x['snapshot']for x in arms],inactive_tail_differences=stale,raw_files={str(p.relative_to(P/'run')):sha(p)for p in sorted((P/'run').rglob('*'))if p.is_file()and p.name in('requests.jsonl','protocol.jsonl','engine.log','info.json','identity.json','configuration.json')},limits=['Diagnostic-only run: full state hashing extends wire DONE latency. Do not report its wire throughput as inference performance.','MTP raw hash is legacy [0,min(L,max_cells)) coverage; it may include inactive cells and is not a precise active frontier proof. Snapshot readback, accepted/rejected windows and exact follow-up requests supply functional MTP coverage.','residual hashes session/prefill scratch R, not verifier committed final_R.','stale hashes unused [L,end_page) host KV tails; original raw values are retained.','256K semantic output is 25 tokens, not sustained long decode.','HTTP AgentOps is a separate gate.'])
dest=A/'t1-roleview-i15-state-v1-root-analysis.json';dest.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k not in('raw_files','remount')},indent=2))
