#!/usr/bin/env python3
"""Independent raw SSE/native-leg replay of the bounded HTTP budget screen."""
from pathlib import Path
import hashlib,json,math,os,re,tarfile
A=Path(os.environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent))
NAME='t1-pw2-http-budget-screen-v1';P=A/(NAME+'-raw');H=P/'harness';R=P/'run'
ELF='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
SERVER='a6b5f0d452b2c80a5e0f0f4897cdc9adc2422065084e7b8a150e259c24ed9f9b'
FLAG='STRATA_HTTP_T1_PW2_BUDGET_NATURAL_DONE'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s]
def canonical(m):
 out={k:v for k,v in m.items() if k!='tool_calls'};calls=[]
 for x in m.get('tool_calls',[]):
  fn=dict(x['function']);fn['arguments']=json.loads(fn['arguments']);calls.append(fn)
 if calls:out['tool_calls']=calls
 return out
def parse_done(line):
 d=line.split();assert d[0]=='DONE' and len(d)==18
 x=dict(generated=int(d[1]),prompt_tokens=int(d[2]),prompt_ms=float(d[3]),decode_ms=float(d[4]),finish=d[5],drafts_accepted=int(d[6]),drafts_offered=int(d[7]),reused=int(d[8]),hits=int(d[9]),lookups=int(d[10]),ram_blobs=int(d[11]),file_blobs=int(d[12]),file_mb=float(d[13]),prompt_read=int(d[14]),offloaded=int(d[15]))
 x.update({k:int(v)for k,v in (s.split('=',1)for s in d[16:])});return x
receipt=read(A/(NAME+'-archive-receipt.json'));archive=A/(NAME+'-receipts.tar.gz')
assert sha(archive)==receipt['sha256']=='945e5dc02f8a88e5f640d5d78fccfa3c8a518075e2841916e0ec16ab65d632bb' and archive.stat().st_size==receipt['bytes']
members=set()
with tarfile.open(archive)as tar:
 for m in tar:
  if not m.isfile():continue
  assert not m.name.startswith('/') and '..'not in Path(m.name).parts
  members.add(m.name);assert hashlib.sha256(tar.extractfile(m).read()).hexdigest()==sha(P/m.name),m.name
assert members=={str(p.relative_to(P))for p in P.rglob('*')if p.is_file()}
assert sha(H/'manifest.json')=='9a3f635a236b059d0cf66014b9681a05f6392673dd9be389b76b006755ca122a'
for n,h in read(H/'manifest.json')['files'].items():assert sha(H/n)==h,n
assert all((H/n).read_text().strip()=='0'for n in ('job.exit','lease.exit'))
restored=read(H/'lease-restored-identity.json')
assert restored['actual_elf']=='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
assert restored['authenticated_health']['authenticated'] and restored['authenticated_health']['unauthenticated']==401
assert 'Authenticated text smoke passed'in(R/'restore.log').read_text()
reports=[];metadata=[];all_legs=[]
for index,arm in enumerate(('C0','N1')):
 O=R/f'{index:02d}-{arm}';obs=read(O/'replay/observer.json');src=read(O/'server-source.json');meta=read(O/'runtime-evidence.json')
 assert obs['actual_running_ELF']==ELF and obs['server_sha256']==src['server_sha256']==SERVER
 assert obs['native_generate_function_unchanged'] and obs['iterator_yield_close_unwrapped'] and obs['stdin_write_and_queue_get_only']
 assert obs['diagnostic_IO_included_in_HTTP_wall'] and not obs['full_observer_overhead_measured']
 assert src['effective_engine_environment_exact'] and src['service_observed_before_listen']
 info=obs['native_info'];env=src['runtime_flags'];cmd=obs['native_args']
 # The native observer intentionally records five allowed keys; the service
 # observation separately verifies the full controlled spawn environment.
 assert all(env[k]==v for k,v in obs['model_owned_environment'].items())
 for k,v in {'context':393216,'kv':'int8','kv_resident':32768,'spec':6,'mtp_max':2,'lookup':0,'prefill_cap':4096,'prefill_stages':4,'prefill_pipe':0}.items():assert info[k]==v
 for k,v in {FLAG:str(index),'STRATA_UD_T1_CPU_ROLE_VIEW':'1','STRATA_IQ_MT_MIN':'1','STRATA_PENALTY_PW2':'1','STRATA_KNOWN_PP4':'0','STRATA_ROUTE_TAIL_SKIP':'0'}.items():assert env[k]==v
 assert '--loop-adapter' not in cmd and '--no-prefill-borrow'in cmd
 assert meta['owner_slots']==[4271,4026,4098,3549] and meta['native_requests']==5
 admission=read(O/'budget-admission.json');assert admission['admitted']==bool(index)
 quit=read(O/'native-quit.json');assert quit['natural_exit'] and quit['native_exit_code']==0 and not quit['timeout']
 assert read(O/'completed-http-status.json')==dict(busy=False,queued=0)
 assert read(O/'secret-hygiene.json')['status']=='PASS'
 legs=records(O/'native-legs.jsonl');native_done=records(O/'native-done.jsonl');assert len(legs)==len(native_done)==5
 for leg,done in zip(legs,native_done):
  parsed=parse_done(leg['raw_done']);assert parsed==leg['done']==done['parsed'] and leg['raw_done']==done['raw']
  assert leg['sequence']==done['sequence'] and parsed['generated']==len(leg['native_T_ids'])
  assert parsed['prompt_tokens']==len(leg['prompt_ids'])==leg['prompt_tokens']
  assert parsed['prompt_read']==parsed['prompt_tokens']-parsed['reused']
  assert parsed['offloaded']==0 and 0<=parsed['drafts_accepted']<=parsed['drafts_offered']
  assert all(math.isfinite(parsed[k])for k in('prompt_ms','decode_ms','file_mb'))
 turns=[]
 for turn in (1,2,3):
  D=O/'replay'/f'turn-{turn:02d}';req=read(D/'request.json');res=read(D/'response.json');part=read(D/'native-legs.json')
  assert (D/'request.json').read_bytes()==(H/'replay/inputs'/f'turn-{turn:02d}/request.json').read_bytes()
  assert req['max_tokens']==4096 and req['seed']==1234
  assert part==([legs[turn]]if turn<3 else legs[3:])
  assert part[0]['prompt_tokens']==(1057,3076,5248)[turn-1] and part[0]['native_cap']==(3072 if index else 4096)
  chunks=records(D/'chunks.jsonl');events=[x['event']for x in chunks]
  sse=[json.loads(line[6:])for line in(D/'response.sse').read_text().splitlines()if line.startswith('data: ')and line[6:]!='[DONE]']
  assert sse==events and all(x['elapsed_s']>=0 for x in chunks)
  content='';reasoning='';calls={};finish=None;usage=None
  for e in events:
   if e.get('usage') is not None:usage=e['usage']
   for choice in e.get('choices',[]):
    delta=choice.get('delta',{});content+=delta.get('content')or'';reasoning+=delta.get('reasoning_content')or''
    for call in delta.get('tool_calls',[]):
     item=calls.setdefault(call['index'],dict(id='',type='function',function=dict(name='',arguments='')))
     for k in ('id','type'):
      if call.get(k):item[k]=call[k]
     for k,v in call.get('function',{}).items():
      if v:item['function'][k]+=v
    if choice.get('finish_reason') is not None:finish=choice['finish_reason']
  assert content==(res['message'].get('content')or'') and reasoning==(res['message'].get('reasoning_content')or'')
  assert [calls[k]for k in sorted(calls)]==res['message'].get('tool_calls',[])
  assert finish==res['finish_reason'] and usage==res['usage']
  pp=sum(x['done']['prompt_ms']for x in part);tg=sum(x['done']['decode_ms']for x in part)
  assert abs(pp-res['timings']['prompt_ms'])<.21 and abs(tg-res['timings']['predicted_ms'])<.21
  turns.append(dict(turn=turn,HTTP_s=res['http_elapsed_s'],native_PP_ms=pp,native_TG_ms=tg,native_vs_HTTP_residual_ms=1000*res['http_elapsed_s']-pp-tg,finish=finish,usage=usage,canonical_message=canonical(res['message'])))
 a,b=legs[3:];exposed=read(O/'replay/turn-03/exposed-reasoning-ids.json')
 assert len(exposed)==3072 and b['prompt_ids']==a['prompt_ids']+exposed+obs['wrap_ids']
 assert len(obs['wrap_ids'])==18 and exposed==a['native_T_ids'][:3072]
 assert b['prompt_tokens']==8338 and b['native_cap']==1006
 assert turns[2]['usage']['completion_tokens']==3072+18+b['done']['generated']
 if index:assert (len(a['native_T_ids']),a['done']['finish'],a['stop_writes'],b['done']['reused'],b['done']['prompt_read'])==(3072,'length',0,8319,19)
 else:assert len(a['native_T_ids'])>=3072 and a['stop_writes']>=1
 reports.append(dict(arm=arm,turns=turns,first_leg_generated=len(a['native_T_ids']),first_leg_finish=a['done']['finish'],first_leg_STOP_writes=a['stop_writes'],continuation_reused=b['done']['reused'],continuation_read=b['done']['prompt_read'],continuation_PP_ms=b['done']['prompt_ms'],exposed_ids_sha256=sha(O/'replay/turn-03/exposed-reasoning-ids.json'),natural_QUIT=True))
 metadata.append(dict(obs,full_runtime_flags=env));all_legs.append(legs)
assert metadata[0]['native_args']==metadata[1]['native_args']
assert {k:v for k,v in metadata[0]['model_owned_environment'].items()if k!=FLAG}=={k:v for k,v in metadata[1]['model_owned_environment'].items()if k!=FLAG}
assert {k:v for k,v in metadata[0]['full_runtime_flags'].items()if k!=FLAG}=={k:v for k,v in metadata[1]['full_runtime_flags'].items()if k!=FLAG}
assert all_legs[0][3]['native_T_ids'][:3072]==all_legs[1][3]['native_T_ids'][:3072]
assert all_legs[0][4]['prompt_ids']==all_legs[1][4]['prompt_ids']
comparison=[]
for a,b in zip(reports[0]['turns'],reports[1]['turns']):
 exact=all(a[k]==b[k]for k in ('canonical_message','finish','usage'))
 if a['turn']<3:assert exact
 comparison.append(dict(turn=a['turn'],canonical_message_finish_usage_equal=exact,HTTP_s=[a['HTTP_s'],b['HTTP_s']],native_PP_ms=[a['native_PP_ms'],b['native_PP_ms']],native_TG_ms=[a['native_TG_ms'],b['native_TG_ms']],HTTP_change_percent=100*(b['HTTP_s']/a['HTTP_s']-1)))
for report in reports:
 for row in report['turns']:row.pop('canonical_message')
out=dict(status='ROOT_T1_HTTP_BUDGET_MECHANISM_PASS_OUTPUT_DIVERGENCE',packet=NAME,archive_sha256=receipt['sha256'],archive_files_verified=len(members),ELF=ELF,server_sha256=SERVER,arms=reports,comparison=comparison,one_changed_flag=True,reasoning_prefix3072_exact=True,wrap_prompt8338_exact=True,actual_control_replay_loss=reports[0]['continuation_read']>19,selected_I15_recovered=True,decision='Mechanism works on observed PW2 STOP overshoot. Repeat paired timing and run full unchanged-budget AgentOps quality before considering deployment.',limits=['Single diagnostic pair, observer serialization included in HTTP wall.','Natural native cap changes retained-state/prefill policy; final tool calls and completion counts differ, so no exact arithmetic or same-work E2E speedup claim.','This replay executes no model tools or task tests.','Timing reduction includes different completion lengths; replay PP reduction is separately measured.','State, sampled policy, long-context and production qualification do not follow from this bounded screen.'],AgentOps_qualified=False,production_promoted=False)
(A/(NAME+'-root-analysis.json')).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k!='arms'},ensure_ascii=False,indent=2))
