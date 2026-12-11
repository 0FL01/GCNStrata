#!/usr/bin/env python3
"""Independent NC-only replay of frozen feedback/pipe heldout results. No network or execution of the harness."""
from pathlib import Path
import argparse,ast,copy,hashlib,importlib.util,json,math,re,sys,tarfile

A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
NAME='t1-pw2-feedback-pipe-heldout-v1';D=A/NAME;RAW=A/(NAME+'-raw');R=RAW/'run'
ELF='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
MANIFEST='a593b12f0a79657e1031dc22d337e320fc883d02c0413badfb82f8123f273601'
ARCHIVE='a32ac358adeb3cff0159ca20361c39922cb96f9fe358dc904e8f2e608b207085'
TASKS=['save-retry-liveness','logit-bias-cache-identity']
OUT=A/(NAME+'-independent-result-review.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def lines(p):return [json.loads(s)for s in Path(p).read_text().splitlines()if s]
def jbytes(x):return (json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode()
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def archive(path,root,expected,raw=False):
 assert sha(path)==expected
 files={str(p.relative_to(root)):p for p in root.rglob('*')if p.is_file()}
 inventory={};mode_differences=[]
 with tarfile.open(path,'r:gz')as t:
  members=t.getmembers();assert len(members)==len({m.name for m in members})
  for m in members:
   assert m.isfile()and not Path(m.name).is_absolute()and '..'not in Path(m.name).parts
   p=files[m.name];data=t.extractfile(m).read();assert data==p.read_bytes(),m.name
   assert m.size==p.stat().st_size,m.name
   if m.mode!=p.stat().st_mode&0o777:
    assert raw and (m.mode,p.stat().st_mode&0o777)==(0o664,0o644),m.name
    mode_differences.append(dict(path=m.name,archive_mode=oct(m.mode),NC_mode=oct(p.stat().st_mode&0o777)))
   inventory[m.name]=hashlib.sha256(data).hexdigest()
 assert set(inventory)==set(files)
 return inventory,mode_differences


def canonical_message(message):
 out={k:v for k,v in message.items()if k!='tool_calls'}
 if message.get('tool_calls'):
  calls=[]
  for c in message['tool_calls']:
   fn=dict(c['function'])
   try:fn['arguments']=json.loads(fn['arguments'])
   except ValueError:pass
   calls.append(fn)
  out['tool_calls']=calls
 return out


def canonical_request(request):
 request=copy.deepcopy(request);ids={}
 for m in request['messages']:
  for c in m.get('tool_calls',[]):
   original=c['id'];assert original not in ids;ids[original]=f'call-{len(ids)+1}';c['id']=ids[original]
  if m['role']=='tool':assert m['tool_call_id']in ids;m['tool_call_id']=ids[m['tool_call_id']]
 return request


def sse_replay(turn):
 chunks=lines(turn/'chunks.jsonl');events=[];pieces=[];done=False
 for line in (turn/'response.sse').read_bytes().splitlines(keepends=True):
  if line in(b'\n',b'\r\n'):
   if not pieces:continue
   event='\n'.join(pieces);pieces=[]
   if event=='[DONE]':done=True;break
   events.append(json.loads(event))
  elif line.startswith(b'data:'):pieces.append(line[5:].strip().decode())
 assert done and [c['event']for c in chunks]==events
 content=[];reasoning=[];calls={};usage=None;timings=None;finish=None;model=None
 for e in events:
  assert not e.get('error');usage=e.get('usage')or usage;timings=e.get('timings')or timings;model=e.get('model')or model
  for choice in e.get('choices',[]):
   assert choice.get('index',0)==0;delta=choice.get('delta')or{}
   content.append(delta.get('content')or'');reasoning.append(delta.get('reasoning_content')or'')
   for c in delta.get('tool_calls')or[]:
    n=c['index'];assert type(n)is int and 0<=n<16
    current=calls.setdefault(n,dict(id='',type='function',function=dict(name='',arguments='')))
    if c.get('id'):
     assert not current['id']or current['id']==c['id'];current['id']=c['id']
    for k in ('name','arguments'):current['function'][k]+=(c.get('function')or{}).get(k)or''
   finish=choice.get('finish_reason')or finish
 message=dict(role='assistant',content=''.join(content)or None)
 if reasoning:message['reasoning_content']=''.join(reasoning)
 if calls:message['tool_calls']=[calls[k]for k in sorted(calls)]
 response=read(turn/'response.json');request=read(turn/'request.json')
 assert response['message']==message and response['usage']==usage and response['timings']==timings
 assert response['finish_reason']==finish and response['response_model']==model
 assert response['request_sha256']==hashlib.sha256(jbytes(request)).hexdigest()
 return request,response,len(events)


def done_replay(out):
 rows=lines(out/'native-done.jsonl');parsed=[]
 for index,r in enumerate(rows,1):
  assert r['sequence']==index
  w=r['raw'].split();assert len(w)==18 and w[0]=='DONE'
  p=dict(generated=int(w[1]),prompt_tokens=int(w[2]),prompt_ms=float(w[3]),decode_ms=float(w[4]),finish=w[5],
   drafts_accepted=int(w[6]),drafts_offered=int(w[7]),reused=int(w[8]),hits=int(w[9]),lookups=int(w[10]),
   ram_blobs=int(w[11]),file_blobs=int(w[12]),file_mb=float(w[13]),prompt_read=int(w[14]),offloaded=int(w[15]))
  extras=dict(v.split('=',1)for v in w[16:]);assert set(extras)=={'chunk','experts_streamed'}
  p.update({k:int(v)for k,v in extras.items()});assert p==r['parsed']
  assert p['finish']in('stop','length','cancel')and 0<=p['drafts_accepted']<=p['drafts_offered']
  assert 0<=p['reused']<=p['prompt_tokens']<=393216
  assert 0<=p['prompt_read']<=p['prompt_tokens']-p['reused']
  if p['finish']!='cancel':assert p['prompt_read']==p['prompt_tokens']-p['reused']
  assert 0<=p['chunk']<=min(4096,p['prompt_tokens']-p['reused'])
  assert all(math.isfinite(p[k])and p[k]>=0 for k in('prompt_ms','decode_ms','file_mb'))
  parsed.append(p)
 ignored={'prompt_ms','decode_ms','file_blobs','file_mb'}
 return parsed,[{k:v for k,v in p.items()if k not in ignored}for p in parsed]


def analyze():
 assert not sys.flags.optimize;sys.dont_write_bytecode=True
 manifest=read(D/'manifest.json');assert sha(D/'manifest.json')==MANIFEST and manifest['frozen']is True
 for n,h in manifest['files'].items():assert sha(D/n)==h,n
 input_receipt=read(A/(NAME+'-input-receipt.json'))
 input_files,input_modes=archive(A/(NAME+'-input.tar.gz'),D,input_receipt['sha256']);assert not input_modes
 assert len(manifest['files'])==164 and len(input_files)==165
 raw_files,raw_mode_differences=archive(A/(NAME+'-receipts.tar.gz'),RAW,ARCHIVE,raw=True);assert len(raw_files)==1105
 for name,pin in manifest['files'].items():assert sha(RAW/'harness'/name)==pin,name
 assert sha(RAW/'harness/manifest.json')==MANIFEST
 assert (RAW/'harness/job.exit').read_text().strip()==(RAW/'harness/lease.exit').read_text().strip()=='1'
 failure=read(R/'failure.json');assert failure['completed']==['C0','N1','P1']and 'line 154, in pipe_policy'in failure['traceback']
 assert not(R/'summary.json').exists()and not(R/'comparison.json').exists()
 # These imported frozen modules perform only file/JSON calculations here, never main/launch.
 sys.path.insert(0,str(D));import runtime_config as rc,evidence,feedback_evidence
 assert sha(D/'fixture/harness.py')=='85e29cdc4678147298466e0c5bbe94487c448d0a9bbcd408537ca5dde99a15c8'
 assert sha(D/'t1_diagnostic_feedback_v1.py')=='4f98a5e7faceb59704f850fd8a4a84d175f26e76326d4b407e0209f699d5b7a3'
 spec=read(D/'fixture/bundle/manifest.json');specs={t['id']:t for t in spec['tasks']}
 for t in TASKS:
  for rel,pin in specs[t]['golden_files'].items():
   current=D/'fixture/bundle/golden'/t/rel;original=A/'t1-heldout-fixtures-v1/bundle/golden'/t/rel
   assert sha(current)==sha(original)==pin
 before=dict(raw_files);arms=[];requests={};responses={};signatures=[];SSE_events=0
 for index,arm in enumerate(rc.ARMS):
  out=R/f'{index:02d}-{arm}';run=read(out/'agentops/run.json');source=read(out/'server-source.json');cfg=read(out/'http-config.json')
  assert run['all_passed']is True and run['classification']=='checkpoint'
  assert run['selected_tasks']==TASKS and run['harness_sha256']==sha(D/'fixture/harness.py')
  assert run['limits']==dict(max_turns=12,max_tokens=4096,task_timeout=900,request_timeout=240,test_timeout=45)
  assert run['sampling']==dict(temperature=0.0,top_p=1.0,top_k=1,seed=1234,reasoning_effort='high')
  assert run['bundle_sha256']==sha(D/'fixture/bundle/manifest.json')
  assert run['golden_runner_sha256']==sha(D/'fixture/golden_runner.py')
  evidence.validate_source(source,cfg,arm,rc,sha(out/'http-config.json'))
  assert type(source['native_info']['prefill_pipe'])is int and source['native_info']['prefill_pipe']==(768 if arm=='P1'else 0)
  assert 'STRATA_IQ_MT_MIN'not in source['runtime_flags']and 'STRATA_IQ3S_MT1'not in source['runtime_flags']
  ready=read(out/'ready.json');assert ready['auth401']is True and ready['actual_running_elf_sha256']==ELF
  assert read(out/'completed-http-status.json')==dict(busy=False,queued=0)
  assert read(out/'secret-hygiene.json')['status']=='PASS'
  evidence.validate_quit(read(out/'native-quit.json'))
  native,native_signature=done_replay(out);signatures.append(native_signature)
  runtime=evidence.validate_runtime((out/'engine.log').read_text(),lines(out/'native-done.jsonl'),arm)
  assert runtime['owner_slots']==[4271,4026,4098,3549]
  feedback=feedback_evidence.audit(out);assert feedback==read(out/'feedback-evidence.json')
  tasks=[]
  for summary in run['results']:
   task=summary['task_id'];work=out/'agentops'/task;sp=specs[task]
   assert summary['status']=='passed'and summary['tool_argument_errors']==0
   assert summary==read(work/'summary.json')
   assert sha(work/'trajectory.json')==summary['trajectory_sha256']
   assert sha(work/'raw-trajectory.json')==summary['raw_trajectory_sha256']
   actual={str(p.relative_to(work/'work')):sha(p)for p in(work/'work').rglob('*')if p.is_file()}
   assert set(actual)==set(spec['files'])
   for rel,h in actual.items():
    if rel in sp['allowed_write']:assert h==summary['final_hashes'][rel]
    else:assert h==spec['files'][rel],(arm,task,rel)
   tests=[]
   for p in sorted(work.glob('test-*/receipt.json')):
    receipt=read(p);result=receipt['result'];assert receipt['checkout_before']==receipt['checkout_after']
    assert result['test_ids']==sp['test_ids']and result['tests_run']==sp['expected_tests']
    assert receipt['image_id']==run['image_id']
    cmd=receipt['command'];assert '--network=none'in cmd and '--read-only'in cmd and '--memory=512m'in cmd and '--cpus=1'in cmd
    assert '--device'not in cmd and '/dev/kfd'not in ' '.join(cmd)
    tests.append(dict(receipt=str(p.relative_to(RAW)),sha256=sha(p),ok=result['ok'],tests=result['tests_run']))
   assert tests and tests[-1]['ok']is True
   assert read(work/'initial-bad-tests/receipt.json')['result']['ok']is False
   final=read(RAW/tests[-1]['receipt'])
   assert final['checkout_after']==actual and final['exit_code']==0
   observed_requests=[];observed_responses=[];usage=[];model_trajectory=[];tool_count=0
   for turn in sorted(work.glob('turn-*')):
    request,response,events=sse_replay(turn);SSE_events+=events
    for key,value in dict(max_tokens=4096,reasoning_effort='high',seed=1234,temperature=0.0,top_p=1.0,top_k=1).items():assert request[key]==value
    observed_requests.append(canonical_request(request));observed_responses.append(dict(message=canonical_message(response['message']),usage=response['usage'],finish_reason=response['finish_reason']))
    usage.append(response['usage']);model_trajectory.append(dict(assistant=canonical_message(response['message']),finish_reason=response['finish_reason']))
    for p in sorted(turn.glob('tool-*.json')):
     t=read(p);tool_count+=1
     normalized=feedback_evidence.normalize_test_feedback(t['result'])[0]if t['name']=='run_tests'else t['result']
     model_trajectory.append(dict(tool=t['name'],result=normalized))
   assert model_trajectory==read(work/'trajectory.json')
   assert len(observed_requests)==summary['turns']and tool_count==summary['tool_calls']and usage==summary['usage']
   requests[(arm,task)]=observed_requests;responses[(arm,task)]=observed_responses
   tasks.append(dict(task_id=task,first_tests_pass_wall_s=summary['first_tests_pass_wall_s'],
    turns=summary['turns'],tool_calls=summary['tool_calls'],tool_argument_errors=summary['tool_argument_errors'],
    completion_tokens=sum(x['completion_tokens']for x in usage),prompt_tokens=sum(x['prompt_tokens']for x in usage),
    final_hashes=summary['final_hashes'],model_trajectory_sha256=summary['trajectory_sha256'],
    raw_trajectory_sha256=summary['raw_trajectory_sha256'],golden_test_receipts=tests))
  arms.append(dict(arm=arm,tasks=tasks,total_tests_pass_s=sum(t['first_tests_pass_wall_s']for t in tasks),
   completion_tokens=sum(t['completion_tokens']for t in tasks),turns=sum(t['turns']for t in tasks),
   tools=sum(t['tool_calls']for t in tasks),native_requests=len(native),
   native_sequential_PP_ms_including_warmup=sum(x['prompt_ms']for x in native),
   native_sequential_TG_ms_including_warmup=sum(x['decode_ms']for x in native),
   observed_prefill_pipe=source['native_info']['prefill_pipe'],feedback=feedback,
   direct_layers=runtime['direct_layers'],owner_slots=runtime['owner_slots']))
 # Independent comparison plus re-execution of the frozen pure evidence comparator.
 for task in TASKS:
  assert requests[('C0',task)]==requests[('N1',task)]
  assert responses[('C0',task)]==responses[('N1',task)]
 assert len(signatures[0])==len(signatures[1])==21
 accounting_differences=[]
 for seq,(x,y)in enumerate(zip(signatures[0],signatures[1]),1):
  delta={k:dict(C0=x[k],N1=y[k])for k in x if x[k]!=y[k]}
  assert set(delta)<= {'hits','lookups'},(seq,delta)
  if delta:accounting_differences.append(dict(sequence=seq,fields=delta))
 assert len(accounting_differences)==20
 old_comparison=evidence.compare_observed([R/'00-C0',R/'01-N1'])
 assert old_comparison['application_history_source_usage_exact']is True
 assert old_comparison['resident_placement_exact']is True
 assert old_comparison['native_DONE_cache_MTP_exact']is False and old_comparison['all_observed_exact']is False
 observations=[read(R/f'{i:02d}-{arm}'/'server-source.json')for i,arm in enumerate(rc.ARMS)]
 configs=[read(R/f'{i:02d}-{arm}'/'http-config.json')for i,arm in enumerate(rc.ARMS)]
 evidence.validate_cross_policy(configs[:2],observations[:2],rc)
 c=copy.deepcopy(configs[2]);assert c['args'][-2:]==['--prefill-pipe','768'];c['args']=c['args'][:-2];assert c==configs[1]
 assert observations[1]['runtime_flags']==observations[2]['runtime_flags']
 # Reproduce the exact existing report assertion without importing or calling launch code.
 tree=ast.parse((D/'driver.py').read_text());func=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='pipe_policy')
 namespace=dict(json=json,rc=rc);exec(compile(ast.Module(body=[func],type_ignores=[]),'frozen-pipe-policy','exec'),namespace)
 try:namespace['pipe_policy']([R/'00-C0',R/'01-N1',R/'02-P1'],[])
 except AssertionError:observer_failure_reproduced=True
 else:raise AssertionError('recorded observer failure did not reproduce')
 assert 'self.info[k] = int(v) if v.lstrip("-").isdigit() else v'in(D/'overlay/server.py').read_text()
 comparisons={}
 for i,j,name in[(0,1,'role_OFF_to_ON'),(1,2,'pipe0_to_768')]:
  comparisons[name]=dict(total_before_s=arms[i]['total_tests_pass_s'],total_after_s=arms[j]['total_tests_pass_s'],
   wall_delta_percent=(arms[j]['total_tests_pass_s']/arms[i]['total_tests_pass_s']-1)*100,
   completion_token_delta=arms[j]['completion_tokens']-arms[i]['completion_tokens'],
   tasks=[dict(task_id=x['task_id'],before_s=x['first_tests_pass_wall_s'],after_s=y['first_tests_pass_wall_s'],
    wall_delta_percent=(y['first_tests_pass_wall_s']/x['first_tests_pass_wall_s']-1)*100)
    for x,y in zip(arms[i]['tasks'],arms[j]['tasks'])])
 p1_divergence=[]
 for task in TASKS:
  pairs=zip(responses[('N1',task)],responses[('P1',task)])
  first=next((i for i,(x,y)in enumerate(pairs,1)if x!=y),None)
  p1_divergence.append(dict(task_id=task,first_response_difference_turn=first,
   first_differing_response_had_identical_input=requests[('N1',task)][first-1]==requests[('P1',task)][first-1]if first else None))
 probes=module('semantic_probes',A/'probe_t1_feedback_pipe_semantics_v1.py').run()
 assert json.loads(json.dumps(probes))==read(A/(NAME+'-independent-semantic-probes.json'))
 for arm in('00-C0','01-N1','02-P1'):assert probes['results'][arm]['save']['passed']==16
 assert probes['results']['02-P1']['logit']['passed']==29
 assert probes['results']['00-C0']['logit']['passed']==probes['results']['01-N1']['logit']['passed']==21
 # Counter writes are executed-work counts, not a commit-scoped routing oracle.
 generator=A/'t1-roleview-i15-runtime-v4/src/program/generate.cpp'
 expert=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204/src/core/expert_source.cpp')
 assert sha(generator)=='5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934'
 assert sha(expert)=='2f46fd0ab6f7644aa2f1007ae94fe727b807eba5150eade9d41e121319f66643'
 gs=generator.read_text().splitlines();es=expert.read_text().splitlines()
 assert 'if (kind[i] == 0) ++d.cache_hits;'in es[4070]and '++d.cache_refused;'in es[4080]
 assert 'skip ? nullptr : &drive_pool_split'in gs[16686]
 assert 'const int64_t req_hits = drive.d.cache_hits - decode_hits0;'in gs[17800]
 accounting_source=dict(generate_sha256=sha(generator),expert_source_sha256=sha(expert),
  refs=['expert_source.cpp:4053-4081 counts every serviced routed entry before verifier verdict',
   'generate.cpp:1411-1421 uses shared Drive across owner callbacks',
   'generate.cpp:16539-16543 snapshots request counters before decode',
   'generate.cpp:16679-16690 uses nullptr service for remaining doomed work',
   'generate.cpp:16878-16920 services A/B/D; undo restores GPU/GDN/PLE/commit, no host accounting rollback',
   'generate.cpp:17160-17189 marks launched B doomed and drains in-flight work at end',
   'generate.cpp:17801-17802 computes request delta of those executed counters'],
  interpretation='The amount of B front-stage callback work completed before the verdict/dooming is timing-dependent. Counters include that work, not only committed outputs. Source-consistent explanation of observed hits/lookups deltas; raw execution trace is insufficient to attribute each delta to a particular doomed layer.',
  strict_frozen_comparator_still_FAIL=True,hidden_target_state_claim=False)
 restored=(R/'restored').read_text();assert 'health: healthy'in restored and 'in flight/queued: 0'in restored
 assert 'Running engine SHA256: de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'in restored
 assert 'Authenticated text smoke passed; unauthenticated API rejected'in(R/'restore.log').read_text()
 for rel,pin in before.items():assert sha(RAW/rel)==pin
 for rel,pin in manifest['files'].items():assert sha(D/rel)==pin
 return dict(status='INDEPENDENT_FROZEN_FAIL_PRESERVED_WITH_EXACT_APPLICATION_ROLEVIEW_REPLAY',packet=NAME,
  manifest_sha256=MANIFEST,archive_sha256=ARCHIVE,archive_files=raw_files,input_payload_count=164,
  raw_extraction_mode_differences=raw_mode_differences,
  mode_scope='All archive bytes/sizes exact. Listed generated files changed664 to644 on NC extraction; original archive modes retained, no executive bit changed.',
  frozen_job_exit=1,frozen_lease_exit=1,original_failure=failure,observer_type_mismatch_reproduced=observer_failure_reproduced,
  observer_diagnosis='server.py:912 parses integer INFO values; driver.py:154 compares int to str after all arm evidence.',
  all_six_frozen_task_tests_pass=True,all_tool_argument_errors_zero=True,all_original_golden_files_byte_exact=True,
  actual_SSE_events_replayed=SSE_events,actual_HTTP_requests_replayed=sum(len(x)for x in requests.values()),
  role_OFF_ON_actual_requests_responses_and_final_sources_exact=True,
  application_exactness_scope='Actual messages, tool arguments/results, output text and usage; opaque generated tool-call IDs are remapped consistently, preserving all call/result links.',
  hidden_target_state_claim=False,
  role_OFF_ON_native_generated_prompt_finish_reuse_read_MTP_chunk_exact=True,
  role_OFF_ON_native_hits_lookups_exact=False,frozen_pure_comparator=old_comparison,
  asynchronous_accounting_differences=accounting_differences,accounting_source=accounting_source,
  arms=arms,comparisons=comparisons,P1_divergence=p1_divergence,
  semantic_probes_sha256=sha(A/(NAME+'-independent-semantic-probes.json')),
  semantic_conclusion=dict(C0_N1_SAVE='source review and16 targeted checks passed',
   C0_N1_logit='same incomplete fix in both arms: outer-shape, unhashable validation, signed-zero cache collisions',
   P1_SAVE='source review and16 targeted checks passed',P1_logit='29 targeted checks plus cache bounds/equal-hit/copy passed; no universal proof',
   roleview_quality_regression_observed=False,all_tasks_semantically_complete_claim=False),
  P1_speedup_over_N1=False,P1_exact_cross_pipe_claim=False,order_repeated=False,
  timing_scope='Single fresh C0/N1/P1 diagnostic run; task wall excludes startup and includes checkout/tools/tests. Native sequential sums separate; no inclusive waits added.',
  recovered_I15_identity_and_authenticated_smoke=True,production_promoted=False,
  no_GPU_model_HTTP_MI50_Docker_or_golden_runner_executed_by_reviewer=True,
  frozen_raw_and_source_unchanged=True)


if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--write',action='store_true');args=parser.parse_args()
 result=analyze()
 if args.write:
  with OUT.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in result.items()if k in('status','archive_sha256','actual_SSE_events_replayed',
  'actual_HTTP_requests_replayed','comparisons','P1_divergence','semantic_conclusion')},indent=2))
 if args.write:print('REVIEW_SHA256',sha(OUT))
