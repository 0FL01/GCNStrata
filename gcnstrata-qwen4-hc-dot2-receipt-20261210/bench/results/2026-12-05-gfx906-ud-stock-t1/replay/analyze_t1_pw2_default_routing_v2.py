#!/usr/bin/env python3
"""Root replay of archived executed routing and actual frozen AgentOps outcomes."""
from pathlib import Path
import collections,datetime,hashlib,json,math,os,re,struct,tarfile
A=Path(os.environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent))
NAME='t1-pw2-default-agentops-routing-v2';P=A/(NAME+'-raw');H=P/'harness';R=P/'run';D=R/'00-N1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s)for s in Path(p).read_text().splitlines()]
def utc_ns(s):
 d=datetime.datetime.fromisoformat(s);assert d.tzinfo is not None
 e=d.astimezone(datetime.timezone.utc)-datetime.datetime(1970,1,1,tzinfo=datetime.timezone.utc)
 return(e.days*86400+e.seconds)*10**9+e.microseconds*1000
def empty():return dict(records=0,entries=0,owner_records=[0]*4,layer_records=[0]*48,frequencies=[[0]*512 for _ in range(48)])
def main():
 archive=A/(NAME+'-receipts.tar.gz');receipt=read(A/(NAME+'-archive-receipt.json'))
 assert sha(archive)==receipt['sha256']=='1d5f98810cf85f4edc7a0f06724d7e54f325978c601fddd7ca374654e8cf6a05'
 assert archive.stat().st_size==receipt['bytes']==20283353
 files={str(p.relative_to(P)):sha(p)for p in sorted(P.rglob('*'))if p.is_file()}
 with tarfile.open(archive)as t:
  members=t.getmembers();assert len(members)==len(files)==receipt['files']==606
  assert len({x.name for x in members})==len(members)
  for x in members:assert x.isfile()and hashlib.sha256(t.extractfile(x).read()).hexdigest()==files[x.name]
 assert sha(H/'manifest.json')=='7e404ce02c0bce16d69b84f9caeb5765f462d76cc09c73da80d1db20e9b22edd'
 for n,h in read(H/'manifest.json')['files'].items():assert sha(H/n)==h,n
 for n in ('job.exit','lease.exit'):assert(H/n).read_text().strip()=='1'
 run=(H/'last-run').read_text().strip();assert Path(run).name=='mtp-serve-run-20261206-000703'
 s=read(R/'summary.json');assert s['status']=='ROUTING_COMPLETE_TASK_TESTS_FAIL'and s['routing_complete']and not s['all_tasks_passed']
 assert not(R/'failure.json').exists();model=read(D/'agentops/run.json');assert not model['all_passed']
 assert model['selected_tasks']==['parser-hold','tokenizer-spans','runconfig-atomic']
 assert model['limits']==dict(max_turns=12,max_tokens=4096,task_timeout=900.0,request_timeout=240.0,test_timeout=45)
 assert model['sampling']==dict(temperature=0.0,top_p=1.0,top_k=1,seed=1234,reasoning_effort='high')
 elf='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
 assert read(D/'ready.json')['actual_running_elf_sha256']==elf and read(D/'ready.json')['auth401']
 runtime=read(D/'runtime-evidence.json');assert runtime['native_requests']==27 and runtime['owner_slots']==[4271,4026,4098,3549]
 assert runtime['native_MTP_width']==2 and runtime['verifier_capacity']==6 and runtime['IQ_MT_MIN']=='absent/default2'
 quit=read(D/'native-quit.json');assert quit['status']=='PASS'and quit['natural_exit']and quit['native_exit_code']==0 and not quit['timeout']
 assert read(D/'secret-hygiene.json')['status']=='PASS'
 prod='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
 restored=(R/'restored').read_text();assert 'Running engine SHA256: '+prod in restored and 'health: healthy'in restored
 assert 'Authenticated text smoke passed; unauthenticated API rejected'in(R/'restore.log').read_text()
 q=read(D/'routing-evidence.json');before=read(D/'routing-before-tasks.json');after=read(D/'routing-after-tasks.json');startup=read(D/'routing-startup.json')
 trace=D/'routing.bin';assert sha(trace)==q['trace_sha256']=='877ab99cc3d05a9cebb1bc701b1230246a835ec9a6eee6378990511252c1ca7b'
 assert trace.stat().st_size==q['bytes']==85251408 and q['record_bytes']==88
 assert q['executed_verifier_demand']and not q['accepted_only']and not q['bulk_prefill_included']and q['includes_rejected_and_known_rows']
 assert q['already_executed_doomed_rows_retained']and not q['all_tasks_passed']and not q['expert_profile_changed']
 done=rows(D/'native-done.jsonl');assert len(done)==27 and before['warmup_done_sequence']==1 and before['routing_byte_end']==29568
 assert after['native_done_sequence']==27 and after['routing_byte_end']==trace.stat().st_size
 clocks=[startup['clock'],before['clock'],after['clock']]+done
 offsets=[c['wall_time_ns']-c['monotonic_ns']for c in clocks]
 assert max(offsets)-min(offsets)==q['task_window_clock_drift_ns']==516
 assert all(c['clock_sample_uncertainty_ns']<10_000_000 for c in clocks)
 starts=[utc_ns(x['started_utc'])for x in model['results']];ends=starts[1:]+[after['clock']['wall_time_ns']]
 assert before['clock']['wall_time_ns']<starts[0]and all(a<b for a,b in zip(starts,starts[1:]))
 tasks=[empty()for _ in starts];combined=empty();task_reports=[]
 rec=struct.Struct('<ii10i10f');owner_of=[0]*10+[1]*13+[2]*13+[3]*12
 end=0;last_mono=last_wall=0
 with trace.open('rb')as f:
  for seq,row in enumerate(done,1):
   span=row['routing'];assert row['sequence']==seq and span['byte_start']==end and span['byte_end']>=end
   assert row['monotonic_ns']>last_mono and row['wall_time_ns']>last_wall;last_mono=row['monotonic_ns'];last_wall=row['wall_time_ns']
   assert(span['device'],span['inode'])==(startup['identity']['device'],startup['identity']['inode'])
   assert span['record_bytes']==88 and span['bytes']==span['byte_end']-end==span['records']*88
   words=row['raw'].split();assert len(words)==18 and words[0]=='DONE'
   parsed=row['parsed']
   for pos,key in[(1,'generated'),(2,'prompt_tokens'),(6,'drafts_accepted'),(7,'drafts_offered'),(8,'reused'),(9,'hits'),(10,'lookups'),(11,'ram_blobs'),(12,'file_blobs'),(14,'prompt_read'),(15,'offloaded')]:assert int(words[pos])==parsed[key]
   assert 0<=parsed['drafts_accepted']<=parsed['drafts_offered']and parsed['hits']<=parsed['lookups']
   local=empty();task_index=None
   if seq>1:
    matches=[i for i,(a,b)in enumerate(zip(starts,ends))if a<=row['wall_time_ns']<b];assert len(matches)==1;task_index=matches[0]
   f.seek(end);remaining=span['bytes']
   while remaining:
    n=min(88*8192,remaining);data=f.read(n);assert len(data)==n;remaining-=n
    for r in rec.iter_unpack(data):
     layer,k=r[:2];ids=r[2:12];assert 0<=layer<48 and k==10 and len(set(ids))==10
     assert all(0<=e<512 for e in ids)and all(w==0.0 for w in r[12:])
     local['records']+=1;local['entries']+=10;local['owner_records'][owner_of[layer]]+=1;local['layer_records'][layer]+=1
     if task_index is not None:
      t=tasks[task_index];t['records']+=1;t['entries']+=10;t['owner_records'][owner_of[layer]]+=1;t['layer_records'][layer]+=1
      for e in ids:t['frequencies'][layer][e]+=1
   observed=q['done_spans'][seq-1]
   assert observed['sequence']==seq and observed['byte_start']==end and observed['byte_end']==span['byte_end']
   assert observed['owner_records']==local['owner_records']and observed['layer_records']==local['layer_records']
   assert observed['excluded_as_capture_or_warmup']==(seq==1)
   assert observed['task_id']==(None if task_index is None else model['selected_tasks'][task_index])
   end=span['byte_end']
 assert end==trace.stat().st_size
 for index,(counts,reported,result)in enumerate(zip(tasks,q['tasks'],model['results'])):
  for k,v in counts.items():assert reported[k]==v,(result['task_id'],k)
  assert reported['wall_start_ns']==starts[index]and reported['wall_end_ns']==ends[index]
  d=D/'agentops'/result['task_id'];assert read(d/'summary.json')==result and sha(d/'trajectory.json')==result['trajectory_sha256']
  assert result['status']==('turn_limit'if index==2 else'passed')and result['turns']==[7,7,12][index]
  assert result['tool_calls']==[8,10,12][index]and result['tool_argument_errors']==0
  calls=[];tests=[]
  for turn in sorted(d.glob('turn-*')):
   req=read(turn/'request.json');resp=read(turn/'response.json');assert resp['finish_reason']not in(None,'','error')
   assert b'data: [DONE]'in(turn/'response.sse').read_bytes()and sha(turn/'request.json')==resp['request_sha256']
   for file in sorted(turn.glob('tool-*.json')):
    tool=read(file);calls.append(dict(turn=turn.name,tool=tool['name'],ok=tool['result'].get('ok')))
    if tool['name']=='run_tests':tests.append(tool['result'])
  assert len(calls)==result['tool_calls']
  for n,h in result['final_hashes'].items():assert sha(d/'work'/n)==h
  if result['status']=='passed':
   success=[x for x in tests if x.get('ok')];assert success and result['first_tests_pass_wall_s']>0
   assert all(not x['errors']and not x['failures']and not x['skipped']for x in success)
   receipts=[read(p)for p in d.glob('test-*/receipt.json')]
   for test in success:assert any(x['result']==test and x['exit_code']==0 and x['checkout_before']==x['checkout_after']for x in receipts)
  else:
   assert result['first_tests_pass_wall_s']is None and not any(x.get('ok')for x in tests)
   assert [x['tool']for x in calls[-3:]]==['run_tests','replace_in_file','replace_in_file']
  native=[done[i-1]['parsed']for i in reported['done_sequences']]
  sums={k:sum(x[k]for x in native)for k in('generated','prompt_ms','decode_ms','drafts_accepted','drafts_offered','hits','lookups','file_blobs','file_mb','prompt_read')}
  sums['TG_native_tps']=1000*sums['generated']/sums['decode_ms']
  sums['reported_cache_hit_fraction']=sums['hits']/sums['lookups']
  task_reports.append(dict(task_id=result['task_id'],status=result['status'],first_tests_pass_wall_s=result['first_tests_pass_wall_s'],
   elapsed_s=result['elapsed_s'],turns=result['turns'],tool_calls=result['tool_calls'],tool_argument_errors=result['tool_argument_errors'],
   completion_tokens=sum(x['completion_tokens']for x in result['usage']),final_hashes=result['final_hashes'],
   records=counts['records'],entries=counts['entries'],owner_records=counts['owner_records'],layer_records=counts['layer_records'],
   native=sums,trace_overhead_active=True,tests_pass_time_not_inferred=result['status']!='passed',tool_sequence=calls))
  for k in ('records','entries'):combined[k]+=counts[k]
  for i in range(4):combined['owner_records'][i]+=counts['owner_records'][i]
  for l in range(48):
   combined['layer_records'][l]+=counts['layer_records'][l]
   for e in range(512):combined['frequencies'][l][e]+=counts['frequencies'][l][e]
 assert combined==q['combined_task_counts']and combined['records']*88==end-29568
 out=dict(status='ROOT_T1_PW2_DEFAULT_EXECUTED_ROUTING_REPLAY_PASS_TASK_QUALITY_FAIL',raw_files=files,raw_files_verified=606,
  archive_sha256=receipt['sha256'],manifest_sha256=sha(H/'manifest.json'),trace_sha256=sha(trace),routing_evidence_sha256=sha(D/'routing-evidence.json'),
  run_directory=run,ELF=elf,owner_slots=runtime['owner_slots'],CPU_grouping='default2; no IQ overrides',
  native_requests=27,task_requests=26,records=combined['records'],entries=combined['entries'],owner_records=combined['owner_records'],
  layer_records=combined['layer_records'],unique_experts_per_layer=[sum(v>0 for v in x)for x in combined['frequencies']],
  warmup_excluded_bytes=29568,clock_drift_ns=516,complete_SSE_boundaries=True,all_48_layers=True,
  tasks=task_reports,all_tasks_passed=False,tests_passed=2,tests_failed=1,total_tests_pass_s=None,
  failed_task_cause='Nine read/search turns, failing test at turn10, edits at11 and12; no post-edit model test within original12turn budget.',
  original_failed_task_and_budgets_preserved=True,executed_demand=True,accepted_only=False,bulk_prefill=False,
  projected_profile_gain_claim=False,actual_speed_gain_claim=False,production_promoted=False,production_restored_ELF=prod,
  limitations=['Native DONE hit/lookup counters and executed row frequencies are distinct denominators; do not identify their miss counts without source-specific attribution.',
   'Routing includes known rows, rejected drafts and already-executed doomed windows; it is not accepted-token-only routing.',
   'The third task did not pass within the frozen budget. Its routing is real observed workload demand, not correctness evidence.',
   'No comparator arm or clean timing claim; unchanged binary with routing trace enabled.',
   'Model final sources may be inspected after the run, but posthoc review cannot create a missing tests-pass time.'])
 dest=A/(NAME+'-root-analysis.json');dest.write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:v for k,v in out.items()if k not in('raw_files','tasks','layer_records','unique_experts_per_layer')},indent=2))
 print(json.dumps(dict(tasks=[{k:v for k,v in r.items()if k not in('layer_records','tool_sequence')}for r in task_reports],root_analysis_sha256=sha(dest))))
if __name__=='__main__':main()
