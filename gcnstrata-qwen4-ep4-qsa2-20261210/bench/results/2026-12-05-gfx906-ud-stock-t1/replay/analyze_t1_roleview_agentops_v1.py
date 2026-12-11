#!/usr/bin/env python3
"""Independent HTTP/task replay. Separate test correctness, exactness and recoverable tool errors."""
from pathlib import Path
import hashlib,json
A=Path(__import__('os').environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent));P=A/'t1-roleview-i15-agentops-v1-raw'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x)for x in Path(p).read_text().splitlines()]
manifest=read(P/'harness/manifest.json')
for n,h in manifest['files'].items():assert sha(P/'harness'/n)==h,n
pins=read(P/'harness/agentops-pins.json');build=read(P/'harness/build/build-receipt.json')
assert build['ELF']=='5c0f8ce652d2baf5480241761a8705c63a8a12794f5c7720d99f78d6d4a18378'
assert 'de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'in(P/'run/restored').read_text()
assert 'Authenticated text smoke passed'in(P/'run/restore.log').read_text()
tasks=['parser-hold','tokenizer-spans','runconfig-atomic'];arms=[]
exact_task_fields=('task_id','status','trajectory_sha256','final_hashes','usage','turns','tool_calls','edits','tool_argument_errors')
native_exclude={'prompt_ms','decode_ms','file_blobs','file_mb'}
for i,arm in enumerate(('C0','N1')):
 p=P/'run'/f'{i:02d}-{arm}';run=read(p/'agentops/run.json');ready=read(p/'ready.json');source=read(p/'server-source.json');quit=read(p/'native-quit.json')
 assert ready['actual_running_elf_sha256']==build['ELF']and ready['auth401']is True
 assert ready['health']['loaded']and ready['health']['max_context']==393216
 assert source['server_sha256']=='9a591aa20557e524b3a803e9aca4ab11f0cd43a03eec5081426793d5c8697496'
 assert source['frontend_sha256']=='427902685155e23ea65c2a4f9be08ad37892b1697ae6e7a476a3add02b40322d'
 assert source['generate_unchanged']and source['effective_engine_environment_exact']
 assert source['runtime_flags']['STRATA_UD_T1_CPU_ROLE_VIEW']==str(i)and source['runtime_flags']['STRATA_ROUTE_TAIL_SKIP']=='0'
 assert source['inference_mode']=='stock_T1'and source['adapter']=='none'
 assert quit['status']=='PASS'and quit['natural_exit']and quit['native_exit_code']==0 and not quit['timeout']
 assert read(p/'secret-hygiene.json')=={'status':'PASS','credential_delivery':'environment only; neither argv nor config','redacted_files':[]}
 assert run['selected_tasks']==tasks and run['mode']=='run'and run['arm']==arm and run['classification']=='exact'
 assert run['bundle_sha256']==pins['bundle/manifest.json']and run['harness_sha256']==pins['harness.py']and run['golden_runner_sha256']==pins['golden_runner.py']and run['image_id']==pins['image_id']
 assert run['sampling']=={'temperature':0.0,'top_p':1.0,'top_k':1,'seed':1234,'reasoning_effort':'high'}
 assert run['limits']==dict(max_tokens=4096,max_turns=12,task_timeout=900.0,request_timeout=240.0,test_timeout=45)
 assert [x['task_id']for x in run['results']]==tasks and run['all_passed']
 task_report=[]
 for x in run['results']:
  t=p/'agentops'/x['task_id'];assert read(t/'summary.json')==x and sha(t/'trajectory.json')==x['trajectory_sha256']
  assert x['status']=='passed'and 0<x['first_tests_pass_wall_s']<=900 and x['turns']<=12 and x['edits']>0
  initial=read(t/'initial-bad-tests/receipt.json');assert initial['result']['ok']is False and initial['result']['tests_run']==pins['expected_tests'][x['task_id']]
  assert initial['checkout_before']==initial['checkout_after']and initial['image_id']==pins['image_id']
  successful=[];tool_errors=[];tool_count=0
  for f in sorted(t.glob('turn-*/tool-*.json')):
   z=read(f);tool_count+=1
   if z['result'].get('tool_error'):tool_errors.append(dict(file=str(f.relative_to(t)),tool=z['name'],error=z['result']['tool_error']))
   if z['name']=='run_tests'and z['result'].get('ok'):successful.append(z['result'])
  assert successful and tool_count==x['tool_calls']and len(tool_errors)==x['tool_argument_errors']
  receipts=[read(f)for f in sorted(t.glob('test-*/receipt.json'))]
  for z in receipts:
   assert z['checkout_before']==z['checkout_after']and z['image_id']==pins['image_id']
   for name,h in initial['checkout_before'].items():
    if name not in x['final_hashes']:assert z['checkout_before'][name]==h,(x['task_id'],name)
  for success in successful:
   assert success['tests_run']==pins['expected_tests'][x['task_id']]and not success['failures']and not success['errors']and not success['skipped']
   assert any(z['result']==success for z in receipts)
  for name,h in x['final_hashes'].items():assert sha(t/'work'/name)==h
  task_report.append(dict(task_id=x['task_id'],tests_passed=pins['expected_tests'][x['task_id']],tests_pass_s=x['first_tests_pass_wall_s'],turns=x['turns'],tool_calls=x['tool_calls'],tool_argument_errors=x['tool_argument_errors'],tool_error_receipts=tool_errors,completion_tokens=sum(u.get('completion_tokens',0)for u in x['usage']),reasoning_tokens_separately_available=any('completion_tokens_details'in u for u in x['usage']),final_hashes=x['final_hashes'],trajectory_sha256=x['trajectory_sha256']))
 done=rows(p/'native-done.jsonl');native=[]
 for seq,z in enumerate(done,1):
  w=z['raw'].split();assert len(w)==18 and w[0]=='DONE'and z['sequence']==seq
  want=dict(generated=int(w[1]),prompt_tokens=int(w[2]),prompt_ms=float(w[3]),decode_ms=float(w[4]),finish=w[5],drafts_accepted=int(w[6]),drafts_offered=int(w[7]),reused=int(w[8]),hits=int(w[9]),lookups=int(w[10]),ram_blobs=int(w[11]),file_blobs=int(w[12]),file_mb=float(w[13]),prompt_read=int(w[14]),offloaded=int(w[15]))
  want.update({k:int(v)for k,v in(x.split('=',1)for x in w[16:])});assert want==z['parsed'];native.append(want)
  assert want['prompt_read']==want['prompt_tokens']-want['reused']and want['finish']in('stop','length')
  assert 0<=want['drafts_accepted']<=want['drafts_offered']and 0<=want['hits']<=want['lookups']
 runtime=read(p/'runtime-evidence.json');assert runtime['owner_slots']==[4271,4097,4172,3626]and runtime['logical_layers']==48 and runtime['owners']==4 and runtime['no_profiler']
 report=dict(arm=arm,tasks=task_report,total_tests_pass_s=sum(x['tests_pass_s']for x in task_report),completion_tokens=sum(x['completion_tokens']for x in task_report),turns=sum(x['turns']for x in task_report),tool_calls=sum(x['tool_calls']for x in task_report),tool_argument_errors=sum(x['tool_argument_errors']for x in task_report),native_requests=len(native),native_decode_ms=sum(x['decode_ms']for x in native),native_prefill_ms=sum(x['prompt_ms']for x in native),native_output_tokens=sum(x['generated']for x in native),MTP_accepted=sum(x['drafts_accepted']for x in native),MTP_offered=sum(x['drafts_offered']for x in native),max_actual_prompt=max(x['prompt_tokens']for x in native),native_rows=native)
 report['aggregate_native_decode_tps']=1000*report['native_output_tokens']/report['native_decode_ms']
 arms.append(dict(report=report,run=run,source=source,native=native))
for a,b in zip(arms[0]['run']['results'],arms[1]['run']['results']):
 assert {k:a[k]for k in exact_task_fields}=={k:b[k]for k in exact_task_fields}
 assert read(P/'run/00-C0/agentops'/a['task_id']/'trajectory.json')==read(P/'run/01-N1/agentops'/b['task_id']/'trajectory.json')
assert [{k:v for k,v in r.items()if k not in native_exclude}for r in arms[0]['native']]==[{k:v for k,v in r.items()if k not in native_exclude}for r in arms[1]['native']]
assert arms[0]['source']['native_args']==arms[1]['source']['native_args']
af=dict(arms[0]['source']['runtime_flags']);bf=dict(arms[1]['source']['runtime_flags']);assert af.pop('STRATA_UD_T1_CPU_ROLE_VIEW')=='0'and bf.pop('STRATA_UD_T1_CPU_ROLE_VIEW')=='1'and af==bf
original_comparison=read(P/'run/comparison.json');assert original_comparison['all_tasks_passed_both_arms']
failure=read(P/'run/failure.json')if(P/'run/failure.json').exists()else None
if failure:
 assert failure['error']=='AssertionError()'and "assert comparison['all_tasks_passed_both_arms']==passed"in failure['traceback']
 assert(P/'harness/job.exit').read_text().strip()==(P/'harness/lease.exit').read_text().strip()=='1'
else:assert(P/'harness/job.exit').read_text().strip()==(P/'harness/lease.exit').read_text().strip()=='0'
historical=read(A/'adapted-gdn-i14-agentops-v1-raw/run/01-N1/agentops/run.json')
assert historical['all_passed']and historical['selected_tasks']==tasks
assert historical['limits']==arms[0]['run']['limits']and historical['sampling']==arms[0]['run']['sampling']
history=dict(source='adapted-gdn-i14-agentops-v1-raw/run/01-N1/agentops/run.json',sha256=sha(A/'adapted-gdn-i14-agentops-v1-raw/run/01-N1/agentops/run.json'),total_tests_pass_s=sum(x['first_tests_pass_wall_s']for x in historical['results']),completion_tokens=sum(u.get('completion_tokens',0)for x in historical['results']for u in x['usage']),turns=sum(x['turns']for x in historical['results']),tool_calls=sum(x['tool_calls']for x in historical['results']),tool_argument_errors=sum(x['tool_argument_errors']for x in historical['results']))
c,n=[x['report']for x in arms]
out=dict(status='ROOT_T1_AGENTOPS_TESTS_AND_EXACT_REPLAY_PASS',serving_ELF=build['ELF'],tests_passed_both_arms='3/3',exact_trajectories_final_sources_usage=True,exact_native_DONE_MTP_cache=True,tests_and_budgets_unchanged=True,source_fixes_reviewed_by_root=True,zero_tool_argument_errors=c['tool_argument_errors']==0 and n['tool_argument_errors']==0,frozen_driver_reporting_failure=failure,original_stricter_zero_error_filter_passed=False if failure else True,report_assertion_explanation='Frozen driver incorrectly equates all tests passed with tests passed AND zero tool argument errors. Original failure/raw files are retained; this replay separates task correctness and recoverable tool errors. No model run, fixture, budget, source output or original receipt was changed.',arms=[c,n],same_T1_time_reduction_percent=100*(1-n['total_tests_pass_s']/c['total_tests_pass_s']),historical_I15_T2=history,T1_ON_vs_historical_T2_time_change_percent=100*(n['total_tests_pass_s']/history['total_tests_pass_s']-1),limits=['One OFF/ON sequence; descriptive E2E timing, no confidence interval.','Historical T2 is a separate prior run and a different model trajectory, not a same-day causal comparison.','Reasoning/completion split is not invented when API usage lacks it.','Two new held-out coding/tool tasks remain a separate required production gate.','This replay does not relabel the frozen zero-tool-error filter as passed. Production selection remains a separate decision.'])
out.update(manifest_sha256=sha(P/'harness/manifest.json'),run_directory=(P/'harness/last-run').read_text().strip(),archive_sha256=read(A/'t1-roleview-i15-agentops-v1-archive-receipt.json')['sha256'],raw_files={str(p.relative_to(P/'run')):sha(p)for p in sorted((P/'run').rglob('*'))if p.is_file()and p.name in('run.json','summary.json','trajectory.json','native-done.jsonl','native-quit.json','server-source.json','ready.json','secret-hygiene.json','runtime-evidence.json','comparison.json','failure.json')})
dest=A/'t1-roleview-i15-agentops-v1-root-analysis.json';dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k not in('arms','frozen_driver_reporting_failure','raw_files')},ensure_ascii=False,indent=2))
for x in out['arms']:print(json.dumps({k:v for k,v in x.items()if k not in('native_rows','tasks')},indent=2))
