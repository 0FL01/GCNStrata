#!/usr/bin/env python3
"""Independent frozen heldout HTTP/test replay. No model or test edits."""
from pathlib import Path
import hashlib,json
A=Path(__import__('os').environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent));P=A/'t1-roleview-i15-heldout-c0-v1-raw';R=P/'run';O=R/'00-C0'
ELF='5c0f8ce652d2baf5480241761a8705c63a8a12794f5c7720d99f78d6d4a18378'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x)for x in Path(p).read_text().splitlines()]
manifest=read(P/'harness/manifest.json')
assert manifest['frozen'] and sha(P/'harness/manifest.json')=='5f3e19afed9243f59f4b6b8648680ff51723a3f2cf653170d526df0922f554a1'
for name,digest in manifest['files'].items():assert sha(P/'harness'/name)==digest,name
assert 'de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a' in (R/'restored').read_text()
assert 'Authenticated text smoke passed' in (R/'restore.log').read_text()
pins=read(P/'harness/agentops-pins.json');summary=read(R/'summary.json');run=read(O/'agentops/run.json')
tasks=['save-retry-liveness','logit-bias-cache-identity']
assert summary['classification']==run['classification']=='checkpoint'
assert summary['arms']==['C0'] and run['arm']=='C0' and run['selected_tasks']==tasks
assert summary['native_ELF']==ELF and run['metadata']['engine_sha256']==ELF
assert summary['comparator_arm'] is None and summary['exact_cross_arm_comparison'] is False
assert run['bundle_sha256']==pins['bundle/manifest.json'] and run['harness_sha256']==pins['harness.py']
assert run['golden_runner_sha256']==pins['golden_runner.py'] and run['image_id']==pins['image_id']
assert run['sampling']==dict(temperature=0.0,top_p=1.0,top_k=1,seed=1234,reasoning_effort='high')
assert run['limits']==dict(max_tokens=4096,max_turns=12,task_timeout=900.0,request_timeout=240.0,test_timeout=45)
ready=read(O/'ready.json');source=read(O/'server-source.json');quit=read(O/'native-quit.json')
assert ready['actual_running_elf_sha256']==ELF and ready['auth401'] is True
assert ready['health']['loaded'] and ready['health']['max_context']==393216
assert source['server_sha256']=='9a591aa20557e524b3a803e9aca4ab11f0cd43a03eec5081426793d5c8697496'
assert source['frontend_sha256']=='427902685155e23ea65c2a4f9be08ad37892b1697ae6e7a476a3add02b40322d'
assert source['generate_unchanged'] and source['generate_source_sha256']=='87ea762f50e877947b8ba8a689588fab83d111c2d2ba815926dc3376f9cf68ec'
# This is inspect.getsource(StrataEngine.generate), not native generate.cpp.
assert read(P/'harness/build/source-pins.json')['candidate']=={'src/program/generate.cpp':'abf5cd33484e33ab962de67eba1e85bcde7aafada7adf2fa28d98c64befdd2f8'}
assert source['effective_engine_environment_exact'] and source['cpu_role_view'] is False
assert source['inference_mode']=='stock_T1' and source['adapter']=='none'
old=read(A/'t1-roleview-i15-agentops-v1-raw/run/01-N1/server-source.json')
expected_flags=dict(old['runtime_flags'],STRATA_UD_T1_CPU_ROLE_VIEW='0')
assert source['native_args']==old['native_args'] and source['runtime_flags']==expected_flags
assert quit['status']=='PASS' and quit['natural_exit'] and quit['native_exit_code']==0 and not quit['timeout']
assert read(O/'secret-hygiene.json')=={'status':'PASS','credential_delivery':'environment only; neither argv nor config','redacted_files':[]}
runtime=read(O/'runtime-evidence.json')
assert runtime['owner_slots']==[4271,4097,4172,3626] and runtime['logical_layers']==48 and runtime['owners']==4 and runtime['no_profiler']
reports=[];final_sources={}
assert [x['task_id']for x in run['results']]==tasks
for task in run['results']:
 name=task['task_id'];d=O/'agentops'/name
 assert read(d/'summary.json')==task and sha(d/'trajectory.json')==task['trajectory_sha256']
 initial=read(d/'initial-bad-tests/receipt.json');expected=pins['expected_tests'][name]
 assert initial['result']['ok'] is False and initial['result']['tests_run']==expected
 assert initial['result']['test_ids']==pins['test_ids'][name]
 assert initial['checkout_before']==initial['checkout_after'] and initial['image_id']==pins['image_id']
 assert task['turns']<=12 and task['tool_argument_errors']>=0
 assert set(task['final_hashes'])==set(pins['allowed_write'][name])
 final={str(p.relative_to(d/'work')):sha(p)for p in (d/'work').rglob('*')if p.is_file()}
 assert set(final)==set(initial['checkout_before'])
 for path,digest in initial['checkout_before'].items():
  if path not in task['final_hashes']:assert final[path]==digest,(name,path)
 for path,digest in task['final_hashes'].items():assert final[path]==digest
 tests=[read(p)for p in sorted(d.glob('test-*/receipt.json'))]
 for receipt in tests:
  assert receipt['checkout_before']==receipt['checkout_after'] and receipt['image_id']==pins['image_id']
  for path,digest in initial['checkout_before'].items():
   if path not in task['final_hashes']:assert receipt['checkout_before'][path]==digest
  result=receipt['result']
  if result['ok']:
   assert result['tests_run']==expected and result['test_ids']==pins['test_ids'][name]
   assert not result['skipped'] and not result['expected_failures'] and not result['unexpected_successes']
 calls=[(p,read(p))for p in sorted(d.glob('turn-*/tool-*.json'))]
 errors=[dict(path=str(p.relative_to(d)),tool=x['name'],error=x['result']['tool_error'])for p,x in calls if x['result'].get('tool_error')]
 assert len(calls)==task['tool_calls'] and len(errors)==task['tool_argument_errors']
 if task['status']=='passed':
  assert task['edits']>0 and 0<task['first_tests_pass_wall_s']<=900
  successes=[x['result']for _,x in calls if x['name']=='run_tests'and x['result'].get('ok')]
  assert successes and any(x['result'].get('ok')and x['exit_code']==0 and x['checkout_after']==final for x in tests)
  for result in successes:
   assert result['tests_run']==expected and not result['failures'] and not result['errors']
   assert any(x['result']==result for x in tests)
 final_sources[name]=task['final_hashes']
 reports.append(dict(task_id=name,status=task['status'],tests=expected,tests_pass_s=task['first_tests_pass_wall_s'],
  turns=task['turns'],tool_calls=task['tool_calls'],tool_argument_errors=task['tool_argument_errors'],tool_error_receipts=errors,
  completion_tokens=sum(x.get('completion_tokens',0)for x in task['usage']),edits=task['edits'],
  trajectory_sha256=task['trajectory_sha256'],final_hashes=task['final_hashes']))
passed=all(x['status']=='passed'for x in reports)
assert passed==run['all_passed']==summary['all_tasks_passed']==summary['tests_correctness_pass']
assert summary['status']==('T1_HELDOUT_CHECKPOINT_TESTS_PASS'if passed else'T1_HELDOUT_CHECKPOINT_TESTS_FAIL')
for n in ('job.exit','lease.exit'):assert(P/'harness'/n).read_text().strip()==('0'if passed else'1')
native=[]
for seq,row in enumerate(rows(O/'native-done.jsonl'),1):
 w=row['raw'].split();assert len(w)==18 and w[0]=='DONE' and row['sequence']==seq
 got=dict(generated=int(w[1]),prompt_tokens=int(w[2]),prompt_ms=float(w[3]),decode_ms=float(w[4]),finish=w[5],drafts_accepted=int(w[6]),drafts_offered=int(w[7]),reused=int(w[8]),hits=int(w[9]),lookups=int(w[10]),ram_blobs=int(w[11]),file_blobs=int(w[12]),file_mb=float(w[13]),prompt_read=int(w[14]),offloaded=int(w[15]))
 got.update({k:int(v)for k,v in(x.split('=',1)for x in w[16:])})
 assert row['parsed']==got and got['prompt_read']==got['prompt_tokens']-got['reused']
 assert 0<=got['drafts_accepted']<=got['drafts_offered'] and got['finish']in('stop','length','cancel')
 native.append(got)
cancels=[dict(sequence=i+1,**row)for i,row in enumerate(native)if row['finish']=='cancel']
service_log=(O/'service.log').read_text()
assert len(cancels)==1 and cancels[0]['sequence']==16 and cancels[0]['generated']==3073
assert service_log.count('thinking budget reached (3072 tokens): wrapping up the thinking')==1
assert native[16]['finish']=='stop'
review_path=A/'t1-heldout-v1-root-source-review.json'
review=read(review_path)if review_path.exists()else None
if review:
 assert review['final_hashes']==final_sources and isinstance(review['source_fixes_correct'],bool)
 assert review['unchanged_golden_tests'] is True and review['no_test_bypass_or_hardcoded_oracle'] is True
out=dict(status='ROOT_T1_HELDOUT_TESTS_PASS'if passed else'ROOT_T1_HELDOUT_TESTS_FAIL',serving_ELF=ELF,
 tasks=reports,all_tasks_passed=passed,tests_and_budgets_unchanged=True,source_fixes_reviewed_by_root=review is not None,
 source_fixes_correct=review['source_fixes_correct']if review else None,full_task_correctness_qualified=bool(passed and review and review['source_fixes_correct']),
 source_review_sha256=sha(review_path)if review else None,full_expected_test_inventory=25,classification='checkpoint',
 comparator_arm=None,zero_tool_argument_errors=all(x['tool_argument_errors']==0 for x in reports),
 total_tests_pass_s=sum(x['tests_pass_s']for x in reports)if passed else None,
 completion_tokens=sum(x['completion_tokens']for x in reports),turns=sum(x['turns']for x in reports),
 tool_calls=sum(x['tool_calls']for x in reports),tool_argument_errors=sum(x['tool_argument_errors']for x in reports),
 native_requests=len(native),native_decode_ms=sum(x['decode_ms']for x in native),native_prefill_ms=sum(x['prompt_ms']for x in native),
 native_output_tokens=sum(x['generated']for x in native),MTP_accepted=sum(x['drafts_accepted']for x in native),MTP_offered=sum(x['drafts_offered']for x in native),
 native_rows=native,actual_max_prompt=max(x['prompt_tokens']for x in native),
 native_budget_cancellation=cancels,native_budget_reason='Existing HTTP answer-room budget3072 wraps within max_tokens4096; natural-DONE flag is LOOP-only and inert on stock T1. One native cancel then continuation; not a client cancellation.',
 manifest_sha256=sha(P/'harness/manifest.json'),run_directory=(P/'harness/last-run').read_text().strip(),
 archive_sha256=read(A/'t1-roleview-i15-heldout-c0-v1-archive-receipt.json')['sha256'],
 raw_files={str(p.relative_to(R)):sha(p)for p in sorted(R.rglob('*'))if p.is_file()and p.name in('run.json','summary.json','trajectory.json','native-done.jsonl','native-quit.json','server-source.json','ready.json','secret-hygiene.json','runtime-evidence.json','quality.json','receipt.json')},
 limits=['One fresh T1 OFF arm; matched N1 comparison is recorded by a separate root replay.','Repository regression-repair tasks, not an external benchmark.','No T2 heldout comparison or separate reasoning-token count was measured.'])
out['aggregate_native_decode_tps']=1000*out['native_output_tokens']/out['native_decode_ms']
(A/'t1-roleview-i15-heldout-c0-v1-root-analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k not in('native_rows','raw_files')},ensure_ascii=False,indent=2))
