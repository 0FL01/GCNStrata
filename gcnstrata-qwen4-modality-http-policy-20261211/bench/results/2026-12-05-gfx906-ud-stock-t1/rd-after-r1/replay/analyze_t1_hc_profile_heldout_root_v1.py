#!/usr/bin/env python3
"""Root replay of frozen HTTP HC isolation and numerical placement screen.

Reads sealed receipts only. The semantic probe receipt must already exist after
root source inspection. No model, tools, tests, Docker or remote access here.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,math,sys
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-hc-profile-feedback-heldout-v1';D=A/N;RAW=A/(N+'-raw');R=RAW/'run'
ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
R1='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
COMMIT='9b506394674ac6165c06005c78295221365a50fa'
MANIFEST='9dba1c314927f6c2549f4df7477786a1c9dfa32f3781a7ab5b8c7853a71c1014'
INPUT='60675ecd1284079c7d3f4941ff49776e5d0739b7260079617c26eb8f3d9afd72'
TASKS=['save-retry-liveness','logit-bias-cache-identity']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x)for x in Path(p).read_text().splitlines()if x]
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--archive-sha256',required=True);parser.add_argument('--archive-bytes',type=int,required=True)
 parser.add_argument('--archive-files',type=int,required=True);parser.add_argument('--semantic-sha256',required=True);args=parser.parse_args()
 assert not sys.flags.optimize;sys.dont_write_bytecode=True
 old=A/'review_t1_feedback_pipe_result_v1.py';assert sha(old)=='bdf0cd892eb2ed2a31965df1878a7df5afcc4ddba181b5f484eaaa9c9618afd1'
 base=module('root_frozen_sse_helpers',old)
 manifest=read(D/'manifest.json');assert sha(D/'manifest.json')==MANIFEST and manifest['frozen']is True
 assert len(manifest['files'])==221
 for n,h in manifest['files'].items():assert sha(D/n)==h,n
 archive=A/(N+'-receipts.tar.gz');receipt=read(A/(N+'-archive-receipt.json'))
 assert sha(archive)==receipt['sha256']==args.archive_sha256
 assert archive.stat().st_size==receipt['bytes']==args.archive_bytes and receipt['files']==args.archive_files
 input_files,input_modes=base.archive(A/(N+'-input.tar.gz'),D,INPUT)
 assert len(input_files)==222 and not input_modes
 raw_files,raw_modes=base.archive(archive,RAW,args.archive_sha256,raw=True);assert len(raw_files)==args.archive_files
 for n,h in manifest['files'].items():assert sha(RAW/'harness'/n)==h,n
 assert sha(RAW/'harness/manifest.json')==MANIFEST
 assert sha(A/(N+'-root-review.json'))=='d402688d6e72dde620999d9a3e0ba80c513ead34cf839b194094fe357119ca94'
 job=int((RAW/'harness/job.exit').read_text());lease=int((RAW/'harness/lease.exit').read_text())
 assert job==lease==int(receipt['job_exit'])==int(receipt['lease_exit'])and job in(0,1)
 assert not(R/'failure.json').exists(),'infrastructure or observer failure needs separate diagnosis'
 summary=read(R/'summary.json');assert summary['arms']==['C0','N1','P1']and summary['tasks']==TASKS
 sys.path.insert(0,str(D));import runtime_config as rc,evidence,feedback_evidence,preflight
 assert rc.ELF==ELF and rc.PROD_ELF==R1 and rc.ARMS==('C0','N1','P1')
 metadata=preflight.metadata()
 state=preflight.hc_state_gate(A/'t1-hc-short-default-pw2-state-v2-raw/harness',A/'t1-hc-short-default-pw2-state-v2-raw/run',collected=True)
 assert state['root_analysis_sha256']=='7a5f18462de60d43fc8f621a386ac584d2105d2a15a52af096b36ad213f87e82'
 before=dict(raw_files);spec=read(D/'fixture/bundle/manifest.json');specs={t['id']:t for t in spec['tasks']}
 assert sha(D/'fixture/harness.py')=='85e29cdc4678147298466e0c5bbe94487c448d0a9bbcd408537ca5dde99a15c8'
 assert sha(D/'t1_diagnostic_feedback_v1.py')=='4f98a5e7faceb59704f850fd8a4a84d175f26e76326d4b407e0209f699d5b7a3'
 for task in TASKS:
  for rel,pin in specs[task]['golden_files'].items():
   assert sha(D/'fixture/bundle/golden'/task/rel)==sha(A/'t1-heldout-fixtures-v1/bundle/golden'/task/rel)==pin
 arms=[];requests={};responses={};native_rows=[];configs=[];sources=[];dirs=[];sse_events=0
 for index,arm in enumerate(rc.ARMS):
  out=R/f'{index:02d}-{arm}';dirs.append(out);run=preflight.validate_agentops(out,arm)
  source=read(out/'server-source.json');cfg=read(out/'http-config.json');configs.append(cfg);sources.append(source)
  evidence.validate_source(source,cfg,arm,rc,sha(out/'http-config.json'))
  ready=read(out/'ready.json');assert ready['auth401']is True and ready['actual_running_elf_sha256']==ELF
  assert read(out/'completed-http-status.json')==dict(busy=False,queued=0)
  assert read(out/'secret-hygiene.json')['status']=='PASS'
  quit=evidence.validate_quit(read(out/'native-quit.json'))
  done,native_sig=base.done_replay(out);legs=evidence.native_legs(out);native_rows.append(legs)
  assert [x['done']for x in legs]==done
  runtime=evidence.validate_runtime((out/'engine.log').read_text(),rows(out/'native-done.jsonl'),arm)
  runtime.update(source_observation_sha256=sha(out/'server-source.json'),q5_down_lds=True,native_quit=quit,
   model_all_tasks_passed=run['all_passed'],numerical_placement_policy=arm=='P1',observers=evidence.arm_observers(out,arm))
  assert runtime==read(out/'runtime-evidence.json')
  assert runtime['owner_slots']==[4271,4026,4098,3549]
  feedback=feedback_evidence.audit(out);assert feedback==read(out/'feedback-evidence.json')
  quality=evidence.quality_report(run);assert quality==read(out/'quality.json')
  tasks=[]
  for observed in run['results']:
   task=observed['task_id'];work=out/'agentops'/task;sp=specs[task]
   assert observed==read(work/'summary.json')and observed['status']in('passed','turn_limit','timeout','failed','error')
   assert sha(work/'trajectory.json')==observed['trajectory_sha256']and sha(work/'raw-trajectory.json')==observed['raw_trajectory_sha256']
   actual={str(p.relative_to(work/'work')):sha(p)for p in(work/'work').rglob('*')if p.is_file()}
   assert set(actual)==set(spec['files'])
   for rel,h in actual.items():
    if rel in sp['allowed_write']:assert h==observed['final_hashes'][rel]
    else:assert h==spec['files'][rel],(arm,task,rel)
   tests=[]
   for p in sorted(work.glob('test-*/receipt.json')):
    test=read(p);result=test['result'];assert test['checkout_before']==test['checkout_after']
    assert test['image_id']==run['image_id']
    command=test['command'];assert '--network=none'in command and '--read-only'in command and '--memory=512m'in command and '--cpus=1'in command
    assert '--device'not in command and '/dev/kfd'not in ' '.join(command)
    if result['ok']:
     assert result['test_ids']==sp['test_ids']and result['tests_run']==sp['expected_tests']and test['exit_code']==0
    tests.append(dict(receipt=str(p.relative_to(RAW)),sha256=sha(p),ok=result['ok'],tests=result['tests_run'],final_checkout=test['checkout_after']==actual))
   if observed['status']=='passed':assert any(t['ok']and t['final_checkout']for t in tests)
   else:assert observed['first_tests_pass_wall_s']is None
   assert read(work/'initial-bad-tests/receipt.json')['result']['ok']is False
   request_list=[];response_list=[];usage=[];model_trajectory=[];tools=0
   for turn in sorted(work.glob('turn-*')):
    request,response,events=base.sse_replay(turn);sse_events+=events
    for k,v in dict(max_tokens=4096,reasoning_effort='high',seed=1234,temperature=0.0,top_p=1.0,top_k=1).items():assert request[k]==v
    request_list.append(base.canonical_request(request));response_list.append(dict(message=base.canonical_message(response['message']),usage=response['usage'],finish_reason=response['finish_reason']))
    usage.append(response['usage']);model_trajectory.append(dict(assistant=base.canonical_message(response['message']),finish_reason=response['finish_reason']))
    for p in sorted(turn.glob('tool-*.json')):
     tool=read(p);tools+=1
     normalized=feedback_evidence.normalize_test_feedback(tool['result'])[0]if tool['name']=='run_tests'else tool['result']
     model_trajectory.append(dict(tool=tool['name'],result=normalized))
   assert model_trajectory==read(work/'trajectory.json')and usage==observed['usage']
   assert len(request_list)==observed['turns']and tools==observed['tool_calls']
   requests[arm,task]=request_list;responses[arm,task]=response_list
   tasks.append(dict(task_id=task,status=observed['status'],first_tests_pass_wall_s=observed['first_tests_pass_wall_s'],elapsed_s=observed['elapsed_s'],
    turns=observed['turns'],tool_calls=observed['tool_calls'],tool_argument_errors=observed['tool_argument_errors'],
    completion_tokens=sum(u['completion_tokens']for u in usage),prompt_tokens=sum(u['prompt_tokens']for u in usage),
    final_hashes=observed['final_hashes'],full_worktree_hashes=actual,model_trajectory_sha256=observed['trajectory_sha256'],
    raw_trajectory_sha256=observed['raw_trajectory_sha256'],golden_test_receipts=tests))
  total=sum(t['first_tests_pass_wall_s']for t in tasks)if all(t['status']=='passed'for t in tasks)else None
  assert total==quality['total_tests_pass_s']
  native_compact=[dict(sequence=x['sequence'],prompt_tokens=x['prompt_tokens'],native_cap=x['native_cap'],
   output_tokens=len(x['native_T_ids']),prompt_ids_sha256=x['prompt_ids_sha256'],native_T_ids_sha256=x['native_T_ids_sha256'],
   core_signature_sha256=digest(evidence.native_signature([x])[0]),done=x['done'],PP=x['pp_progress'],
   stop_writes=x['stop_writes'],observer_hook_ns=x['observer_hook_ns'])for x in legs]
  nonwarm=done[1:];nt=sum(x['generated']for x in nonwarm);tg=sum(x['decode_ms']for x in nonwarm)
  arms.append(dict(arm=arm,all_frozen_task_tests_pass=run['all_passed'],quality=quality,tasks=tasks,total_tests_pass_s=total,
   completion_tokens=sum(t['completion_tokens']for t in tasks),turns=sum(t['turns']for t in tasks),
   tools=sum(t['tool_calls']for t in tasks),tool_argument_errors=sum(t['tool_argument_errors']for t in tasks),
   native_requests=len(done),native_rows=native_compact,native_sequential_PP_ms_excluding_warmup=sum(x['prompt_ms']for x in nonwarm),
   native_sequential_TG_ms_excluding_warmup=tg,native_generated_including_drained_excluding_warmup=nt,
   native_aggregate_TG_including_drained_excluding_warmup=1000*nt/tg,
   native_MTP_accepted_offered_excluding_warmup=[sum(x[k]for x in nonwarm)for k in('drafts_accepted','drafts_offered')],
   actual_profile=source['actual_profile_sha256'],HC=runtime['observers']['HC'],feedback=feedback,
   direct_layers=runtime['direct_layers'],owner_slots=runtime['owner_slots'],actual_ELF=ELF))
 comparison=evidence.compare_observed(dirs[:2]);assert comparison==read(R/'comparison.json')==summary['comparison']
 assert comparison['all_observed_exact']is True
 for task in TASKS:
  assert requests['C0',task]==requests['N1',task]and responses['C0',task]==responses['N1',task]
 assert evidence.native_signature(native_rows[0])==evidence.native_signature(native_rows[1])
 policy=evidence.validate_cross_policy(configs,sources,rc);assert policy==read(R/'policy.json')==summary['policy']
 assert arms[0]['all_frozen_task_tests_pass']and arms[1]['all_frozen_task_tests_pass']
 all_pass=all(x['all_frozen_task_tests_pass']for x in arms)
 assert summary['all_frozen_task_tests_passed']==all_pass and summary['HC_OFF_ON_logical_application_exact']is True
 expected_status='HC_PROFILE_HELDOUT_FROZEN_TESTS_AND_HC_EXACT_PASS'if all_pass else'HC_PROFILE_HELDOUT_GATE_FAIL'
 assert summary['status']==expected_status and job==int(not all_pass)
 comparisons={}
 for i,j,name in((0,1,'HC_OFF_to_ON'),(0,2,'old_to_T1_expert_profile')):
  left,right=arms[i],arms[j];a,b=left['total_tests_pass_s'],right['total_tests_pass_s']
  comparisons[name]=dict(total_before_s=a,total_after_s=b,wall_delta_percent=100*(b/a-1)if a is not None and b is not None else None,
   completion_token_delta=right['completion_tokens']-left['completion_tokens'],turn_delta=right['turns']-left['turns'],tool_delta=right['tools']-left['tools'],
   tasks=[dict(task_id=x['task_id'],before_status=x['status'],after_status=y['status'],before_s=x['first_tests_pass_wall_s'],after_s=y['first_tests_pass_wall_s'],
    wall_delta_percent=100*(y['first_tests_pass_wall_s']/x['first_tests_pass_wall_s']-1)if x['first_tests_pass_wall_s']is not None and y['first_tests_pass_wall_s']is not None else None)for x,y in zip(left['tasks'],right['tasks'])])
 divergence=[]
 for task in TASKS:
  c,p=responses['C0',task],responses['P1',task];first=next((i for i,(x,y)in enumerate(zip(c,p),1)if x!=y),None)
  divergence.append(dict(task_id=task,first_response_difference_turn=first,C0_turns=len(c),P1_turns=len(p),
   first_differing_response_had_identical_input=requests['C0',task][first-1]==requests['P1',task][first-1]if first else None))
 semantic_path=A/(N+'-semantic-probes.json');assert sha(semantic_path)==args.semantic_sha256
 semantic=read(semantic_path);assert semantic['probe_source_sha256']=='6c0e7d04149f7e3db96dee655be11399f41d9e354ae807462a462118a548c8f6'
 assert semantic['run_directory']==str(R)and not semantic['probe_execution_failures']
 for label in('logit','save'):
  assert semantic['comparisons'][label]['complete']and semantic['comparisons'][label]['C0_N1_case_results_exact']
 compose='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
 selection=read(RAW/'harness/lease-selection.json');recovery=read(RAW/'harness/lease-recovery.json')
 assert selection['selected']['ELF']==R1 and not selection['automatic_I15_fallback']
 assert recovery==dict(actual_ELF=R1,automatic_I15_fallback=False,experiment_success=job==0,inner_exit=job,
  selected_compose_sha256=compose,status='SELECTED_T1_VERIFIED_AFTER_EXPERIMENT')
 assert read(R/'lease-restore-selection.json')==dict(automatic_I15_fallback=False,compose_sha256=compose,empty_KFD=True,selected_ELF=R1,selection_unchanged=True)
 identities={}
 for loc in('harness/lease-before-identity.json','run/lease-before-under-lock.json','run/lease-restored-under-lock.json','harness/lease-restored-identity.json'):
  v=read(RAW/loc);assert v['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'and v['actual_elf']==R1 and v['commit']==COMMIT
  assert v['compose_sha256']==compose and v['qualification_sha256']=='b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554'
  assert v['config_sha256']=='b6bc36d5f70912ae91f8358512993d772193fb69316f300f15b295fc568afafc'
  assert v['exact_native_args']and v['exact_control_environment']and v['physical_expert_slots']==[4271,4026,4098,3549]
  assert v['logical_layers']==48 and v['owners']==4 and not v['loop_adapter']and v['native_MTP_width']==2
  health=v['authenticated_health'];assert health['loaded']and not health['busy']and health['queued']==0
  assert health['authenticated']and health['unauthenticated']==401 and all(x['readonly']for x in v['readonly_mounts'])
  identities[loc]=v
 assert R1 in(R/'restored').read_text()and 'Authenticated text smoke passed; unauthenticated API rejected'in(R/'restore.log').read_text()
 for n,h in before.items():assert sha(RAW/n)==h,n
 for n,h in manifest['files'].items():assert sha(D/n)==h,n
 report=dict(status='ROOT_T1_HC_HELDOUT_APPLICATION_EXACT_PASS',packet=N,actual_ELF=ELF,selected_recovery_ELF=R1,
  archive_sha256=args.archive_sha256,archive_bytes=args.archive_bytes,archive_files=len(raw_files),input_manifest_sha256=MANIFEST,
  input_sha256=INPUT,input_payload_files=221,job_exit=job,lease_exit=lease,original_frozen_status=expected_status,
  original_combined_failure_preserved=not all_pass,HC_qualified_scope_independent_of_profile_outcome=True,
  source_build_metadata=metadata,HC_state_prerequisite=state,actual_HTTP_requests_replayed=sum(len(x)for x in requests.values()),
  actual_SSE_events_replayed=sse_events,native_requests_replayed=sum(len(x)for x in native_rows),
  C0_N1_actual_requests_responses_history_usage_final_sources_exact=True,C0_N1_full_native_input_output_IDS_finish_MTP_prefix_PP_exact=True,
  frozen_comparison=comparison,policy=policy,all_original_golden_files_byte_exact=True,frozen_tests_budgets_sampler_changed=False,
  all_six_frozen_task_tests_pass=all_pass,HC_pair_all_four_frozen_task_tests_pass=True,arms=arms,comparisons=comparisons,P1_divergence=divergence,
  semantic_probes_sha256=args.semantic_sha256,semantic_comparisons=semantic['comparisons'],semantic_sources_inspected_by_root=True,
  same_existing_semantic_defects_for_HC_pair=True,universal_task_correctness_claim=False,hidden_GPU_state_claim=False,
  profile_gate_pass=arms[2]['all_frozen_task_tests_pass']and all(x['P1_pass_set_contains_C0']for x in semantic['comparisons'].values()),
  timing_scope='Single fresh C0/N1/P1 diagnostic run; task wall includes tools/tests and wire observer I/O, excludes engine startup; native sums reported separately.',
  order_repeated=False,confidence_interval_claim=False,actual_selected_T1_recovery=True,recovery=recovery,recovery_identities=identities,
  production_promoted=False,raw_extraction_mode_differences=raw_modes,raw_files=raw_files,
  no_GPU_model_HTTP_MI50_Docker_or_golden_runner_executed_by_reviewer=True,frozen_raw_and_source_unchanged=True)
 out=A/(N+'-root-analysis.json')
 with out.open('x')as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps(dict(status=report['status'],sha256=sha(out),output=str(out),job_exit=job,lease_exit=lease,
  raw_files=len(raw_files),HTTP_requests=report['actual_HTTP_requests_replayed'],SSE_events=sse_events,native_requests=report['native_requests_replayed'],
  comparisons=comparisons,semantic_comparisons=semantic['comparisons'],profile_gate_pass=report['profile_gate_pass'])))
if __name__=='__main__':main()
