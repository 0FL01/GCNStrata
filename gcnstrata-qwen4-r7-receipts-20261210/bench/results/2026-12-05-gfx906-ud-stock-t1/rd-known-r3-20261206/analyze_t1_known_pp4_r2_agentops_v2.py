#!/usr/bin/env python3
"""Root replay of frozen AgentOps evidence; no model, GPU, HTTP or mutations."""
from pathlib import Path
import hashlib,json,sys,tarfile
A=Path(__file__).resolve().parent
NAME='t1-known-pp4-r2-agentops-v2'
D=A/(NAME+'-raw');H=D/'harness';R=D/'run'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(x)for x in Path(p).read_text().splitlines()if x]
assert not sys.flags.optimize
arc=A/(NAME+'-receipts.tar.gz');ar=read(A/(NAME+'-archive-receipt.json'))
assert ar['sha256']=='b475beb2fcd79628e34f04d911af5f9f596ac11ddc680dc9db3c193600cffb44'
assert sha(arc)==ar['sha256']and arc.stat().st_size==ar['bytes']
count=0
with tarfile.open(arc)as t:
 for m in t.getmembers():
  if not m.isfile():continue
  p=Path(m.name);assert not p.is_absolute()and '..'not in p.parts
  local=D/p
  assert local.is_file()and local.stat().st_size==m.size,m.name
  assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==sha(local),m.name
  count+=1
assert count==ar['files']==978
assert (H/'job.exit').read_text().strip()==(H/'lease.exit').read_text().strip()=='0'
assert sha(H/'manifest.json')=='1f9424631d1a9798564604f01f568f568429aea58ae92087af95298e4dedc016'
manifest=read(H/'manifest.json')
for n,h in manifest['files'].items():assert sha(H/n)==h,n
sys.path.insert(0,str(H))
import evidence as e,feedback_evidence as fe,runtime_config as rc
arms=[R/'00-C0',R/'01-N1'];summary=read(R/'summary.json')
assert summary['status']=='KNOWN_R2_HELDOUT_FROZEN_TESTS_AND_LOGICAL_EXACT_PASS'
assert sha(R/'summary.json')=='e7cb842c7edbcbc720d5a525c191b44f40ed4391b8ae013216c9b7a27a782893'
reports=[];configs=[];sources=[]
for out,arm in zip(arms,('C0','N1')):
 done=records(out/'native-done.jsonl');e.validate_done(done)
 legs=e.native_legs(out,done);assert len(legs)==21
 config=read(out/'http-config.json');source=read(out/'server-source.json')
 e.validate_source(source,config,arm,rc,sha(out/'http-config.json'))
 configs.append(config);sources.append(source)
 runtime=e.validate_runtime((out/'engine.log').read_text(),done,arm)
 observers=e.arm_observers(out,arm)
 assert observers['KNOWN']['completed_segment_count']==0
 run=read(out/'agentops/run.json');quality=e.quality_report(run)
 runtime.update(source_observation_sha256=sha(out/'server-source.json'),q5_down_lds=True,
  native_quit=e.validate_quit(read(out/'native-quit.json')),model_all_tasks_passed=run['all_passed'],
  numerical_placement_policy=False,observers=observers)
 assert runtime==read(out/'runtime-evidence.json')
 assert quality==read(out/'quality.json')and quality['tests_correctness_pass']and quality['zero_tool_argument_errors']
 assert run['limits']==dict(max_tokens=4096,max_turns=12,request_timeout=240.0,task_timeout=900.0,test_timeout=45.0)
 assert run['sampling']==dict(reasoning_effort='high',seed=1234,temperature=0.0,top_k=1,top_p=1.0)
 assert run['selected_tasks']==['save-retry-liveness','logit-bias-cache-identity']
 feedback=fe.audit(out);assert feedback==read(out/'feedback-evidence.json')
 quit_e=e.validate_quit(read(out/'native-quit.json'))
 assert (out/'agentops.exit').read_text().strip()=='0'
 assert read(out/'secret-hygiene.json')['redacted_files']==[]
 # Cap1 is the declared initial warm-up. Natural-close retry legs remain included.
 assert legs[0]['native_cap']==1 and legs[0]['done']['generated']==1
 rows=[]
 for leg in legs:
  p=leg['done'];rows.append(dict(sequence=leg['sequence'],cap=leg['native_cap'],**p,
   PP_new_tokens_per_s=1000*p['prompt_read']/p['prompt_ms']if p['prompt_ms']else None,
   TG_per_s=1000*p['generated']/p['decode_ms']if p['decode_ms']else None,
   natural_full_cap=p['finish']=='length'and p['generated']==leg['native_cap']))
 measured=rows[1:];pp=sum(x['prompt_ms']for x in measured);tg=sum(x['decode_ms']for x in measured)
 tasks=[]
 for task in run['results']:
  root=out/'agentops'/task['task_id']/'work'
  for rel,h in task['final_hashes'].items():assert sha(root/rel)==h
  tasks.append({k:task[k]for k in('task_id','status','first_tests_pass_wall_s','turns','tool_calls','tool_argument_errors','final_hashes')})
 reports.append(dict(arm=arm,quality=quality,tasks=tasks,turns=sum(x['turns']for x in tasks),
  tools=sum(x['tool_calls']for x in tasks),native_legs=rows,observers=observers,feedback=feedback,
  native_aggregate_excluding_warmup=dict(legs=len(measured),prompt_read=sum(x['prompt_read']for x in measured),
   generated=sum(x['generated']for x in measured),prompt_ms=pp,decode_ms=tg,
   PP_new_tokens_per_s=1000*sum(x['prompt_read']for x in measured)/pp,
   TG_per_s=1000*sum(x['generated']for x in measured)/tg,
   accepted=sum(x['drafts_accepted']for x in measured),offered=sum(x['drafts_offered']for x in measured)),
  native_graceful_exit=quit_e))
policy=e.validate_cross_policy(configs,sources,rc)
comparison=e.compare_observed(arms);assert comparison==read(R/'comparison.json')and comparison['all_observed_exact']
sem_path=A/(NAME+'-semantic-root-replay.json');sem=read(sem_path)
assert sha(sem_path)=='31e2c31fb6ea20afc318b155c2764437b7e7c01874d32c37618e2429b23153a9'
assert not sem['probe_execution_failures']
for task,rel in [('logit','logit-bias-cache-identity/work/serve/logit_bias.py'),('save','save-retry-liveness/work/serve/session_save_retry.py')]:
 for out in arms:
  v=sem['results'][out.name][task];assert v['source_sha256']==sha(out/'agentops'/rel)
  assert len(v['cases'])==(29 if task=='logit'else 16)
 c=sem['comparisons'][task]
 assert c['complete']and c['C0_N1_case_results_exact']and c['N1_pass_set_contains_C0']and not c['N1_lost']
 assert c['C0_passed']==c['N1_passed']==(21 if task=='logit'else 16)
identity=read(H/'lease-restored-identity.json')
assert identity['actual_elf']==rc.ELF and identity['physical_expert_slots']==[4271,4026,4098,3549]
assert identity['authenticated_health']['busy']is False and identity['authenticated_health']['queued']==0
assert identity['status']=='ACTUAL_SELECTED_STOCK_T1_HC_IDENTITY_PASS'
wall=[x['quality']['total_tests_pass_s']for x in reports]
result=dict(status='ROOT_KNOWN_R2_AGENTOPS_FROZEN_QUALITY_AND_LOGICAL_NONREGRESSION_PASS',
 packet=NAME,archive=ar,all_978_archive_files_rehashed=True,frozen_manifest_sha256=sha(H/'manifest.json'),
 frozen_packet_files=len(manifest['files']),summary_sha256=sha(R/'summary.json'),actual_ELF=rc.ELF,
 policy=policy,results=reports,comparison=comparison,semantic_replay_sha256=sha(sem_path),
 semantic=sem['comparisons'],old_semantic_failures_preserved=True,
 tests_pass_s=wall,observed_tests_pass_delta_percent=100*(wall[1]/wall[0]-1),
 KNOWN_dispatch_counts=[0,0],KNOWN_AgentOps_speedup_claim=False,
 speed_reason='No target dispatch in these tasks; this is bounded nonregression. Mechanism speed comes from clean append32 ABBA.',
 exact_hidden_GPU_state_claim=False,raw_asynchronous_work_differences_retained=True,
 diagnostic_IO_and_decode_timing_in_HTTP_wall=True,observer_overhead_is_not_measured=True,
 first_warmup_excluded_from_native_aggregates=True,raw_TG_is_not_tests_pass_time=True,
 full_256K_claim_from_this_AgentOps_pair=False,
 previous_v1_source_admission_failure_preserved=True,
 root_materialization_layout=read(H/'root-materialization-layout.json'),
 recovery_identity_sha256=sha(H/'lease-restored-identity.json'),qualified_R2_recovered=True,
 production_promoted=False,analysis_script_sha256=sha(__file__))
out=A/(NAME+'-root-analysis.json');out.open('x').write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(path=str(out),sha256=sha(out),status=result['status'],tests_pass_s=wall,
 semantic=result['semantic'],aggregates=[x['native_aggregate_excluding_warmup']for x in reports]),ensure_ascii=False))
