#!/usr/bin/env python3
"""Lease-owned complete W4A4 gates with a separately pinned, closed prerequisite campaign."""
import argparse,hashlib,importlib.util,json,os,re,subprocess,sys,time
from pathlib import Path
def need(condition,message):
 if not condition:raise RuntimeError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def write(path,value):
 with Path(path).open('x') as out:json.dump(value,out,sort_keys=True,indent=2,allow_nan=False);out.write('\n')
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
def run(a):
 need(sha(a.plan)==a.plan_sha256,'Native gate plan changed');plan=load(a.plan)
 need(plan['schema']=='qwen4.w4a4-native-gate.v2' and sha(__file__)==plan['driver_sha256'],'Native gate driver changed')
 mode=plan['mode'];need(mode in ('state','capacity'),'Declared supported native mode required')
 for name,digest in plan['pins'].items():need(sha(name)==digest,'Pinned native gate input changed: '+name)
 screen=load(plan['short_plan'])
 for name,digest in screen['pins'].items():need(sha(name)==digest,'Pinned runtime/tools changed: '+name)
 tools=Path(screen['tools']);sys.path.insert(0,str(tools/'bench/qwen4_decode'))
 import qualify_spec as gate
 gate.q.clean_environment(os.environ);need('STRATA_SPEC_DEPTH' not in os.environ,'Ambient observer not admitted')
 need(load(plan['qualification'])['numerical_transition']['kind'] in gate.numerical_policy.W4A4_PROFILES,
      'A closed-set complete W4A4 numerical profile is required')
 execution=plan['execution'];campaign=Path(execution['campaign']);out=campaign/a.name
 need(out.parent==campaign and re.fullmatch(r'[A-Za-z0-9_.-]+',a.name),'Output path contract')
 argv=['python3','-B',str(tools/'bench/qwen4_decode/qualify_spec.py'),'--plan',plan['qualification'],
  '--plan-sha256',plan['qualification_sha256'],'--mode',mode,'--out',str(out/'native'),
  '--startup-timeout','300','--arm-timeout',str(plan['arm_timeout']),'--request-timeout',str(plan['request_timeout'])]
 if mode=='state':argv.append('--gdn-full')
 # A prior measured short gate may belong to a completed campaign. Its plan,
 # runtime identity, result and recovery closure are immutable prerequisites;
 # only execution ownership comes from this new campaign.
 need(set(execution)=={'campaign','lease_plan_sha256','binding_sha256','parent_closure'},'Explicit execution-context fields required')
 need(campaign!=Path(screen['campaign']),'Cross-campaign v2 requires a distinct execution owner')
 need(sha(campaign/'lease-plan.private.json')==execution['lease_plan_sha256'] and
      sha(campaign/'binding.private.json')==execution['binding_sha256'],'Execution lease/binding changed')
 closure_pin=execution['parent_closure']
 need(set(closure_pin)=={'path','sha256'} and plan['pins'].get(closure_pin['path'])==closure_pin['sha256'] and
      sha(closure_pin['path'])==closure_pin['sha256'],'Parent recovery closure pin differs')
 parent=load(closure_pin['path']);selected=plan['selected_identity']
 need(parent['schema']=='qwen4.campaign.closed.v1' and parent['status']=='CLOSED_RECOVERED_SELECTED_PRODUCTION' and
      parent['campaign'].lower()==Path(screen['campaign']).name.rsplit('-',1)[-1] and parent['lease_exit']==0 and
      parent['counts']['unresolved']==0 and parent['worker']['pending_jobs']==[] and parent['worker']['unresolved_jobs']==[],
      'Measured prerequisite campaign did not close cleanly')
 need(parent['evidence_sha256']['lease-plan.private.json']==screen['lease_plan_sha256'] and
      parent['evidence_sha256']['binding.private.json']==screen['binding_sha256'],'Closed prerequisite owner differs')
 production=parent['production']
 need(production['identity']==selected and production['healthy_loaded_idle'] and
      production['authenticated_smoke_and_unauthenticated_rejection'] and production['old_owner_processes_gone'] and
      production['selection_changed'] is False,'Parent selected-production recovery differs')
 prior_q=load(screen['qualification']);current_q=load(plan['qualification'])
 need(current_q['candidate']==prior_q['candidate'] and
      current_q['numerical_transition']==prior_q['numerical_transition'] and
      {k:current_q[k] for k in ('policy','corpus','fixtures','locks')}==
      {k:prior_q[k] for k in ('policy','corpus','fixtures','locks')},'New gate changed prerequisite runtime or target policy')
 need({k:current_q['reference'][k] for k in ('source_commit','elf_sha256','config_sha256')}==selected,
      'Fresh reference is not the recovered selected target')
 need(sha(plan['short_job'])==plan['short_job_sha256'],'Short prerequisite job changed')
 terminal=load(plan['short_result']);prior=load(plan['short_receipt'])
 need(terminal['job_sha256']==plan['short_job_sha256'] and terminal['returncode']==0 and
      not terminal['timed_out'] and terminal['cleanup_error'] is None,'Short prerequisite not terminal PASS')
 need(prior['status']=='PASS_SHORT_OWN_TARGET_AND_BANKS' and prior['kfd_after']=='EMPTY' and
      prior['plan_sha256']==plan['short_plan_sha256'],'Short prerequisite scope differs')
 recorded=[row for row in parent['results'] if row['job']==terminal['job']]
 need(len(recorded)==1 and recorded[0]['job_sha256']==plan['short_job_sha256'] and
      recorded[0]['result_sha256']==sha(plan['short_result']) and recorded[0]['returncode']==0 and
      recorded[0]['cleanup_error'] is None and recorded[0]['timed_out'] is False,
      'Parent closure does not bind the unchanged measured short result')
 need(sha(plan['short_plan'])==plan['short_plan_sha256'] and
      plan['pins'].get(plan['short_result'])==sha(plan['short_result']) and
      plan['pins'].get(plan['short_receipt'])==sha(plan['short_receipt']), 'All prerequisite raw receipts must be pinned')
 if a.check_only:
  checked=subprocess.run(argv+['--check-only'],capture_output=True,text=True,timeout=180)
  need(checked.returncode==0,checked.stderr[-2000:]);admit=json.loads(checked.stdout)
  need(admit['status']=='CPU_ADMISSION_PASS' and not admit['gpu_execution'],'Shared native gate admission failed')
  print(json.dumps({'status':'CPU_W4A4_NATIVE_GATE_ADMISSION_PASS','mode':mode,'shared_admission':admit,'gpu_execution':False},sort_keys=True));return
 resources=module('w4a4_native_gate_resources',campaign/'campaign_resources.py')
 owner=resources.validate_lease(campaign,campaign/'lease-plan.private.json',execution['lease_plan_sha256'])
 need(sha(campaign/'binding.private.json')==execution['binding_sha256'],'Selected owner binding changed')
 registry=resources.read_registry(campaign)
 need(os.environ.get('ROCR_VISIBLE_DEVICES')=='0,1,2,3' and len(registry['jobs'])==1 and
  registry['jobs'][0]['resources']['gpus']==[0,1,2,3] and registry['jobs'][0]['resources']['exclusive'] and
  resources.is_descendant(os.getpid(),registry['jobs'][0]['pid'],registry['jobs'][0]['start_ticks']),'Exclusive worker ownership absent')
 gate.inherited_locks(screen['locks']);need(not list(Path('/sys/class/kfd/kfd/proc').iterdir()),'Unexpected initial GPU owner')
 out.mkdir(mode=0o700)
 result={'schema':'qwen4.w4a4-native-gate-result.v1','status':'RUNNING','mode':mode,'plan_sha256':a.plan_sha256,
  'short_receipt_sha256':sha(plan['short_receipt']),'parent_closure_sha256':closure_pin['sha256'],
  'execution':execution,'selected_identity':selected,'owner':owner,'quality_qualified':False,'production_qualified':False}
 try:
  with (out/'native-driver.private.log').open('x') as log:proc=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,pass_fds=(8,9),check=False)
  result['native_returncode']=proc.returncode;summary_path=out/'native/summary.private.json'
  if summary_path.exists():result['native_summary_sha256']=sha(summary_path)
  need(proc.returncode==0,'Shared native execution failed')
  summary=load(summary_path)
  expected='NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS' if mode=='state' else 'NUMERICAL_CAPACITY_EXECUTED'
  need(summary['status']==expected and summary['identity']['mode']==mode,'Native qualification status/mode differs')
  descriptor=({'protocol':gate.full_gdn_state.PROTOCOL,'reader_sha256':sha(gate.full_gdn_state.__file__),
   'rows':30,'owners':4,'recurrent_and_conv_bytes':65863680,'same_frontier_only':True} if mode=='state' else None)
  need(summary['identity']['full_gdn_observer']==descriptor,'Typed full-GDN observer scope differs')
  expected_arms=['reference','candidate','forced-reject'] if mode=='state' else ['reference','candidate']
  need([row['arm'] for row in summary['arms']]==expected_arms,'Native arm inventory differs')
  for arm in summary['arms']:
   if mode=='state' or arm['arm']=='candidate':
    banks=arm['checks']['numerical_resident_banks']
    need(banks['math_identity']==current_q['numerical_transition']['kind'] and banks['resident_experts']==10240 and
     banks['packed_experts']==6144 and banks['extra_bytes']==2818572288 and banks['full_byte_readback'],'Runtime bank witness differs')
   if mode=='capacity':
    row=arm['rows']['capacity/349000'];need(row['prompt']==row['read_n']==349000 and row['reused']==0 and row['cap']==16,'Actual capacity work differs')
  result.update(status='PASS_W4A4_OWN_TARGET_STATE_AND_ROLLBACK' if mode=='state' else 'PASS_W4A4_350K_CAPACITY',
   own_target_state_qualified=mode=='state',capacity_qualified=mode=='capacity',old_target_equality_claim=False)
 except BaseException as exc:
  result.update(status='FAIL_W4A4_NATIVE_GATE',error=repr(exc));raise
 finally:
  until=time.monotonic()+10
  while list(Path('/sys/class/kfd/kfd/proc').iterdir()) and time.monotonic()<until:time.sleep(.1)
  result['kfd_after']='EMPTY' if not list(Path('/sys/class/kfd/kfd/proc').iterdir()) else 'HOLDERS_REMAIN'
  try:
   need(result['kfd_after']=='EMPTY','Native gate left GPU holders')
   need(resources.validate_lease(campaign,campaign/'lease-plan.private.json',execution['lease_plan_sha256'])==owner,'Native gate owner changed')
  except Exception as exc:result.update(status='FAIL_W4A4_NATIVE_CLOSURE',closure_error=repr(exc))
  result['finished_ns']=time.time_ns();write(out/'receipt.private.json',result)
 print(json.dumps({'status':result['status'],'out':str(out)},sort_keys=True),flush=True)
 need(result['status'].startswith('PASS_'),'W4A4 native gate failed')
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 for name in ('plan','plan-sha256','name'):parser.add_argument('--'+name,required=True)
 parser.add_argument('--check-only',action='store_true');os.umask(0o077);run(parser.parse_args())
