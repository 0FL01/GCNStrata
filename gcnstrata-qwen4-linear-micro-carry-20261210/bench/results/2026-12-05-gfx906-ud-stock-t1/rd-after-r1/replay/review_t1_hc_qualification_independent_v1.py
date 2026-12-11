#!/usr/bin/env python3
"""Independent NC-only replay/source review; preserves original outcomes and files."""
from pathlib import Path
import argparse,ast,contextlib,hashlib,io,json,os,subprocess,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-hc-profile-feedback-heldout-v1';D=A/N;RAW=A/(N+'-raw');R=RAW/'run'
PINS={
 't1-hc-release-preparation-v1/root-qualification.json':'7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e',
 'assemble_t1_hc_runtime_qualification_v1.py':'5e90fc18e141c7cdfb0c90072274c25f691259aca3291638e865309f432e1ac7',
 'analyze_t1_hc_profile_heldout_root_v1.py':'b2f5267c3add0e7ca5170d2e8651590da11c0be103ac26c4362eef77dd720207',
 't1-hc-profile-feedback-heldout-v1-root-analysis.json':'ebbfb86ee70c72a5a66e903ee7ef94c4ea9d76bdcdd2e1bda63b85c6d47c76aa',
 't1-hc-profile-feedback-heldout-v1-semantic-probes.json':'5118f2d924568e1dd83ba4424701e32b9de849da5fcbfd9f4f617273df940cc6',
 't1-hc-short-default-pw2-state-v2-root-analysis.json':'7a5f18462de60d43fc8f621a386ac584d2105d2a15a52af096b36ad213f87e82',
}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return[json.loads(x)for x in Path(p).read_text().splitlines()if x]
def norm(q):return json.loads(json.dumps(q))
def has_target(node,name):return isinstance(node,ast.Assign)and any(isinstance(v,ast.Name)and v.id==name for v in node.targets)
def forbid_effects(event,args):
 if event in ('subprocess.Popen','os.system','os.exec','os.posix_spawn','socket.connect','socket.bind','socket.getaddrinfo'):
  raise RuntimeError('read-only replay forbids '+event)
 if event=='open':
  _,mode,flags=args
  if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):raise RuntimeError('read-only replay forbids write open')
 if event in ('os.remove','os.rename','os.rmdir','os.mkdir','os.symlink','os.link','os.truncate'):
  raise RuntimeError('read-only replay forbids '+event)

def worker(kind):
 sys.dont_write_bytecode=True
 if kind=='http':
  path=A/'analyze_t1_hc_profile_heldout_root_v1.py';var='report'
  argv=[str(path),'--archive-sha256','29c5283c7f7e7987ed4b0b154def39fc9bb5b897de95b7d11bc27e845f383590',
   '--archive-bytes','6507383','--archive-files','1187','--semantic-sha256',PINS[N+'-semantic-probes.json']]
 elif kind=='assembler':path=A/'assemble_t1_hc_runtime_qualification_v1.py';var='q';argv=[str(path)]
 elif kind=='semantic':
  path=D/'semantic_replay.py';var='report';argv=[str(path),str(R),'--out',str(A/'HC_SEMANTIC_REPLAY_NO_FILE_WILL_BE_CREATED.json')]
 elif kind=='state':path=A/'analyze_t1_hc_default_pw2_state_root_v2.py';var='report';argv=[str(path)]
 else:raise ValueError(kind)
 t=ast.parse(path.read_text())
 if kind=='state':
  i=next(i for i,n in enumerate(t.body)if has_target(n,'out'));t.body=t.body[:i]
 else:
  main=next(n for n in t.body if isinstance(n,ast.FunctionDef)and n.name=='main')
  if kind=='assembler':
   i=next(i for i,n in enumerate(main.body)if isinstance(n,ast.Assert)and ast.unparse(n.test)=='not D.exists()')
  elif kind=='semantic':
   i=next(i for i,n in enumerate(main.body)if isinstance(n,ast.With)and 'args.out.open' in ast.unparse(n.items[0].context_expr))
  else:i=next(i for i,n in enumerate(main.body)if has_target(n,'out'))
  main.body=main.body[:i]+[ast.Return(ast.Name(var,ast.Load()))]
 ast.fix_missing_locations(t);sys.argv=argv;sys.addaudithook(forbid_effects)
 ns={'__name__':'readonly_independent_worker','__file__':str(path)}
 with contextlib.redirect_stdout(io.StringIO())as captured:
  exec(compile(t,str(path),'exec'),ns);result=ns[var]if kind=='state'else ns['main']()
 assert not captured.getvalue(),captured.getvalue()[:500]
 print(json.dumps(result))

def archive_check(name,expected):
 raw=A/(name+'-raw');archive=A/(name+'-receipts.tar.gz')
 assert sha(archive)==expected['sha256']and archive.stat().st_size==expected['bytes']
 found={}
 with tarfile.open(archive,'r:gz')as stream:
  for item in stream:
   p=Path(item.name);assert item.isfile()and not p.is_absolute()and '..'not in p.parts and item.name not in found
   data=stream.extractfile(item).read();assert len(data)==item.size
   value=hashlib.sha256(data).hexdigest();assert(raw/p).is_file()and not(raw/p).is_symlink()and sha(raw/p)==value
   found[item.name]=value
 assert len(found)==expected['files']
 assert set(found)=={str(p.relative_to(raw))for p in raw.rglob('*')if p.is_file()}
 return found

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',choices=['http','state','semantic','assembler']);ap.add_argument('--out',type=Path)
 v=ap.parse_args()
 if v.worker:worker(v.worker);return
 assert v.out and v.out.parent==A and not v.out.exists();assert not sys.flags.optimize
 for rel,digest in PINS.items():assert sha(A/rel)==digest,rel
 proof=read(A/'t1-hc-release-preparation-v1/root-qualification.json')
 replays={}
 for kind in ('http','state','semantic','assembler'):
  payload=subprocess.check_output([sys.executable,'-B',__file__,'--worker',kind],text=True,timeout=120)
  replays[kind]=json.loads(payload)
 assert replays['http']==read(A/(N+'-root-analysis.json'))
 assert replays['state']==read(A/'t1-hc-short-default-pw2-state-v2-root-analysis.json')
 assert replays['semantic']==read(A/(N+'-semantic-probes.json'))
 assert replays['assembler']==proof
 archive_inventory={};rawfiles=0
 for name,pin in proof['archived_gate_receipts'].items():
  actual=archive_check(name,pin);key=next(k for k,a in proof['analysis'].items()if name in proof['gates']and a.get('input_manifest_sha256')==proof['gates'][name]['manifest_sha256'])
  assert actual==proof['analysis'][key]['raw_files'];rawfiles+=len(actual)
  archive_inventory[name]=dict(**pin,all_archived_bytes_equal_collected_files=True)
 assert rawfiles==proof['raw_files_reverified']==1679
 manifest=read(D/'manifest.json');assert manifest['frozen']and len(manifest['files'])==221
 for rel,digest in manifest['files'].items():assert sha(D/rel)==sha(RAW/'harness'/rel)==digest
 L=[rows(R/arm/'native-legs.jsonl')for arm in ('00-C0','01-N1','02-P1')]
 core=['generated','prompt_tokens','finish','drafts_accepted','drafts_offered','reused','prompt_read','chunk']
 direct_keys=['sequence','native_cap','native_options','prompt_ids','native_T_ids','pp_progress']
 assert len(L[0])==len(L[1]);work=[]
 for left,right in zip(L[0],L[1]):
  assert all(left[k]==right[k]for k in direct_keys)
  assert all(left['done'][k]==right['done'][k]for k in core)
  for key in ('hits','lookups','ram_blobs','file_blobs','file_mb','offloaded','experts_streamed'):
   if left['done'][key]!=right['done'][key]:work.append(dict(sequence=left['sequence'],field=key,C0=left['done'][key],N1=right['done'][key]))
 assert work==replays['http']['frozen_comparison']['raw_asynchronous_work_differences']
 armrows=[];sourcepins={}
 for name in ('00-C0','01-N1','02-P1'):
  run=read(R/name/'agentops/run.json');tasks=[]
  for result in run['results']:
   task=result['task_id'];folder=R/name/'agentops'/task
   assert read(folder/'summary.json')==result
   filepath='serve/session_save_retry.py'if task=='save-retry-liveness'else'serve/logit_bias.py'
   sourcepins[name+'/'+filepath]=sha(folder/'work'/filepath)
   assert sourcepins[name+'/'+filepath]==result['final_hashes'][filepath]
   tests=[read(p)for p in folder.glob('test-*/receipt.json')]
   final_success=[t for t in tests if t['result']['ok']and t['checkout_after'][filepath]==result['final_hashes'][filepath]]
   if result['status']=='passed':assert final_success and result['first_tests_pass_wall_s']is not None
   else:assert result['first_tests_pass_wall_s']is None
   tasks.append(dict(task=task,status=result['status'],tests_pass_s=result['first_tests_pass_wall_s'],
    final_sha256=result['final_hashes'][filepath],completion_tokens=sum(u['completion_tokens']for u in result['usage']),
    turns=result['turns'],tool_calls=result['tool_calls'],tool_argument_errors=result['tool_argument_errors']))
  total=sum(x['tests_pass_s']for x in tasks)if all(x['status']=='passed'for x in tasks)else None
  armrows.append(dict(arm=name,tasks=tasks,total_tests_pass_s=total))
 assert armrows[0]['total_tests_pass_s']==264.6338986720075 and armrows[1]['total_tests_pass_s']==261.64031677300227
 assert armrows[2]['total_tests_pass_s']is None and armrows[2]['tasks'][0]['status']=='turn_limit'
 semantic=replays['semantic'];assert semantic['comparisons']['logit']['C0_passed']==semantic['comparisons']['logit']['N1_passed']==21
 assert semantic['comparisons']['logit']['P1_passed']==28 and semantic['comparisons']['logit']['P1_lost']==['reverse_order_valid_dict']
 assert len(semantic['comparisons']['logit']['P1_gained'])==8
 for label in ('logit','save'):assert semantic['comparisons'][label]['C0_N1_case_results_exact']
 assert all(semantic['comparisons']['save'][arm+'_passed']==16 for arm in ('C0','N1','P1'))
 # Exact model-produced sources are read before any probe execution. No new
 # cases or changed oracle are introduced; the unchanged frozen probe is replayed.
 c0=(R/'00-C0/agentops/logit-bias-cache-identity/work/serve/logit_bias.py').read_text()
 p1=(R/'02-P1/agentops/logit-bias-cache-identity/work/serve/logit_bias.py').read_text()
 assert 'parts.append((type(token).__name__, token, type(bias).__name__, bias))'in c0
 assert 'entry = _cache.get(key)'in c0 and 'json.dumps(value, sort_keys=True'in p1
 assert proof['candidate_commit']is None and proof['canonical_build_pending']and not proof['production_promoted']
 assert proof['root_gate_decisions']['heldout_original_semantic_probe_pass_sets_equal']
 assert proof['production_decision']['new_profile_selected']is False
 assert proof['production_decision']['KNOWN_PP4_selected']is False
 assert proof['production_decision']['HTTP_budget_policy_changed']is False
 assert not proof['production_decision']['full_task_correctness_claim']and not proof['production_decision']['all_AgentOps_tasks_passed_claim']
 assert proof['gates'][N]['expected_exit']==1 and proof['gates']['t1-hc-short-pw2-abba-v2']['expected_exit']==1
 assert not replays['http']['hidden_GPU_state_claim']and not replays['state']['raw_MTP_bitwise_claim']
 for rel,digest in PINS.items():assert sha(A/rel)==digest,rel
 for rel,digest in manifest['files'].items():assert sha(D/rel)==digest,rel
 report=dict(status='INDEPENDENT_HC_QUALIFICATION_SCOPED_REPLAY_PASS',blockers=[],root_proof_sha256=PINS['t1-hc-release-preparation-v1/root-qualification.json'],
  pinned_inputs=PINS,archived_gate_inventory=archive_inventory,raw_files_independently_rehashed=rawfiles,
  HTTP_root_reproducer_result_exact=True,state_root_reproducer_result_exact=True,semantic_frozen_probe_result_exact=True,
  assembler_result_exact_without_existing_receipt_write=True,
  worker_side_effects_blocked=['all write opens','mkdir/remove/rename/symlink/link','subprocess/process launch','socket connect/bind/name lookup'],
  HTTP_request_count=replays['http']['actual_HTTP_requests_replayed'],SSE_events=replays['http']['actual_SSE_events_replayed'],native_legs=sum(map(len,L)),
  C0_N1_full_native_input_output_options_PP_and_CORE_exact=True,native_CORE=core,
  asynchronous_work_differences_preserved=work,asynchronous_work_equality_required=False,
  actual_HC=replays['http']['arms'][1]['HC'],tasks_and_timings=armrows,
  HTTP_wall_percent=100*(armrows[1]['total_tests_pass_s']/armrows[0]['total_tests_pass_s']-1),
  HTTP_timing_scope='one matched fresh pair including tools/tests and equal diagnostic wire IO; no statistical or sustained-decode claim',
  semantic_comparisons=semantic['comparisons'],final_model_source_pins=sourcepins,
  semantic_source_findings={
   'C0_N1_logit':'Identical model output preserves tuple key without container-shape identity; hashing nested values occurs outside try; float signed-zero values alias. Eight frozen cases fail equally.',
   'C0_N1_save':'Captured engine/process identity, ended/poll checks run during wait and immediately before each retry; bounded deadline/retries and last refusal retained;16/16 frozen cases match.',
   'P1_logit':'JSON sorted key repairs eight old cases but aliases different valid dict insertion orders; warm cache returns earlier normalized iteration order. Frozen reverse_order_valid_dict fails; placement is not promoted.',
   'P1_save':'Final helper appears correct on16/16 frozen cases, but task reached12-turn limit without golden final tests-pass; no suite tests-pass time or retroactive success.'},
  qualification_boundary='Exact HC arithmetic/runtime update on same default-CPU PW2 policy and old placement; inherited model/task defects remain explicit.',
  state_scope=dict(requests=69,owner_observations=264,committed_fields=replays['state']['committed_state_fields'],
   same_policy_rollback_STOP_reset_remount_64K_256K=True,first_logits_PW2_claim=False,universal_raw_MTP_state_claim=False),
  original_ABBA_counter_FAIL_preserved=True,original_combined_P1_quality_FAIL_preserved=True,
  old_I15_snapshot_imported=False,selected_T1R1_recovery_replayed=True,
  canonical_commit_and_build_and_actual_cutover_pending=True,production_promoted=False,
  no_GPU_MI50_HTTP_Docker_build_G_or_golden_mutation=True,review_script_sha256=sha(__file__))
 v.out.open('xb').write((json.dumps(report,indent=2,ensure_ascii=False)+'\n').encode())
 print(json.dumps(dict(status=report['status'],out=str(v.out),sha256=sha(v.out),raw_files=rawfiles,HTTP_requests=report['HTTP_request_count'],SSE=report['SSE_events'],native=report['native_legs'],blockers=[])))

if __name__=='__main__':main()
