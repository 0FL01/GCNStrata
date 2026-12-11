#!/usr/bin/env python3
"""Assemble a scoped stock-T1 runtime baseline proof only from completed pinned gates."""
from pathlib import Path
import hashlib,json,sys
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204');D=A/'t1-pw2-release-preparation-v1'
OUT=D/'root-qualification.json';assert not OUT.exists() and not sys.flags.optimize
sys.path.insert(0,str(D));import production_common as c
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(G/'src/program/generate.cpp')==c.SOURCE
mapping={
 'baseline':('t1-stock-i15-baseline-v2-root-analysis.json','ROOT_T1_BASELINE_RAW_REPLAY_PASS'),
 'abba':('t1-roleview-i15-abba-v1-root-analysis.json','ROOT_T1_ROLEVIEW_ABBA_REPLAY_PASS'),
 'serial_state':('t1-roleview-i15-state-v1-root-analysis.json','ROOT_T1_ROLEVIEW_STATE_REPLAY_PASS'),
 'agentops':('t1-roleview-i15-agentops-v1-root-analysis.json','ROOT_T1_AGENTOPS_TESTS_AND_EXACT_REPLAY_PASS'),
 'state':('t1-pw2-default-roleview-state-v1-root-analysis.json','ROOT_T1_DEFAULT_PW2_ROLEVIEW_STATE_FUNCTIONAL_PASS'),
 'heldout':('t1-pw2-feedback-pipe-heldout-v1-root-analysis.json','ROOT_T1_DEFAULT_PW2_STABLE_FEEDBACK_RUNTIME_AND_TESTS_PASS'),
 'routing_quality_limits':('t1-pw2-default-agentops-routing-v2-root-analysis.json','ROOT_T1_PW2_DEFAULT_EXECUTED_ROUTING_REPLAY_PASS_TASK_QUALITY_FAIL'),
 'profile':('t1-pw2-default-profile-v2-root-analysis.json','ROOT_T1_PW2_PROFILE_PROTOCOL_AND_SIGNED_BOUNDARY_REPLAY_PASS')}
analyses={};evidence={}
for key,(name,status)in mapping.items():
 x=read(A/name);assert x['status']==status,(name,x['status']);evidence[key]=x
 analyses[key]=dict(status=status,artifact=name,sha256=sha(A/name),
  evidence={k:v for k,v in x.items()if k not in ('raw_files','archive_files','rows','native_rows')})
base=evidence['baseline'];abba=evidence['abba'];serial=evidence['agentops']
state=evidence['state'];held=evidence['heldout'];routing=evidence['routing_quality_limits']
assert base['elf']==c.BASE_ELF and base['actual_max_context']==262144
assert len(base['semantic_checks'])==10 and all(x['passed']for x in base['semantic_checks'])
assert abba['base_ELF']==c.BASE_ELF and abba['exact_outputs_MTP_cache'] is True
assert serial['tests_passed_both_arms']=='3/3' and serial['source_fixes_reviewed_by_root']
assert serial['exact_trajectories_final_sources_usage'] and serial['tests_and_budgets_unchanged']
assert state['serving_ELF']==c.ELF and state['source_sha256']==c.SOURCE
assert state['actual_input_ids_protocol_and_state_replayed'] and state['same_policy_role_views_exact']
assert state['configured_context']==393216 and state['qualified_working_context']==262144
assert state['replayed_native_requests']==46 and state['comparison']['exact_matched_non_cancel_requests']==21
for k in ('all_committed_target_owners_exact','matched_MTP_accepted_offered_exact','actual_logical_prefix_identity_exact','completed_physical_boundaries_exact'):assert state['comparison'][k] is True,k
assert len(state['arms'])==2 and all(x['forced_nonterminal_wrong_guesses']>0 for x in state['arms'])
assert held['serving_ELF']==c.ELF and held['source_sha256']==c.SOURCE
assert held['C0_N1_model_history_responses_usage_sources_exact'] is True
assert held['C0_N1_native_output_MTP_reuse_PP_partition_exact'] is True
assert held['C0_N1_full_native_accounting_exact'] is False
assert held['frozen_failures_preserved']['strict_all_observed_comparator'] is False
assert held['frozen_tests_or_budgets_changed'] is False and held['all_original_golden_files_byte_exact']
assert held['full_task_correctness_claim'] is False and held['all_AgentOps_tasks_passed_claim'] is False
assert held['comparisons']['role_OFF_to_ON']['wall_delta_percent'] < 0
assert routing['all_tasks_passed'] is False and routing['tests_passed']==2 and routing['tests_failed']==1
runtime=A/'t1-roleview-i15-runtime-v4';build=read(A/'t1-roleview-i15-runtime-v4-build-receipt.json')
assert build['ELF']==c.ELF and build['base_ELF']==c.BASE_ELF
assert build['all_existing_libraries_byte_identical'] and build['libraries']==c.LIBRARIES
assert sha(A/'t1-roleview-i15-runtime-v4-source-receipt.json')==build['source_receipt_sha256']
assert sha(runtime/'src/program/generate.cpp')==c.SOURCE
native=read(A/'t1-pw2-feedback-pipe-heldout-v1-raw/run/01-N1/server-source.json')
qualified_flags=dict(native['runtime_flags']);assert qualified_flags.pop('STRATA_DECODE_TIMING')=='1'
assert qualified_flags==c.ENV
assert native['native_args']==['--serve',*read(A/'t1-pw2-default-roleview-state-v1/native-args.json')]
gates={}
roles={
 't1-stock-i15-baseline-v2':'original I15 stock-T1 speed/context control',
 't1-roleview-i15-abba-v1':'same-ELF serial role-view exact ABBA speed gain',
 't1-roleview-i15-state-v1':'serial exact owner states/first logits and256K',
 't1-roleview-i15-agentops-v1':'serial exact AgentOps tests-pass gain; old reporting assertion retained',
 't1-pw2-default-roleview-state-v1':'required current-policy committed state/rollback/STOP/reset/remount/256K',
 't1-pw2-feedback-pipe-heldout-v1':'required current-policy application/unchanged frozen tests nonregression; strict accounting FAIL disclosed',
 't1-pw2-default-agentops-routing-v2':'known task-quality limitation only; not an all-tasks-pass or exactness gate'}
for name,role in roles.items():
 raw=A/(name+'-raw');h=raw/'harness';run=raw/'run';manifest=read(h/'manifest.json')
 assert manifest['frozen'] is True and sha(h/'manifest.json')==sha(A/name/'manifest.json')
 for f,digest in manifest['files'].items():assert sha(h/f)==sha(A/name/f)==digest,(name,f)
 rc=int(name in ('t1-roleview-i15-agentops-v1','t1-pw2-feedback-pipe-heldout-v1','t1-pw2-default-agentops-routing-v2'))
 assert all((h/n).read_text().strip()==str(rc)for n in ('job.exit','lease.exit'))
 assert c.BASE_ELF in(run/'restored').read_text()and'Authenticated text smoke passed'in(run/'restore.log').read_text()
 original_run=(h/'last-run').read_text().strip();assert Path(original_run).parent==c.LAB
 assert all(not p.is_symlink()for p in run.rglob('*'))
 files={str(p.relative_to(run)):sha(p)for p in sorted(run.rglob('*'))if p.is_file()}
 failure=None
 if name=='t1-pw2-default-agentops-routing-v2':
  assert not(run/'failure.json').exists();s=read(run/'summary.json')
  assert s['status']=='ROUTING_COMPLETE_TASK_TESTS_FAIL'and s['routing_complete']is True and s['all_tasks_passed']is False
  tasks=read(run/'00-N1/agentops/run.json')['results']
  outcomes=[{k:t[k]for k in ('task_id','status','first_tests_pass_wall_s')}for t in tasks]
  assert [(t['task_id'],t['status'])for t in outcomes]==[('parser-hold','passed'),('tokenizer-spans','passed'),('runconfig-atomic','turn_limit')]
  assert outcomes[-1]['first_tests_pass_wall_s']is None
  failure=dict(scope='task quality turn limit',summary_status=s['status'],task_outcomes=outcomes)
 elif rc:
  f=read(run/'failure.json')
  marker="assert comparison['all_tasks_passed_both_arms']==passed"if name=='t1-roleview-i15-agentops-v1'else"assert obs['native_info']['prefill_pipe']==str(rc.pipe_setting(arm))"
  assert f['error']=='AssertionError()'and marker in f['traceback']
  failure=dict(scope='observer assertion',error=f['error'],required_trace_text=marker)
 receipt=read(A/(name+'-archive-receipt.json'))
 assert sha(A/(name+'-receipts.tar.gz'))==receipt['sha256']
 gates[name]=dict(run=original_run,manifest_sha256=sha(h/'manifest.json'),expected_exit=rc,
  raw_files=files,archive_sha256=receipt['sha256'],qualification_role=role,preserved_failure=failure)
limitations=[
 'Identical C0/N1 stock-model logit-bias final source passes12frozen tests but has outer-shape, unhashable-validation and signed-zero semantic defects (21/29separate probes). The runtime optimization did not introduce them.',
 'Default-PW2 routing AgentOps run passes parser/tokenizer; runconfig reaches original12turn cap without post-edit tests. No current3-task tests-pass total or productivity superiority over I15T2 is claimed.',
 'Historical serial optimizedT1 completed the same old3tasks in466.217394183s versus I15T2 historical333.919593913s with different model trajectories; this is not a matched causal runtime comparison.',
 'Exactness scope is matched current-policy target/output/state and application history. Raw MTP/stale physical storage and async executed cache accounting are retained, not declared universally bitwise equal.',
 'Working256K semantic context is qualified; sustained256/512-token long-context decode and configured393216full test remain future measurements.',
 'Greedy PW2 is measured. Coupled sampled PW2 remains disabled, so supported sampled requests may use the existing serial native-MTP fallback.',
 'Pipe768 improves selected PP but changes trajectories and increases heldout tests-pass wall8.641837percent; it is not selected. HC/new profile/memory transplants are not included.']
decisions=dict(unchanged_weights_and_numeric_format=True,same_policy_role_views_exact=True,
 committed_state_and_MTP_commit_rollback_qualified=True,STOP_drain_reset_remount_and_256K_qualified=True,
 heldout_frozen_tests_passed_control_and_candidate=True,heldout_complete_model_history_exact_control_and_candidate=True,
 actual_binary_identity_pinned=True,task_quality_limitations_disclosed=True)
result=dict(status='STOCK_T1_PW2_RUNTIME_BASELINE_ROOT_VERIFIED',base_commit=c.BASE_COMMIT,
 base_elf=c.BASE_ELF,serving_elf=c.ELF,candidate_sources={'src/program/generate.cpp':c.SOURCE},
 component='ordinary48layer four-owner native UD immutable CPU role views, bounded PW2/spec6 host admission',
 default_OFF=True,arithmetic_and_static_libraries_unchanged=True,qualified_native_args=native['native_args'],
 qualified_runtime_flags=qualified_flags,diagnostic_flag_removed={'STRATA_DECODE_TIMING':'1'},
 build_receipt_sha256=sha(A/'t1-roleview-i15-runtime-v4-build-receipt.json'),source_receipt_sha256=build['source_receipt_sha256'],
 libraries=c.LIBRARIES,analysis=analyses,gates=gates,root_gate_decisions=decisions,
 production_decision=dict(scope='same-policy stock T1 runtime baseline',
  frozen_tests_or_budgets_changed=False,full_task_correctness_claim=False,all_AgentOps_tasks_passed_claim=False,
  known_stock_model_limitations=limitations,
  diagnostic_feedback_policy='frozen-save-subtest-address-and-socketserver-loopback-port-v1',
  exact_roleview_optimization=True,model_trajectory_bitwise_equality_to_T2_required=False,
  heldout_tests_passed_both_arms='2/2;25frozen tests each',heldout_roleview_time_delta_percent=held['comparisons']['role_OFF_to_ON']['wall_delta_percent'],
  strict_frozen_accounting_PASS=False,quality_review_probes_do_not_modify_goldens=True,
  justification='User-selected ordinary stock T1 baseline with exact host optimization and qualified operational state, using original weights and frozen task budgets. Inherited model limitations are preserved explicitly; no perfect model or T2-quality-equivalence claim.'),
 logical_layers=48,owners=4,loop_adapter=False,native_MTP_width=2,context_configured=393216,
 context_semantically_tested=262144,full_393216_test=False,sustained_256K_decode_measured=False,
 original_UD_HC194_BF16_INT8_KV_preserved=True,reserves_mib=[1600,2300],T2_snapshots_imported=False,
 production_promoted=False,cutover_authenticated_HTTP_and_actual_identity_still_required=True)
OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(status=result['status'],proof=str(OUT),sha256=sha(OUT),gates=len(gates),
 raw_run_files=sum(len(x['raw_files'])for x in gates.values()),production_promoted=False)))
