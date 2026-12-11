#!/usr/bin/env python3
"""Assemble completed, narrowly scoped HC qualification from immutable root replays."""
from pathlib import Path
import hashlib,importlib.util,json,sys,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
D=A/'t1-hc-release-preparation-v1'
T=A/'t1-hc-release-preparation-v1.draft'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,ensure_ascii=False);f.write('\n')
def main():
 assert not sys.flags.optimize;sys.dont_write_bytecode=True
 contract=read(T/'root-proof-contract.json')
 assert contract['status']=='SCHEMA_ONLY_NOT_A_QUALIFICATION_PROOF'
 assert contract['required_status']=='STOCK_T1_HC_SHORT_PW2_RUNTIME_ROOT_VERIFIED'
 assert contract['pending_heldout_status']=='ROOT_T1_HC_HELDOUT_APPLICATION_EXACT_PASS'
 inherited=A/'t1-pw2-release-preparation-v1/root-qualification.json'
 assert sha(inherited)=='1ea0ea73abec0517a86e0f2bb6bc7f9496594cbbe8d21a083789ccb3f9aa46e2'
 assert read(inherited)['status']=='STOCK_T1_PW2_RUNTIME_BASELINE_ROOT_VERIFIED'
 analyses={};pins={};gates={};raw_count=0;archive_pins={}
 all_gates=dict(contract['required_known_analysis'],heldout=['t1-hc-profile-feedback-heldout-v1',
  'ebbfb86ee70c72a5a66e903ee7ef94c4ea9d76bdcdd2e1bda63b85c6d47c76aa','ROOT_T1_HC_HELDOUT_APPLICATION_EXACT_PASS'])
 for key,(name,pin,status)in all_gates.items():
  path=A/(name+'-root-analysis.json');assert sha(path)==pin
  proof=read(path);assert proof['status']==status;analyses[key]=proof;pins[key]=pin
  raw=A/(name+'-raw');h=raw/'harness';run=raw/'run';files=proof['raw_files']
  assert set(files)=={str(p.relative_to(raw))for p in raw.rglob('*')if p.is_file()}
  for rel,digest in files.items():assert sha(raw/rel)==digest,(name,rel)
  raw_count+=len(files)
  archive=A/(name+'-receipts.tar.gz');assert sha(archive)==proof['archive_sha256']
  with tarfile.open(archive,'r:gz')as t:
   seen=set()
   for m in t:
    assert m.isfile()and not Path(m.name).is_absolute()and '..'not in Path(m.name).parts and m.name not in seen
    assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==files[m.name];seen.add(m.name)
   assert seen==set(files)
  archive_pins[name]=dict(sha256=sha(archive),bytes=archive.stat().st_size,files=len(files))
  manifest=read(h/'manifest.json');assert sha(A/name/'manifest.json')==sha(h/'manifest.json')==proof['input_manifest_sha256']
  for rel,digest in manifest['files'].items():assert sha(h/rel)==sha(A/name/rel)==digest
  expected=1 if key in('abba','heldout')else 0
  assert all((h/n).read_text().strip()==str(expected)for n in('job.exit','lease.exit'))
  preserved=None
  if key=='abba':
   failure=read(run/'failure.json')
   preserved=dict(scope='strict asynchronous work-counter assertion',error=failure['error'],
    required_trace_text='same-v5 HC changed output/input/cache/MTP evidence; inspect preserved mismatches')
   assert preserved['required_trace_text']in failure['traceback']
  elif key=='heldout':
   outcome=read(run/'summary.json');assert not(run/'failure.json').exists()
   assert outcome['status']=='HC_PROFILE_HELDOUT_GATE_FAIL'and outcome['HC_OFF_ON_logical_application_exact']is True
   assert [x['all_passed']for x in outcome['results']]==[True,True,False]
   preserved=dict(scope='separate P1 numerical placement task outcome',P1_tasks=outcome['results'][2]['tasks'])
  else:assert not(run/'failure.json').exists()
  gates[name]=dict(manifest_sha256=sha(h/'manifest.json'),run=(h/'last-run').read_text().strip(),
   raw_files={rel[4:]:digest for rel,digest in files.items()if rel.startswith('run/')},
   expected_exit=expected,preserved_failure=preserved)
 shadow,abba,state,heldout=(analyses[k]for k in('shadow','abba','state','heldout'))
 assert shadow['native_requests']==72 and shadow['exact_active_state']and shadow['exact_first_logits']
 assert shadow['shadow_real_T1_activations']and shadow['HC']['S1']['shadow_words']==1044096
 assert shadow['HC']['S1']['actual_short_T']==[96,140,184,240,404,511]
 assert abba['replayed_native_requests']==56 and abba['core_signatures_all_four_exact']and len(abba['original_strict_mismatches'])==20
 assert abba['job_exit']==abba['lease_exit']==1 and abba['actual_selected_T1_recovery']
 for name in('coding-C04-512','coding-C01-256'):
  for metric in('pp_ms','ttft_ms','wall_ms'):
   pairs=abba['timings'][name]['metrics'][metric]['pairs'];assert len(pairs)==2 and all(x['candidate_minus_control']<0 for x in pairs)
 assert state['replayed_native_requests']==69 and state['replayed_owner_states']==264
 assert state['same_policy_HC_exact']and state['v4_bridge_to_v5_default_OFF_exact']and state['actual_selected_T1_recovery']
 assert state['qualified_working_context']==262144 and state['configured_context']==393216
 assert state['HC_requested_scratch_bytes']==0 and state['PW2']is True and state['spec_capacity']==6 and state['MTP_drafts']==2
 assert heldout['HC_pair_all_four_frozen_task_tests_pass']and heldout['C0_N1_actual_requests_responses_history_usage_final_sources_exact']
 assert heldout['C0_N1_full_native_input_output_IDS_finish_MTP_prefix_PP_exact']and heldout['actual_selected_T1_recovery']
 assert heldout['original_combined_failure_preserved']and not heldout['profile_gate_pass']
 assert heldout['native_requests_replayed']==64 and heldout['actual_HTTP_requests_replayed']==58
 semantic=A/'t1-hc-profile-feedback-heldout-v1-semantic-probes.json'
 assert sha(semantic)==heldout['semantic_probes_sha256']=='5118f2d924568e1dd83ba4424701e32b9de849da5fcbfd9f4f617273df940cc6'
 for label in('logit','save'):assert heldout['semantic_comparisons'][label]['C0_N1_case_results_exact']
 assert heldout['semantic_comparisons']['logit']['C0_passed']==21 and heldout['semantic_comparisons']['save']['C0_passed']==16
 for rel,digest in contract['candidate_sources'].items():assert sha(G/rel)==digest
 integration=A/'t1-hc-short-v5-worktree-integration-receipt.json'
 assert sha(integration)=='c4b61583eae8e78c2d7bfe01b201a865d06fe677f2e6169bd80cab0c6cc289ea'
 build=read(A/'t1-hc-profile-feedback-heldout-v1/build/build-receipt.json')
 assert build['ELF']==contract['serving_elf']and build['only_prefill_library_changed']and build['existing_N4_kernel_object_byte_identical']
 assert build['N4_kernel_object_sha256']=='191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c'
 q=dict(status=contract['required_status'],serving_elf=contract['serving_elf'],base_elf=contract['base_elf'],build_base_elf=contract['build_base_elf'],
  candidate_sources=contract['candidate_sources'],inherited_R1_root_proof_sha256=sha(inherited),
  inherited_R1_qualification_sha256=contract['inherited_R1_qualification_sha256'],
  qualified_runtime_flags=contract['qualified_runtime_flags'],qualified_native_args=contract['qualified_native_args'],
  default_OFF=True,libraries=build['libraries'],N4_kernel_object_sha256=build['N4_kernel_object_sha256'],
  root_gate_decisions=contract['root_gate_decisions'],analysis=analyses,analysis_sha256=pins,gates=gates,
  production_decision=dict(scope='same-policy stock T1 HC short runtime update',
   reason='Reuse the existing exact N4 HC short-prefill arithmetic and dead call-scoped scratch in qualified stock T1. Both clean ABBA pairs improve short prefill and wall; matched HTTP preserves every request, native ID, MTP and final source.',
   frozen_tests_or_budgets_changed=False,full_task_correctness_claim=False,all_AgentOps_tasks_passed_claim=False,
   new_profile_selected=False,KNOWN_PP4_selected=False,HTTP_budget_policy_changed=False,
   known_stock_model_limitations=['Matched HC pair retains the same incomplete logit-bias solution:21/29 frozen semantic probes; SAVE16/16.',
    'Original current T1 three-task routing suite was2/3:runconfig reached12-turn limit.',
    'New T1 expert profile is not selected:SAVE turn_limit, no complete suite tests-pass time, and one semantic pass-set regression despite eight improved cases.',
    'No universal model correctness or all raw physical/MTP backing equality claim.'],
   diagnostic_feedback_policy='frozen-save-subtest-address-and-socketserver-loopback-port-v1',
   performance_scope='two paired fresh native ABBA observations; one matched HTTP pair; no confidence interval',
   measured_short_PP_percent={'C04':100*(1899.05/1964.1-1),'C01':100*(1637.9/1705.5-1)},
   measured_HTTP_tests_pass_s=[264.6338986720075,261.64031677300227],
   measured_HTTP_tests_pass_percent=heldout['comparisons']['HC_OFF_to_ON']['wall_delta_percent'],
   long_PP_speedup_claim=False,sustained_decode_speedup_claim=False),
  original_UD_HC194_BF16_INT8_KV_preserved=True,T2_snapshots_imported=False,logical_layers=48,owners=4,loop_adapter=False,
  native_MTP_width=2,verifier_capacity=6,context_configured=393216,context_semantically_tested=262144,INT8_resident=32768,
  reserves_mib=[1600,2300],physical_expert_slots=[4271,4026,4098,3549],production_promoted=False,
  new_candidate_kernel=False,new_requested_HC_device_scratch_bytes=0,integration_receipt_sha256=sha(integration),
  archived_gate_receipts=archive_pins,raw_files_reverified=raw_count,semantic_probes_sha256=sha(semantic),
  candidate_commit=None,canonical_build_pending=True,source_of_authorization='User requested qualified runtime commits, push to main, canonical build and production promotion.',
  no_GPU_build_deploy_or_model_run_by_assembler=True)
 sys.path.insert(0,str(T));import hc_policy as hp,production_common as common
 hp.validate_proof(q,common.ENV)
 assert not D.exists();D.mkdir();put(D/'root-qualification.json',q)
 receipt=dict(status='ROOT_T1_HC_QUALIFICATION_ASSEMBLY_PASS',proof=str(D/'root-qualification.json'),sha256=sha(D/'root-qualification.json'),
  raw_files=raw_count,analysis_sha256=pins,source_integration_sha256=sha(integration),production_promoted=False)
 put(A/'t1-hc-root-qualification-assembly-v1.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
