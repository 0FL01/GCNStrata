#!/usr/bin/env python3
"""Bind completed R2 hardware gates for the original KNOWN 7..64 policy."""
from pathlib import Path
import json,hashlib
A=Path(__file__).resolve().parent
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(name,digest):
 p=A/name;assert sha(p)==digest,name
 return json.loads(p.read_text())
pins={
 't1-known-pp4-r2-state-v2-root-analysis.json':'8de3d0151a7f1d5e187cdd746044a8f3dea528c4145a01e8bead05002b81db92',
 't1-known-pp4-r2-partial-v3-root-analysis.json':'d3ccce6f412a0dcf95354103abed72e486fb3a4504417bdb174e1850ac869cf1',
 't1-known-pp4-r2-abba-v1-root-analysis.json':'a9fd515479a57a483f6181f1900ce58573c701d18467b279d0884d402b472ed1',
 't1-known-pp4-r2-agentops-v2-root-analysis.json':'85aaf92ff37ade977e7b5e994f4fdeb1c49c7660f7b101c35bff6fda605f4924',
 't1-known-pp4-r2-agentops-v2-semantic-root-replay.json':'31e2c31fb6ea20afc318b155c2764437b7e7c01874d32c37618e2429b23153a9',
 't1-known-pp4-r2-agentops-v2-independent-qualification-review-v1.json':'f92a731d88017d947faa7efe03d8e5c1da9189ee464f5fc1728c057d38ea2296',
 't1-known-pp4-r2-partial-v3-independent-raw-review.json':'e5f13f5dd65029d2a418712b3f42a7db90686d57bd9c9cfbd8781afe366b85fa',
 't1-known-pp4-r2-abba-v1-independent-raw-review.json':'c144d3b3d58d528f2e932b176dfca0d67d19f52d15ba9c5749500b5a4f2be5a4',
 't1-known-pp4-r2-agentops-v1-root-analysis.json':'8357d7ef0caa2c1ed9f25a629279c0c79039ec108825aea34d37cfdefa12b3e2',
}
docs={n:load(n,h)for n,h in pins.items()}
main=docs['t1-known-pp4-r2-state-v2-root-analysis.json'];partial=docs['t1-known-pp4-r2-partial-v3-root-analysis.json']
speed=docs['t1-known-pp4-r2-abba-v1-root-analysis.json'];agentops=docs['t1-known-pp4-r2-agentops-v2-root-analysis.json']
semantic=docs['t1-known-pp4-r2-agentops-v2-semantic-root-replay.json'];review=docs['t1-known-pp4-r2-agentops-v2-independent-qualification-review-v1.json']
assert main['main_requests']==58 and main['main_comparison']['all_committed_target_owners_exact']
assert main['main_comparison']['exact_matched_non_cancel_requests']==27 and not main['main_comparison']['raw_differences']
assert partial['protocol_requests_replayed']==40 and partial['all_27_non_cancel_comparisons_committed_state_exact']
assert partial['original_v2_failure_retained']and len(partial['three_actual_partial_cuts'])==3
assert speed['replayed_native_requests']==36 and not speed['logical_differences']
assert speed['short_PP_both_pairs_improved']and speed['short_request_both_pairs_improved']
assert speed['long_context_256K_qualified_in_prior_main58']and speed['negative97_bulk_fallback_verified']
assert agentops['status']=='ROOT_KNOWN_R2_AGENTOPS_FROZEN_QUALITY_AND_LOGICAL_NONREGRESSION_PASS'
assert agentops['comparison']['all_observed_exact']and agentops['KNOWN_dispatch_counts']==[0,0]
assert review['status']=='INDEPENDENT_KNOWN_R2_POLICY_ONLY_BOUNDED_QUALIFICATION_PASS'
assert review['independent_semantic_report_exact_to_root']and not semantic['probe_execution_failures']
for key,count in [('save',16),('logit',21)]:
 c=semantic['comparisons'][key];assert c['complete']and c['C0_N1_case_results_exact']and c['C0_passed']==c['N1_passed']==count
assert len(semantic['comparisons']['logit']['C0_failed'])==8
append=speed['timings']['positive32']['FIRST-actual-tool-append32'];m=append['metrics']
timings={k:dict(OFF=v['OFF_mean'],ON=v['ON_mean'],delta_percent=100*(v['ON_mean']/v['OFF_mean']-1),pairs=v['pairs'])for k,v in m.items()if k in('pp_ms','wall_ms')}
old=load('t1-selected-hc-lease-r2-v1/t1-lease-pins.json','2c0afd7213dc70db69b2b4be49685f399d707359474bf8f34d85b72b6d26d7c0')
elf=old['selected']['ELF']
assert all(x.get('ELF',elf)==elf for x in(main,partial,speed))
proof=dict(schema='stock-t1-known-r3-qualified-v1',status='ROOT_KNOWN_PP4_R2_BOUNDED_POLICY_QUALIFIED',
 qualified_runtime_commit='982eaa89ca79150e99f795ac1055e745a0afe242',qualified_ELF=elf,
 policy_delta={'STRATA_KNOWN_PP4':'1'},admission_rows=[7,64],known_width=6,prefill_credits=4,
 original_runtime_source_unchanged=True,default_remains_OFF=True,configured_capacity=393216,working_context=262144,
 logical_layers=48,owners=4,layer_split=[10,23,36],owner_slots=[4271,4026,4098,3549],
 weights='Original UD-Q3_K_XL Dynamic 3.1',HC='194 BF16',KV='INT8 resident32768',
 reserves_mib=[1600,2300],owned_prefill=4096,pipe=0,MTP_GPU=3,MTP_width=2,PW=2,spec=6,
 gates=dict(main58_committed_state=True,partial40_three_real_cuts=True,reset_live_remount=True,
  working256K=True,clean36_logical_exact=True,append32_reproducible_speed=True,
  AgentOps_frozen_goldens_and_full_history_exact=True,semantic_no_regression=True,
  independent_qualification=True),
 speed=dict(scope='Two paired fresh processes OFF/ON/ON/OFF; no confidence interval',append32=timings,
  output_tokens=append['output_tokens'],finish='natural EOS',sustained_decode_claim=False,
  control97_fallback=True,raw_asynchronous_work_differences=len(speed['physical_work_differences'])),
 AgentOps=dict(tasks=2,turns_per_arm=19,tools_per_arm=23,native_legs_per_arm=21,
  tests_pass_s=agentops['tests_pass_s'],KNOWN_dispatch_counts=[0,0],attributed_speedup=False,
  observed_delta_percent=agentops['observed_tests_pass_delta_percent'],
  nonregression_only=True,full_input_output_history_sources_usage_exact=True,
  native_aggregate_excluding_warmup=[x['native_aggregate_excluding_warmup']for x in agentops['results']]),
 semantic=semantic['comparisons'],evidence_sha256=pins,
 raw_archives={n:d['archive']for n,d in docs.items()if 'archive'in d},
 prior_failures_retained=dict(main_v2_partial_observer=True,AgentOps_v1_source_admission=True,
  semantic_logit_eight=True,stale_and_MTP_raw_state_differences=True),
 limitations=['No admission widening beyond existing 7..64 rows.',
  'AgentOps pair has zero KNOWN dispatch; its wall delta is not a KNOWN speed claim.',
  'Working256K passed native state schedule; no positive KNOWN dispatch at256K claim.',
  'No full393216 qualification, no first-logit equality, no raw MTP/stale storage bitwise claim.',
  'Clean append output has68 natural EOS tokens; it is not sustained decode.',
  'MTP_STAGE0 and QEngine experimental candidates are excluded.'],
 recovery_R2=old['selected'],selected_R2_deployed_sha256=old['deployed_sha256'],
 production_decision='Select only KNOWN_PP4=1 after fresh canonical main build and immutable release verification; recover selected R2 on failure.',
 production_selected=False,canonical_main_build_pending=True,source_script_sha256=sha(__file__))
out=A/'t1-known-pp4-r2-qualification-v1.json';out.open('x').write(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(path=str(out),sha256=sha(out),status=proof['status'],gates=proof['gates'])))
