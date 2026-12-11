#!/usr/bin/env python3
"""Root readback of exact application scope, frozen tests and counter differences."""
from pathlib import Path
import hashlib,importlib.util,json,sys
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
N='t1-pw2-feedback-pipe-heldout-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
review=A/(N+'-independent-result-review.json')
assert sha(review)=='26a1520c982d8fc138a0137eca932bd25a4b7541173e1bd23000e3ed4ba74ee1'
spec=importlib.util.spec_from_file_location('independent_feedback_replay',A/'review_t1_feedback_pipe_result_v1.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.analyze();expected=json.loads(review.read_text())
assert json.loads(json.dumps(result))==expected
assert result['role_OFF_ON_actual_requests_responses_and_final_sources_exact'] is True
assert result['role_OFF_ON_native_generated_prompt_finish_reuse_read_MTP_chunk_exact'] is True
assert result['role_OFF_ON_native_hits_lookups_exact'] is False
assert result['frozen_pure_comparator']['all_observed_exact'] is False
assert result['all_six_frozen_task_tests_pass'] is True
assert result['all_original_golden_files_byte_exact'] is True
assert result['semantic_conclusion']['roleview_quality_regression_observed'] is False
assert result['semantic_conclusion']['all_tasks_semantically_complete_claim'] is False
assert len(result['archive_files'])==1105
report=dict(status='ROOT_T1_DEFAULT_PW2_STABLE_FEEDBACK_RUNTIME_AND_TESTS_PASS',
 scope='Actual ordinary T1 application/runtime protocol and unchanged frozen tests; hidden state is a separate gate.',
 packet=N,serving_ELF=m.ELF,source_sha256='5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934',
 archive_sha256=result['archive_sha256'],manifest_sha256=result['manifest_sha256'],
 independent_review_sha256=sha(review),independent_review_reexecuted_equal=True,
 source_final_diffs_reviewed_by_root=True,semantic_probes_reexecuted_by_root=True,
 actual_HTTP_requests=56,actual_SSE_events=31351,archive_files=1105,
 all_original_golden_files_byte_exact=True,frozen_tests_or_budgets_changed=False,
 C0_N1_model_history_responses_usage_sources_exact=True,
 C0_N1_native_output_MTP_reuse_PP_partition_exact=True,
 C0_N1_full_native_accounting_exact=False,full_target_hidden_state_claim=False,
 native_accounting_differences=result['asynchronous_accounting_differences'],
 source_accounting_explanation=result['accounting_source'],
 frozen_failures_preserved=dict(job_exit=1,lease_exit=1,observer_type_mismatch=True,
  strict_all_observed_comparator=False,error=result['original_failure']),
 arms=result['arms'],comparisons=result['comparisons'],P1_divergence=result['P1_divergence'],
 semantic_conclusion=result['semantic_conclusion'],semantic_probes_sha256=result['semantic_probes_sha256'],
 full_task_correctness_claim=False,all_AgentOps_tasks_passed_claim=False,
 timing_scope=result['timing_scope'],order_repeated=False,
 conclusion='Role-view host optimization is application-exact in this matched PW2/default CPU run, with23.414694percent less tests-pass wall. Pipe768 changes trajectories and increases tests-pass wall8.641837percent in this sample; its better logit fix is retained as quality evidence, not declared a speed win.',
 restored_I15=True,production_promoted=False)
out=A/(N+'-root-analysis.json');assert not out.exists()
out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'status':report['status'],'output':str(out),'sha256':sha(out),
 'comparisons':report['comparisons'],'strict_frozen_native_comparator_PASS':False}))
