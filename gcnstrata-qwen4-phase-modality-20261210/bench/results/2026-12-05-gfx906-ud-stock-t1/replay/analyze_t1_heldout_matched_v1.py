#!/usr/bin/env python3
"""Compare immutable matched C0/N1 heldout evidence; retain semantic failure."""
from pathlib import Path
import hashlib,json,os
A=Path(os.environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent))
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
names=('t1-roleview-i15-heldout-c0-v1','t1-roleview-i15-heldout-v1')
analyses=[read(A/(n+'-root-analysis.json'))for n in names]
raw=[A/(n+'-raw')/'run'/arm for n,arm in zip(names,('00-C0','00-N1'))]
for a in analyses:
 assert a['status']=='ROOT_T1_HELDOUT_TESTS_PASS' and a['tests_and_budgets_unchanged']
 assert a['source_fixes_reviewed_by_root'] and a['source_fixes_correct']is False
 assert a['full_task_correctness_qualified']is False and a['zero_tool_argument_errors']
 assert a['native_requests']==23 and a['serving_ELF']=='5c0f8ce652d2baf5480241761a8705c63a8a12794f5c7720d99f78d6d4a18378'
native_fields=('generated','prompt_tokens','finish','drafts_accepted','drafts_offered','reused','hits','lookups','ram_blobs','file_blobs','prompt_read','offloaded','chunk','experts_streamed')
for x,y in zip(analyses[0]['native_rows'],analyses[1]['native_rows']):
 for k in native_fields:assert x[k]==y[k],(k,x,y)
tasks=[]
for x,y in zip(analyses[0]['tasks'],analyses[1]['tasks']):
 for k in ('task_id','status','tests','turns','tool_calls','tool_argument_errors','completion_tokens','edits','trajectory_sha256','final_hashes'):
  assert x[k]==y[k],(x['task_id'],k)
 name=x['task_id'];p0=raw[0]/'agentops'/name;p1=raw[1]/'agentops'/name
 assert (p0/'trajectory.json').read_bytes()==(p1/'trajectory.json').read_bytes()
 for path,digest in x['final_hashes'].items():
  assert sha(p0/'work'/path)==sha(p1/'work'/path)==digest
 tasks.append(dict(task_id=name,tests_pass=True,full_task_correct=name=='save-retry-liveness',
  trajectory_exact=True,final_source_exact=True,turns=x['turns'],tool_calls=x['tool_calls'],completion_tokens=x['completion_tokens'],
  C0_tests_pass_s=x['tests_pass_s'],N1_tests_pass_s=y['tests_pass_s'],
  time_reduction_percent=100*(1-y['tests_pass_s']/x['tests_pass_s']),final_hashes=x['final_hashes']))
out=dict(status='ROOT_T1_ROLEVIEW_HELDOUT_EXACT_NONREGRESSION_WITH_INHERITED_TASK_FAILURE',
 tasks=tasks,all_frozen_tests_pass=True,full_heldout_task_correctness=False,heldout_correct_tasks=1,heldout_tasks=2,
 source_optimization_regression_observed=False,task_failure_in_original_stock_control=True,
 quality_parity_with_T2_established=False,production_qualified=False,
 C0_total_tests_pass_s=analyses[0]['total_tests_pass_s'],N1_total_tests_pass_s=analyses[1]['total_tests_pass_s'],
 total_time_reduction_percent=100*(1-analyses[1]['total_tests_pass_s']/analyses[0]['total_tests_pass_s']),
 completion_tokens=analyses[0]['completion_tokens'],turns=analyses[0]['turns'],tool_calls=analyses[0]['tool_calls'],
 native_semantic_fields_exact=list(native_fields),native_decode_tps=[a['aggregate_native_decode_tps']for a in analyses],
 analyses={n:sha(A/(n+'-root-analysis.json'))for n in names},
 source_review_sha256=sha(A/'t1-heldout-v1-root-source-review.json'),
 limitations=['One fresh process per arm, N1 then C0; descriptive task timing, no confidence interval.',
 'Final logit_bias patch passes frozen12 tests but misses dict-versus-pairlist cache identity and unhashable validation.',
 'No model output, test, budget or historical failure was modified. Exact nonregression does not make the incomplete repair correct.'])
p=A/'t1-roleview-i15-heldout-matched-v1-root-analysis.json';p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(out,ensure_ascii=False,indent=2))
