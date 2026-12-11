"""Replay raw/model-facing tool results and the actual subsequent HTTP inputs."""
from pathlib import Path
import hashlib,json
from t1_diagnostic_feedback_v1 import normalize_test_feedback,POLICY
NORMALIZER='4f98a5e7faceb59704f850fd8a4a84d175f26e76326d4b407e0209f699d5b7a3'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def text(value):return json.dumps(value,sort_keys=True,ensure_ascii=False)
def contract(active):
 return dict(policy=POLICY,normalizer_sha256=NORMALIZER,only_tool='run_tests',active=active,
  raw_results_preserved=True,raw_and_model_trajectories_separate=True)
def audit(out):
 out=Path(out);run=read(out/'agentops/run.json');assert run['model_feedback']==contract(True)
 reports=[]
 for summary in run['results']:
  d=out/'agentops'/summary['task_id'];raw=read(d/'raw-trajectory.json');model=read(d/'trajectory.json')
  assert sha(d/'raw-trajectory.json')==summary['raw_trajectory_sha256']
  assert sha(d/'trajectory.json')==summary['trajectory_sha256']and summary['model_feedback_policy']==POLICY
  assert len(raw)==len(model)
  for r,m in zip(raw,model):
   if 'assistant'in r:assert m==r
   else:
    assert set(r)==set(m)=={'tool','result'}and r['tool']==m['tool']
    expected=normalize_test_feedback(r['result'])[0]if r['tool']=='run_tests'else r['result']
    assert m['result']==expected
  known={};raw_results=[];model_results=[];request_checks=0;feedbacks=0;replacements=0
  turns=sorted(d.glob('turn-*'));assert len(turns)==summary['turns']
  for turn in turns:
   request=read(turn/'request.json');present=[]
   for message in request['messages']:
    if message['role']=='tool':
     key=message['tool_call_id'];assert key in known and key not in present
     assert message['content']==known[key];present.append(key);request_checks+=1
   assert present==list(known),'prior feedback missing or reordered in actual request'
   response=read(turn/'response.json');calls=response['message'].get('tool_calls',[])
   tool_files=sorted(turn.glob('tool-*.json'));assert len(tool_files)==len(calls)
   expected_feedback=set()
   for index,(call,p)in enumerate(zip(calls,tool_files),1):
    row=read(p);name=call['function']['name'];assert row['name']==name
    assert row['raw_arguments']==call['function']['arguments']and p.name==f'tool-{index:02}.json'
    result=row['result'];normalized,changes=normalize_test_feedback(result)if name=='run_tests'else(result,[])
    if name=='run_tests':
     f=turn/f'model-feedback-{index:02}.json';receipt=read(f);expected_feedback.add(f.name)
     assert receipt['schema']=='agentops-model-feedback-v1'and receipt['tool']==name
     assert receipt['policy']==POLICY and receipt['normalizer_sha256']==NORMALIZER
     assert receipt['raw_tool_record']==p.name and receipt['model_result']==normalized and receipt['changes']==changes
     assert receipt['raw_result_sha256']==hashlib.sha256(text(result).encode()).hexdigest()
     assert receipt['model_result_sha256']==hashlib.sha256(text(normalized).encode()).hexdigest()
     feedbacks+=1;replacements+=sum(x['replacements']for x in changes)
    key=call['id'];assert key not in known;known[key]=text(normalized)
    raw_results.append(dict(tool=name,result=result));model_results.append(dict(tool=name,result=normalized))
   assert {p.name for p in turn.glob('model-feedback-*.json')}==expected_feedback
  assert raw_results==[x for x in raw if'tool'in x]and model_results==[x for x in model if'tool'in x]
  assert len(raw_results)==summary['tool_calls']
  reports.append(dict(task_id=summary['task_id'],turns=len(turns),tool_results=len(raw_results),
   run_tests_feedbacks=feedbacks,replacements=replacements,actual_request_feedback_checks=request_checks,
   raw_trajectory_sha256=summary['raw_trajectory_sha256'],model_trajectory_sha256=summary['trajectory_sha256']))
 return dict(status='RAW_AND_MODEL_FEEDBACK_ACTUAL_REQUEST_REPLAY_PASS',policy=contract(True),tasks=reports,
  source_or_outcome_rewritten=False,normalization_is_not_historical_tests_pass=True)
