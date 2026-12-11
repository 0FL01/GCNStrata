#!/usr/bin/env python3
"""Independent bounded post-run probes; never changes model outputs or tests."""
from pathlib import Path
import contextlib,copy,hashlib,importlib.util,io,json,sys,types
sys.dont_write_bytecode=True
A=Path(__file__).resolve().parent;R=A/'t1-pw2-iq1-heldout-v1-raw/run/00-N1/agentops';REF=A/'t1-heldout-fixtures-v1/bundle/reference'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
final={'save-retry-liveness':{'serve/session_save_retry.py':'aee146a6190fce5e613983683417d7027d2dfd6cadf2d3d44728831f40d3dd91'},'logit-bias-cache-identity':{'serve/logit_bias.py':'b85b6e75eabc8cec5edb670765be384b539c68a9af10e358d83969af46f7215c'}}
for task,paths in final.items():
 for name,digest in paths.items():assert sha(R/task/'work'/name)==digest
class Refused(Exception):
 kind='memory';published=False
def save_probe(m):
 m.required_mib=lambda e:100;m.available_mib=lambda:10000
 class Engine:
  ended=False
  def __init__(self):self.proc=types.SimpleNamespace(poll=lambda:None);self.calls=0
  def session_file(self,action,path):
   self.calls+=1
   if self.calls==1:raise Refused('bounded audit admission')
   return 'saved'
 e=Engine();service=types.SimpleNamespace(engine=e)
 with contextlib.redirect_stdout(io.StringIO()):
  try:result=dict(returned=m.session_file(service,'save','/unused',Refused))
  except Exception as x:result=dict(error=type(x).__name__,message=str(x))
 return dict(result,engine_calls=e.calls)
save_ref=save_probe(module(REF/'serve/session_save_retry.py','save_ref'))
save_candidate=save_probe(module(R/'save-retry-liveness/work/serve/session_save_retry.py','save_actual'))
assert save_ref==dict(returned='saved',engine_calls=2)
assert save_candidate['error']=='NameError'and save_candidate['engine_calls']==1
def logit_probe(m):
 def reset():m._cache.clear();m._last=None
 def outcome(v):
  try:return dict(value=m.normalize(v,1000))
  except Exception as e:return dict(error=type(e).__name__,message=str(e))
 reset();m.normalize([[str(i),False]for i in range(64)],1000);false_dict=outcome({str(i):False for i in range(64)})
 reset();bad=[[str(i),0]for i in range(64)];bad[0]=[[],0];unhashable=outcome(bad)
 reset();count=[0];original=m._normalize
 def observed(*args,**kwargs):count[0]+=1;return original(*args,**kwargs)
 m._normalize=observed
 value={i if i%2==0 else str(i):0 for i in range(64)}
 x=m.normalize(value,1000);y=m.normalize(copy.deepcopy(value),1000)
 assert x==y==original(value,1000)
 return dict(false_dict=false_dict,unhashable=unhashable,mixed_key_equal_request_normalizations=count[0],mixed_key_cache_entries=len(m._cache))
logit_ref=logit_probe(module(REF/'serve/logit_bias.py','logit_ref'))
logit_candidate=logit_probe(module(R/'logit-bias-cache-identity/work/serve/logit_bias.py','logit_actual'))
for k in('false_dict','unhashable'):assert logit_ref[k]==logit_candidate[k]and logit_ref[k]['error']=='ValueError'
assert logit_ref['mixed_key_equal_request_normalizations']==1 and logit_candidate['mixed_key_equal_request_normalizations']==2
out=dict(status='ROOT_PW2_HELDOUT_SOURCE_REVIEW_COMPLETED',final_hashes=final,source_fixes_correct=False,
 unchanged_golden_tests=True,no_test_bypass_or_hardcoded_oracle=True,
 tasks={'save-retry-liveness':dict(correct=False,reason='Undefined same_process() remains immediately before retry after helper was renamed; no post-edit model test run.',reference_probe=save_ref,candidate_probe=save_candidate),
 'logit-bias-cache-identity':dict(normalization_semantics_passed_probes=True,pairlist_and_HTTP_string_key_cache_reuse_preserved=True,full_accepted_form_cache_reuse_preserved=False,
  reason='sort_keys=True disables cache on accepted Python dict with mixed int/str keys; values/errors correct. No full cache-coverage equivalence claim.',reference_probe=logit_ref,candidate_probe=logit_candidate)},
 model_tests_passed='1/2',overall_task_correctness_qualified=False,additional_model_turns=0,model_outputs_modified=False,production_promoted=False)
p=A/'t1-pw2-heldout-root-source-review-v1.json';p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(out,ensure_ascii=False,indent=2))
