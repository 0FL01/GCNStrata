#!/usr/bin/env python3
"""Separate NC-only semantic probes of recorded final sources; no golden/model/file edits."""
from pathlib import Path
import contextlib,copy,hashlib,io,json,math,types

A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
D=A/'t1-pw2-feedback-pipe-heldout-v1'
R=A/'t1-pw2-feedback-pipe-heldout-v1-raw/run'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
 m=types.ModuleType('recorded_source');exec(compile(Path(p).read_text(),str(p),'exec'),m.__dict__);return m
def value(v):
 if isinstance(v,dict):return [[k,float(x).hex()]for k,x in v.items()]
 return v
def outcome(fn):
 try:return dict(kind='return',value=value(fn()))
 except Exception as e:return dict(kind=type(e).__name__,message=str(e))


def logits(path):
 ref=D/'fixture/bundle/reference/serve/logit_bias.py'
 cases=[]
 def add(name,warm,item,vocab=None,api='normalize'):
  cases.append((name,warm,item,vocab,api))
 zero=[[i,0]for i in range(64)]
 ban=[[i,False]for i in range(64)]
 add('pair_false_to_numeric_zero',[(ban,None)],zero)
 add('numeric_zero_to_pair_false',[(zero,None)],ban)
 bad=copy.deepcopy(zero);bad[0][1]=True;add('numeric_hit_must_not_accept_true',[(zero,None)],bad)
 add('pair_false_to_dict_false_outer_shape',[(ban,None)],{i:False for i in range(64)})
 add('dict_false_cold',[],{i:False for i in range(64)})
 for name,position,thing in [('unhashable_token_list',0,[]),('unhashable_token_dict',0,{}),
                            ('unhashable_bias_list',1,[]),('unhashable_bias_dict',1,{})]:
  bad=copy.deepcopy(zero);bad[0][position]=thing;add(name,[],bad)
 for name,position,thing in [('token_bool',0,True),('token_float',0,1.0),('bias_bool',1,True),
                            ('bias_nan',1,float('nan')),('bias_inf',1,float('inf')),
                            ('bias_negative_inf',1,float('-inf')),('bias_out_of_range',1,101),
                            ('token_negative',0,-1),('token_too_large',0,2147483648)]:
  bad=copy.deepcopy(zero);bad[0][position]=thing;add(name,[(zero,None)],bad)
 bad=copy.deepcopy(zero);bad[0]=[1,0];add('duplicate_id',[(zero,None)],bad)
 bad=copy.deepcopy(zero);bad[0]=['01',0];add('duplicate_normalized_leading_zero_id',[(zero,None)],bad)
 add('vocab_identity',[(zero,128)],zero,32)
 add('cannot_ban_entire_vocab',[(ban,128)],ban,64)
 negative=[[i,-0.0]for i in range(64)];positive=[[i,0.0]for i in range(64)]
 add('positive_to_negative_zero_values',[(positive,None)],negative)
 add('positive_to_negative_zero_engine_transport',[(positive,None)],negative,api='engine_key')
 add('negative_to_positive_zero_values',[(negative,None)],positive)
 add('valid_dict_matches_pairs',[(zero,None)],dict(zero))
 add('valid_string_ids_and_float_bias',[(zero,None)],[[str(i),0.0]for i in range(64)])
 add('valid_pair_false_and_numeric_ban',[(ban,None)],[[i,-100]for i in range(64)])
 add('reverse_order_valid_dict',[(dict(zero),None)],dict(reversed(zero)))
 results=[]
 for name,warm,item,vocab,api in cases:
  candidate=load(path);reference=load(ref)
  for obj,voc in warm:
   candidate.normalize(copy.deepcopy(obj),voc);reference.normalize(copy.deepcopy(obj),voc)
  if api=='normalize':
   expected=outcome(lambda:reference._normalize(copy.deepcopy(item),vocab))
   actual=outcome(lambda:candidate.normalize(copy.deepcopy(item),vocab))
  else:
   expected=outcome(lambda:' logit_bias='+','.join(f'{i}:{b:g}'for i,b in sorted(reference._normalize(item).items())))
   actual=outcome(lambda:candidate.engine_key(copy.deepcopy(item)))
  results.append(dict(case=name,pass_=actual==expected,actual=actual,expected=expected))
 # Cache remains bounded and answers an equal fresh request without another normalize.
 candidate=load(path);raw=candidate._normalize;calls=[]
 def count(v,vocab_size=None):calls.append(1);return raw(v,vocab_size)
 candidate._normalize=count
 candidate.normalize(copy.deepcopy(zero),128);candidate.normalize(copy.deepcopy(zero),128)
 equal_hit=len(calls)==1
 answer=candidate.normalize(copy.deepcopy(zero),128);answer[0]=77
 independent=candidate.normalize(copy.deepcopy(zero),128)[0]==0
 for offset in range(1,9):candidate.normalize([[i+offset*100,0]for i in range(64)],2000)
 bounded=len(candidate._cache)<=candidate._CACHE_MAX==4
 assert equal_hit and independent and bounded
 return dict(source_sha256=sha(path),cases=results,passed=sum(r['pass_']for r in results),total=len(results),
  equal_later_request_cache_hit=equal_hit,returned_mapping_independent=independent,bounded_cache=bounded,
  limitations='Bounded JSON/Python built-in input probes, not a proof over arbitrary subclasses. Same-object in-place mutation is inherited reference behavior, outside this regression claim.')


def save_case(path,case):
 m=load(path);clock=[0.0];calls=[];polls=[]
 class Refusal(Exception):
  def __init__(self,n,kind='memory',published=False):
   super().__init__(f'not enough RAM to save the session ({n} MiB plus a floor of 100 MiB needed, available 1 MiB)')
   self.kind=kind;self.published=published
 class Process:
  alive=True
  def poll(self):
   polls.append(1)
   if case=='poll_oserror':raise OSError('gone')
   return None if self.alive else 1
 process=Process();first=Refusal(10);latest=Refusal(20)
 engine=types.SimpleNamespace(proc=process,ended=False);service=types.SimpleNamespace(engine=engine)
 if case=='published':first.published=True
 if case=='other_kind':first.kind='io'
 def session_file(action,path):
  calls.append((action,path))
  if case=='success':return 'OK'
  if len(calls)==1:raise first
  if case=='retry_limit':raise latest
  return 'OK'
 engine.session_file=session_file
 def change():
  if case.startswith('replace_engine'):service.engine=types.SimpleNamespace(proc=process,ended=False)
  elif case.startswith('replace_process'):engine.proc=Process()
  elif case.startswith('ended'):engine.ended=True
  elif case.startswith('death'):process.alive=False
 def available():
  if case=='unknown_ram':return None
  if case.endswith('_before_retry'):change();return 10000
  if case.endswith('_while_wait')or case=='deadline':return 0
  return 10000
 def sleep(seconds):
  assert 0<=seconds<=m.POLL_SECONDS;clock[0]+=seconds
  if case.endswith('_while_wait'):change()
 m.available_mib=available;m.time=types.SimpleNamespace(monotonic=lambda:clock[0],sleep=sleep)
 with contextlib.redirect_stdout(io.StringIO()):
  result=outcome(lambda:m.session_file(service,'restore'if case=='restore'else'save','/fixed/session',Refusal))
 return dict(outcome=result,calls=calls,sleeps_elapsed=clock[0],polls=len(polls))


def saves(path):
 reference=D/'fixture/bundle/reference/serve/session_save_retry.py'
 names=['success','restore','published','other_kind','unknown_ram','poll_oserror','deadline','retry_limit']
 names += [state+'_'+phase for state in('replace_engine','replace_process','ended','death')for phase in('while_wait','before_retry')]
 rows=[]
 for name in names:
  expected=save_case(reference,name);actual=save_case(path,name)
  rows.append(dict(case=name,pass_=actual==expected,expected=expected,actual=actual))
 return dict(source_sha256=sha(path),passed=sum(x['pass_']for x in rows),total=len(rows),cases=rows,
  no_HTTP_or_process_launched=True,real_time_sleep=False)


def run():
 report={}
 for arm in('00-C0','01-N1','02-P1'):
  report[arm]=dict(logit=logits(R/arm/'agentops/logit-bias-cache-identity/work/serve/logit_bias.py'),
   save=saves(R/arm/'agentops/save-retry-liveness/work/serve/session_save_retry.py'))
 return dict(scope='Separate targeted CPU semantic probes; frozen golden outcomes and model outputs are unchanged.',
  results=report,no_GPU_model_HTTP_MI50_or_Docker=True)


if __name__=='__main__':print(json.dumps(run(),indent=2))
