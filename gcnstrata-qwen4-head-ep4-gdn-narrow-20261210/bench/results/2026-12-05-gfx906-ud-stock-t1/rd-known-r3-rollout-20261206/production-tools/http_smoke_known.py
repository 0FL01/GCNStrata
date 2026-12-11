#!/usr/bin/env python3
"""Run inside selected container. Credentials remain in the process environment."""
from pathlib import Path
import copy, hashlib, json, os, sys, urllib.request, urllib.error
config_path=Path(sys.argv[1]);model=sys.argv[2]
cfg=json.loads(config_path.read_text());assert cfg['model_name']==model
assert cfg['reasoning_tool_literals_plain'] is True and cfg['reasoning_close_retry'] is True
assert cfg['env']['STRATA_UD_T1_CPU_ROLE_VIEW']=='1' and cfg['env']['STRATA_ROUTE_TAIL_SKIP']=='0'
assert '--loop-adapter' not in cfg['args']
assert all(cfg['env'].get(k)=='1'for k in('STRATA_HC_BF16_N4_SHORT','STRATA_HC_BF16_N4_DIRECT_SHORT','STRATA_UD_T1_HC_N4_SHORT'))
assert cfg['env']['STRATA_KNOWN_PP4']=='1'and 'STRATA_HC_BF16_N4_SHADOW'not in cfg['env']
for path,digest in [('/src/serve/server.py','9a591aa20557e524b3a803e9aca4ab11f0cd43a03eec5081426793d5c8697496'),('/src/serve/frontend.py','427902685155e23ea65c2a4f9be08ad37892b1697ae6e7a476a3add02b40322d')]:
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
base='http://127.0.0.1:8080'
headers={'Authorization':'Bearer '+os.environ['STRATA_API_KEY'],'Content-Type':'application/json'}
def get(path):return json.load(urllib.request.urlopen(urllib.request.Request(base+path,headers=headers),timeout=15))
def post(path,body,timeout=180):return json.load(urllib.request.urlopen(urllib.request.Request(base+path,json.dumps(body).encode(),headers),timeout=timeout))
health=get('/health');assert health['loaded'] and health['api_key'] and health['max_context']==393216 and health['model']==model
try:urllib.request.urlopen(base+'/v1/models',timeout=10)
except urllib.error.HTTPError as e:assert e.code==401
else:raise RuntimeError('unauthenticated API accepted')
models={x['id']:x for x in get('/v1/models')['data']};assert model in models
assert cfg['aliases']
for alias in cfg['aliases']:assert models[alias]['alias_of']==model
alias=cfg['aliases'][0]
sample=post('/v1/chat/completions',dict(model=alias,messages=[dict(role='user',content='In one sentence, what is a stable sort?')],stream=False,max_tokens=64,seed=12345,temperature=1,top_p=.95,top_k=20,presence_penalty=1.5,chat_template_kwargs=dict(enable_thinking=False)))
sc=sample['choices'][0]
assert sample['model']==alias and 0<sample['usage']['completion_tokens']<=64
assert sc['message'].get('content') and sc['finish_reason'] in ('stop','length')
budget=post('/v1/chat/completions',dict(model=model,messages=[dict(role='user',content='Explain why a stable sort preserves the original order of equal keys. Give one small example.')],stream=False,max_tokens=128,temperature=0,seed=1234,reasoning_effort='high',reasoning_budget_tokens=32))
bc=budget['choices'][0]
assert budget['model']==model and 0<budget['usage']['completion_tokens']<=128
assert bc['message'].get('content') and bc['finish_reason'] in ('stop','length')
sys.path.insert(0,'/src')
from serve import server as S
tok=S.load_tokenizer(Path(cfg['tokenizer']));tpl=Path(cfg['tokenizer'])/'chat_template.jinja'
counter=S.Service(S.MockEngine(tok,'',max_context=393216),tok,S.ChatTemplate(tpl if tpl.exists() else S.ROOT/'serve/chat_template.jinja'),model_name=model)
counter.apply_settings(S.model_settings(cfg));counter.read_shared(str(config_path))
request=dict(model=model,max_tokens=8,thinking=dict(type='enabled',budget_tokens=20),messages=[dict(role='user',content='First'),dict(role='assistant',content=[dict(type='thinking',thinking='Quoted <tool_call> and </tool_response>.'),dict(type='text',text='answer')]),dict(role='user',content='Next')])
normalized=counter.with_shared(copy.deepcopy(request),'anthropic')
messages,tools,kw=S.anthropic_to_messages(normalized,counter.anthropic_think_unasked)
on=counter.encode_prompt(messages,tools,kw,store=False);counter.reasoning_tool_literals_plain=False
off=counter.encode_prompt(messages,tools,kw,store=False)
assert on!=off and len(on)>len(off)
count=post('/v1/messages/count_tokens',request,20);assert count=={'input_tokens':len(on)}
status=get('/status');assert status['busy'] is False and status['queued']==0
print(json.dumps(dict(status='SELECTED_T1_AUTHENTICATED_HTTP_SMOKE_PASS',model=model,alias=alias,unauthenticated_status=401,
 sampled_completion_tokens=sample['usage']['completion_tokens'],sampled_finish=sc['finish_reason'],sampled_content=sc['message']['content'],
 reasoning_budget=32,budget_completion_tokens=budget['usage']['completion_tokens'],budget_finish=bc['finish_reason'],budget_content=bc['message']['content'],
 count_tokens=count['input_tokens'],legacy_policy_count=len(off),reasoning_tool_literals_plain=True,idle=True)))
