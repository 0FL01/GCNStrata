#!/usr/bin/env python3
"""One fixed red224 request through installed production; caller owns lease."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.request


def need(ok, why):
    if not ok: raise RuntimeError(why)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.root/'harness'))
    from protocol import Client
    from harness import idle_metrics, observe_turn
    png=(a.root/'red224.png').read_bytes()
    need(hashlib.sha256(png).hexdigest()=='bca744cb09ea50114128c16c1bf819092637a5ad238373c0aab8ff7af1ffb199','Pinned red224 fixture differs')
    key=os.environ.get('STRATA_API_KEY','');need(bool(key),'Existing credential missing')
    req=urllib.request.Request('http://127.0.0.1:8080/health',headers={'Authorization':'Bearer '+key})
    with urllib.request.urlopen(req,timeout=10) as f:status=json.loads(f.read(1<<20))
    need(status.get('loaded') is True and status.get('api_key') is True and status.get('images') is True,'Vision readiness differs')
    body={'model':a.model,'messages':[{'role':'user','content':[{'type':'text','text':'What is the dominant color of the attached image? Reply with one English color word.'},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(png).decode()}}]}],
          'max_tokens':32,'temperature':0,'top_k':1,'top_p':1,'min_p':0,'repetition_penalty':1,'frequency_penalty':0,'presence_penalty':0,'seed':1234,'stream':True,'chat_template_kwargs':{'enable_thinking':False},'strata_checkpoint':False}
    client=Client('http://127.0.0.1:8080/v1',key);before=idle_metrics(client);response=client.completion(body,600);observation=observe_turn(response,before,idle_metrics(client))
    msg=response['message'];text=msg.get('content') or '';words=set(re.findall('[a-z]+',text.lower()))
    need(response['finish_reason'] in ('stop','length') and not msg.get('tool_calls') and 'red' in words and not words.intersection({'blue','green','yellow','orange','purple','violet','black','white','pink','brown','gray','grey'}) and not re.search(r'\bnot\s+(?:a\s+)?red\b',text,re.I),'Vision did not identify the supplied red image')
    need(all((observation['history'].get(k) or 0)==0 for k in ('ram_blobs','file_blobs','file_mb')),'Vision triggered expert streaming')
    result={'status':'PASS','fixture_sha256':hashlib.sha256(png).hexdigest(),'identified_color':'red','response_sha256':hashlib.sha256(json.dumps(response,sort_keys=True).encode()).hexdigest(),'observation':observation,'vision':{'images':status['images'],'functional_request':True}}
    with a.out.open('x') as f:json.dump(result,f,sort_keys=True);f.write('\n')
    a.out.chmod(0o600);print(json.dumps({'status':'PASS','identified_color':'red'}))


if __name__=='__main__':main()
