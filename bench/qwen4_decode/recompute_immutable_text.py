#!/usr/bin/env python3
"""CPU replay of the immutable image runtime's text-only R16/033–035 gates."""
import argparse
import json
from pathlib import Path
import sys

import recompute_w4a4_runtime as raw
from recompute_w4a4_runtime import sha, need, load

PLAN = 'c842f2c2f189dbe983cc5f41282c8abf5eac2858f50f3467c812386a41cb43d6'
JOBS = {
    'performance': ('033-immutable-text-64k', 'd88cefae19dee60739c0cec353f00011b8dd8e44658e31bd0664599e5c75a66c'),
    'state': ('034-immutable-text-state', 'fb6b20a38ec6e6f625362bc2f7bdf49f90430dea5b3a1aa08b6759c6708d35c5'),
    'capacity': ('035-immutable-text-350k', '3b90f0f24116f0d2a1830fdff54e4005e04fe055b6ac12dd6f4bf62fe7d10805')}
STATE = {'actual/base':64,'hot/live-append':64,'hot/remount':32,'hot/detour':16,'reset/control':32,
         'reset/after-decode':32,'reset/after-prefill':32,'stop/decode-control':64,'stop/decode':4096,'stop/prefill':32}


def run(campaign):
    files = {}; verdicts = {}; owner = None
    for mode,(name, expected) in JOBS.items():
        jp = campaign/'jobs'/(name+'.json'); rp=jp.with_suffix('.result.json'); j,t=load(jp),load(rp)
        need(sha(jp)==expected==t['job_sha256'] and t['job']==name and t['returncode']==0 and
             not t['timed_out'] and t['cleanup_error'] is None and t['stop_reason'] is None, 'Foreign or incomplete terminal')
        args=j['argv']; pp=Path(args[args.index('--plan')+1]); need(sha(pp)==PLAN==args[args.index('--plan-sha256')+1], 'Foreign plan')
        p=load(pp); sys.path.insert(0,str(Path(args[2]).parent)); import run_native as worker
        p,q=worker.native_inputs(pp,PLAN); tools=Path(p['tools'])/'bench/qwen4_decode'
        sys.path[:0]=[str(tools),str(tools.with_name('qwen4_frontier'))]; import qualify_spec as gate
        need(str(campaign)==p['execution']['campaign'] and sha(worker.__file__)==p['driver_sha256'], 'Different campaign/driver')
        for path,digest in {**j['pins'],**p['pins']}.items(): need(sha(path)==digest,'Input changed: '+path); files[path]=digest
        files.update({str(f):sha(f) for f in (jp,rp,pp)})
        if owner is None: owner=worker.prove_prerequisites(p,q,files)
        row=worker.prove_native_gate(mode,p,q,files,owner); root=campaign/name; native=root/'native'
        summary=load(native/'summary.private.json'); state=mode=='state'; raw.observer_descriptor(gate,summary['identity'],state)
        checked=worker.evaluate(gate,q,mode,native); need(all(row[k]==v for k,v in checked.items()),'Hardware wrapper result differs')
        fixtures=load(q['fixtures']['path']); corpus=load(q['corpus']['path']); base,other=[gate.p.corpus_rows(corpus,64,[q[k+'_index']])[0]['ids'] for k in ('base','other')]
        def ids(case,prior):
            if case=='actual/base': return base
            if case=='hot/detour': return other
            if case=='hot/live-append': return base+prior['actual/base']['tokens']
            if case=='hot/remount': return base+prior['actual/base']['tokens']+prior['hot/live-append']['tokens']
            key=('256' if case.startswith(('reset/','warmup/')) else '349000' if case=='capacity/349000' else
                 '65536' if case.startswith('pp64k/') or case=='stop/prefill' else '2048')
            return fixtures[key]['ids']
        parsed={}; gdn=0
        for arm in summary['arms']:
            label=arm['arm']; own=state or label!='reference'; path=native/label; checks=dict(arm['checks'])
            caps=(STATE if label!='forced-reject' else {'actual/base':64}) if state else (
                {'warmup/256':16,'pp64k/0':32,'pp64k/1':32} if mode=='performance' else {'capacity/349000':16})
            need({c:r['cap'] for c,r in arm['rows'].items()}==caps,'Case or budget differs')
            if own:
                proof=gate.numerical_policy.text_witness((path/'native.private.log').read_text(),expected=len(caps))
                need(proof==checks['modality_text_runtime_witness'] and dict(proof,text_requests=0)==checks.pop('numerical_resident_banks'), 'Text bank proof differs')
            else: need(not {'modality_text_runtime_witness','numerical_resident_banks'} & checks.keys(),'Unexpected e12 bank witness')
            parsed[label],n=raw.parse_arm(gate,path,dict(arm,checks=checks),ids,state,files);gdn+=n
        x={'requests':sum(map(len,parsed.values())),'full_gdn_witnesses':gdn,'receipt_sha256':sha(root/'receipt.private.json'),
           'terminal_sha256':sha(rp),'summary_sha256':sha(native/'summary.private.json')}
        if state:
            need(gdn==570 and all(r['offered']==r['accept']==0 for r in parsed['reference'].values()),'Own actual-T1/observer coverage differs')
            x['checks']=raw.check_state(gate,parsed,root,base,files)
        else:
            for case,old in parsed['reference'].items(): gate.numerical_policy.compare_work(old,parsed['candidate'][case],old['cap'])
            if mode=='capacity': x['actual']={label:{k:arm['capacity/349000'][k] for k in ('read_n','generated','reused','pp_ms','tg_ms')} for label,arm in parsed.items()}
            else:
                totals={label:sum(arm['pp64k/'+str(i)]['pp_ms'] for i in (0,1)) for label,arm in parsed.items()};ratio=totals['candidate']/totals['reference']
                need(ratio==row['decision']['ratio_candidate_over_selected'] and ratio<=1.05,'Prefill gate differs'); x.update(pooled_pp_ms=totals,ratio=ratio)
        verdicts[mode]=x
    return dict(status='PASS_IMMUTABLE_TEXT_NATIVE_FROM_RAW', hardware=verdicts,files_sha256=files,quality_qualified=False,production_qualified=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('campaign',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args()
    r=run(a.campaign.resolve())
    with a.out.open('x') as out: print(json.dumps(r,sort_keys=True,indent=2,allow_nan=False),file=out)
    print(r['status'],sha(a.out))
