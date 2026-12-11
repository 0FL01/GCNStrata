#!/usr/bin/env python3
"""Rebuild R16/041–045 from the actual SSE, native protocols and worker records; CPU only."""
import argparse
import json
import re
from pathlib import Path
import sys

import recompute_modality_vision as V
import recompute_w4a4_runtime as R
from recompute_immutable_text import STATE
from recompute_w4a4_runtime import load, need
from recompute_modality_vision import sha

PLAN = '93d669eb3315e9e234f899dd983d26ccf24f59ccbf03ff4228a46088b253fa4e'
QPLAN = 'de72d1b3ae731ae21916e0237a2b430cf9077f4b2b3f4707db4deb025aa26d38'
JOBS = {
    'fixed32': ('041-phase-router-fixed32','da605457f1af0f104dc783406e97f1d30d50a26fde46bf4b30c2e5f9adbd362d'),
    'state': ('042-phase-router-state','fc3003e13eca12201dff43d72f12ff74dda29aec4f62e1f757bdfb8ebc33bfac'),
    'performance': ('043-phase-router-64k','29a3e556d37f7491c9cdebad5a77cf52b144927df09b3f7917823481c621ec44'),
    'decode': ('044-phase-router-decode28','5af81931bff529a8e25cefa54ed9cee5f4e17f8fc7039e38cb54b2ab437b84c5'),
    'capacity': ('045-phase-router-350k','8891b26e805467d592806c9328e5d505231482c5195442c9e50b34f1addbe5e2')}


def banks(policy, log, implementation):
    # The policy stores per-layer tuples. JSON journals encode those as arrays.
    return json.loads(json.dumps(policy.bank_witness(log,implementation), allow_nan=False))


def process(G,q,profile,arm,label,state,owner,res,log):
    p=G.checked_profile(profile); args=list(p['args']); env=dict(p['env']); extra=[]
    forced=label=='forced-reject'
    if state:
        args=G.state_args(args,label);env.update(G.STATE_ENV,STRATA_STATE_HASH_GDN_FULL='1')
        if label=='reference':
            for k in G.MTP_ENV:env.pop(k,None)
            env=G.kernel_policy.state_reference_environment(env)
        elif forced:
            env=G.kernel_policy.forced_reject_environment(env);env.update(STRATA_DFLASH2_T='8',STRATA_DFLASH2_REPLAY='/forced-reject.bin')
            extra=[(str(arm.parent/'forced-reject.bin'),'/forced-reject.bin')]
    token=[x.split('=',1)[1] for x in res['cmd'] if x.startswith('qwen4.qualification.owner=')]
    need(len(token)==1 and re.fullmatch('[a-f0-9]{32}',token[0]),'Missing per-process ownership')
    cmd=G.command(owner,token[0],q['image'],p['binary'],args,env,q['mounts'],extra)
    need(res==dict(source=p['source_commit'],elf_sha256=p['elf_sha256'],config_sha256=p['config_sha256'],args=args,env=env,cmd=cmd,
        diagnostic_policy_overrides=state,proposal_replay_bypasses_drafter_ask=forced,
        width_cost_policy_bypassed_for_forced_replay=forced and p['env'].get('STRATA_DFLASH2_COST_BY_WIDTH')=='1'), 'Resolved native command differs')
    infos=[G.q.fields(x) for x in log.splitlines() if x.startswith('INFO ')]
    need(infos and all(x['spec']==str(2 if state and label=='reference' else p['spec']) for x in infos),'Actual native spec differs')


def run(c, only=None):
    inventory={}; results={}; owner=None; banks_ref=None
    def pin(path, expected=None):
        path=Path(path); key=str(path); value=inventory.get(key) or sha(path)
        need(expected is None or value==expected,'Evidence changed: '+key); inventory[key]=value
        return path
    target=load(pin(c/'target-sha256.private.json','f1bbeb4ca4a35ada5968f7cbf62346646337e1bf1ef9dfd4d1368fe96689c23a'))
    def terminal(name,digest):
        jp=pin(c/'jobs'/(name+'.json'),digest); job=load(jp); t=load(pin(jp.with_suffix('.result.json')));started=load(pin(jp.with_suffix('.started.json')))
        need(t['job']==started['job']==name and t['job_sha256']==started['job_sha256']==digest and
             t['resources']==started['resources'] and started['argv']==job['argv'] and t['start_ns']==started['start_ns']<t['end_ns'] and
             t['returncode']==0 and t['timed_out'] is False and t['cleanup_error'] is None and t['stop_reason'] is None,'Dirty/incomplete worker: '+name)
        return jp,job
    target_job='ac341d5026724e36beb7980cc08131f03f7a102be6f1d7b66fb99d7348c7060a';terminal('001-target-pin',target_job)
    for module in (V,R,sys.modules[__name__],sys.modules['recompute_immutable_text']):pin(Path(module.__file__).resolve())
    for mode,(name,expected) in JOBS.items():
        if only and mode!=only: continue
        root=c/name; jp,job=terminal(name,expected);args=job['argv']
        need(args[args.index('--plan-sha256')+1]==PLAN and args[args.index('--mode')+1]==mode,'Foreign job inputs')
        for dep in job['depends_on']:terminal(dep,sha(c/'jobs'/(dep+'.json')))
        pp=pin(args[args.index('--plan')+1],PLAN);p=load(pp)
        for pins in (job['pins'],p['pins']):
            for path,h in pins.items():pin(path,h)
        q=load(pin(p['native_plan'],QPLAN)); need(p['native_plan_sha256']==QPLAN and q['candidate']==p['candidate'] and
            q['reference']==p['reference'] and p['campaign']==str(c),'Foreign native input')
        source=Path(p['candidate']['binary']).parents[1]/'source/bench';sys.path[:0]=[str(source/'qwen4_decode'),str(source/'qwen4_frontier')]
        import qualify_spec as G
        N=G.numerical_policy; receipt=root/'receipt.private.json'; r=load(pin(receipt)); ident={k:q['candidate'][k] for k in ('source_commit','elf_sha256','config_sha256')}
        need(r['identity']==q['candidate'] and r['plan_sha256']==PLAN and r['campaign_job_sha256']==expected and r['mode']==mode and
             r['status']=='PASS_'+mode.upper() and r['kfd_after']['status']=='OWN_DEVICES_EMPTY' and not r['production_qualified'], 'Worker verdict or identity differs')
        need(r['owner']==target['lease_name'] and r['target']==target and r['target_job_sha256']==target_job and
             set(r['raw_files_sha256'])=={str(f) for f in root.rglob('*') if f.is_file() and f!=receipt},'Foreign lease or incomplete raw file inventory')
        for path,h in r['raw_files_sha256'].items(): pin(path,h)
        if owner is None: owner=r['owner']
        need(owner==r['owner'],'Owner changed')
        result={'receipt_sha256':sha(receipt),'terminal_sha256':sha(jp.with_suffix('.result.json'))}; results[mode]=result
        if mode=='fixed32':
            v=Path(p['fixed32_root']);probe=V.module('fixed_probe',v/'vision_observed_probe.py');protocol=probe.load_protocol(v); wires=[]; observations={}
            need([a['arm'] for a in r['arms']]==['e12','phase-router'],'Incomplete pair')
            for a in r['arms']:
                arm=a['arm']; d=root/arm; witness=load(d/'binding-before.private.json'); need(a['owned_cleanup'] and witness==load(d/'binding-after.private.json') and all(witness[k]==a['identity'][k] for k in ('elf_sha256','config_sha256')), 'Fixed32 changed process')
                wire,o,verdict,status,response=V.raw_observation(d,v,a,probe,protocol); wires.append(wire)
                need(status=='PASS' and verdict['request_wire_sha256']=='f37edd2df2baac300e0e79f954470e3490853bcbd9312312e3ddf7cec70015c7','Fixed32 predicate or wire differs');observations[arm]={k:o[k] for k in ('fresh_tokens','engine_generated','http_s','prefill_ms','decode_ms')}
                if arm=='e12':need(not re.search(r'^(?:QWEN4_(?:PHASE_ROUTER|ROUTER)_(?:PROFILE|ACTIVE)|AFFINE_GU_BANKS_COMPLETE) ',(d/'native.private.log').read_text(),re.M),'Non-original fixed32 control')
                if arm=='phase-router':
                    log=(d/'native.private.log').read_text();need(a['banks']==banks(N,log,N.PHASE_ROUTER_IMPL) and a['execution']==N.runtime_witness(log,N.PHASE_ROUTER_IMPL),'Active router/Phase differs');banks_ref=a['banks']['experts']
            need(wires[0]==wires[1],'Different fixed32 requests');result['observations']=observations;continue
        state=mode=='state'; n=root/'native';summary=load(n/'summary.private.json'); need(summary['identity']['plan']==q and summary['identity']['mode']==mode and summary['status']==r['native_summary_status'],'Wrong native summary')
        R.observer_descriptor(G,summary['identity'],state); fixtures=load(q['fixtures']['path']);corpus=load(q['corpus']['path']);base,other=[G.p.corpus_rows(corpus,64,[q[k+'_index']])[0]['ids'] for k in ('base','other')]
        dataset={r['case']:r for r in G.p.corpus_rows(corpus,0,[])} if mode=='decode' else {}
        def ids(case,prior):
            if mode=='decode':return dataset[case]['ids']
            if case=='actual/base':return base
            if case=='hot/detour':return other
            if case=='hot/live-append':return base+prior['actual/base']['tokens']
            if case=='hot/remount':return base+prior['actual/base']['tokens']+prior['hot/live-append']['tokens']
            key=('256' if case.startswith(('reset/','warmup/')) else '349000' if case=='capacity/349000' else '65536' if case.startswith('pp64k/') or case=='stop/prefill' else '2048');return fixtures[key]['ids']
        parsed={};total_gdn=0
        need([a['arm'] for a in summary['arms']]==['reference','candidate']+(['forced-reject'] if state else []),'Wrong native arms')
        for a in summary['arms']:
            label=a['arm']; own=state or label!='reference'; arm=n/label;checks=dict(a['checks']);log=(arm/'native.private.log').read_text()
            profile=q['candidate' if own else 'reference']; res=load(arm/'resolved.private.json'); need(res['source']==profile['source_commit'] and all(res[k]==profile[k] for k in ('elf_sha256','config_sha256')), 'Different native process')
            process(G,q,profile,arm,label,state,owner,res,log)
            if not state:need(checks.get('micro4_owners')==[d for d in range(4) if f'strata micro-pipeline: GPU{d} layers{10*d}..{10*d+10}, up to4 groups/window' in log]==list(range(4)),'Incomplete MICRO4 owner set')
            if not own:need(not re.search(r'^QWEN4_(?:PHASE_ROUTER|ROUTER)_(?:PROFILE|ACTIVE) ',log,re.M),'Router active in plain Phase control')
            b=banks(N,log,N.PHASE_ROUTER_IMPL if own else 'w4a4-phase');need(b==checks.pop('numerical_resident_banks'),'Raw startup bank mismatch');eb=b['experts'] if own else b
            if banks_ref is None:banks_ref=eb
            need(eb==banks_ref,'Phase weights changed')
            if own:need(N.runtime_witness(log,N.PHASE_ROUTER_IMPL)==checks['numerical_runtime_witness'],'Raw execution witness mismatch')
            caps=(STATE if label!='forced-reject' else {'actual/base':64}) if state else ({'warmup/256':16,'pp64k/0':32,'pp64k/1':32} if mode=='performance' else {k:r['effective_cap'] for k,r in dataset.items()} if mode=='decode' else {'capacity/349000':16})
            need({c:v['cap'] for c,v in a['rows'].items()}==caps,'Unmatched native cases or budgets')
            order=list(caps) if not state or label=='forced-reject' else ['actual/base','hot/live-append','hot/detour','hot/remount','reset/control','stop/decode-control','stop/decode','reset/after-decode','stop/prefill','reset/after-prefill']
            need([x['case'] for x in map(json.loads,(arm/'requests.private.jsonl').read_text().splitlines())]==order,'Request order changed')
            rows,count=R.parse_arm(G,arm,dict(a,checks=checks),ids,state,inventory);parsed[label]=rows;total_gdn+=count
        result.update(requests=sum(map(len,parsed.values())),full_gdn_witnesses=total_gdn)
        if state:
            for label in ('reference','candidate'):
                stop=parsed[label]['stop/decode']['tokens'];control=parsed[label]['stop/decode-control']['tokens'];n=min(len(stop),len(control));need(n>0 and stop[:n]==control[:n],'STOP differs from own clean prefix')
            need(total_gdn==570 and all(row['offered']==row['accept']==0 for row in parsed['reference'].values()),'Incomplete own actual T1 state');result['checks']=R.check_state(G,parsed,root,base,inventory)
        else:
            for case,row in parsed['reference'].items():N.compare_work(row,parsed['candidate'][case],row['cap'])
            arms=[dict(arm=k,rows=v) for k,v in parsed.items()]
            if mode=='capacity':
                result['actual']={k:{field:v['capacity/349000'][field] for field in ('generated','pp_ms','tg_ms','read_n','reused')} for k,v in parsed.items()};need(all(x['generated']==16 and x['read_n']==349000 for x in result['actual'].values()),'Capacity fill missing')
            else:
                key='phase_router_'+('prefill' if mode=='performance' else 'decode')+'_screen';screen=getattr(N,key)(arms);need(screen==r[key],'Rebuilt cost differs');result['screen']=screen
                if mode=='performance':
                    need(screen['within_bound'] is True,'Clean 64K Phase cost exceeded')
                    ref=c/'033-immutable-text-64k/native/reference/requests.private.jsonl'; refsha=load(pin(c/'033-immutable-text-64k/receipt.private.json','66fd8c2a783f72c4a6b698799c4326cb2c6f828f221e02108c888fd9febce9ee'))['raw_files_sha256'][str(ref)];refrows={x['case']:x for x in map(json.loads,pin(ref,refsha).read_text().splitlines())}
                    for case,row in refrows.items():N.compare_work(row,parsed['candidate'][case],row['cap'])
                    result['vs_e12_033']=screen['phase_router_pp_ms']/sum(refrows['pp64k/'+str(i)]['pp_ms'] for i in range(2))
    return dict(schema='qwen4.phase-router-native-reparse.v1',status='PASS_ONE_RAW_GATE' if only else 'PASS_ALL_RAW_GATES',hardware=results,identity=ident,plan_sha256=PLAN,files_sha256=inventory,live_qualified=False,production_qualified=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('campaign',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--only',choices=JOBS);a=ap.parse_args();r=run(a.campaign.resolve(),a.only)
    with a.out.open('x') as out: print(json.dumps(r,sort_keys=True,indent=2,allow_nan=False),file=out)
    print(r['status'],sha(a.out))
