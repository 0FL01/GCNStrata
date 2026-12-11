#!/usr/bin/env python3
"""Clean fixed-input full28 numerical execution; task quality is a later gate."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def load(path): return json.loads(Path(path).read_text())
def need(condition, message):
    if not condition: raise RuntimeError(message)
def write(path, value):
    with Path(path).open('x') as f: json.dump(value,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

def compare_rows(reference,candidate,sources,compare_work):
    need(len(reference)==len(candidate)==len(sources)==28,'Full28 request inventory differs')
    need([r['corpus_index'] for r in reference]==[r['corpus_index'] for r in candidate]==list(range(28)),
         'Full28 request order differs')
    checks=[]
    for left,right,source in zip(reference,candidate,sources):
        need(left['request_sha256']==right['request_sha256']==source['request_sha256'],
             'Frozen request identity differs')
        need(left['frozen_generated_cap']==right['frozen_generated_cap']==source['effective_cap'],
             'Frozen observed generation budget differs')
        checks.append(compare_work(left,right,source['effective_cap']))
    return checks

def run(a):
    need(sha(a.plan)==a.plan_sha256,'Full28 plan changed')
    plan=load(a.plan)
    need(plan['schema']=='qwen4.affine-clean-full28.v1' and sha(__file__)==plan['driver_sha256'],
         'Full28 plan schema/driver differs')
    for path,digest in plan['pins'].items():need(sha(path)==digest,'Full28 pinned input changed: '+path)
    sys.path.insert(0,str(Path(plan['tools'])/'bench/qwen4_decode'))
    import qualify_spec as gate
    c,p,q=gate.c,gate.p,gate.q
    q.clean_environment(os.environ)
    need('STRATA_SPEC_DEPTH' not in os.environ,'Ambient observer not admitted')
    qualified=load(plan['qualification'])
    need(sha(plan['qualification'])==plan['qualification_sha256'],'Numerical qualification changed')
    profiles={k:gate.checked_profile(qualified[k]) for k in ('reference','candidate')}
    configs={k:load(profiles[k]['config']) for k in profiles}
    gate.numerical_policy.native_transition(qualified,profiles,configs)
    need(qualified['image']==q.IMAGE and profiles['reference']['source_commit']==plan['selected_source'] and
         profiles['reference']['elf_sha256']==plan['selected_elf_sha256'],'Selected comparator identity differs')
    need(all(r['env'].get('STRATA_Q4_MICROPIPE')=='4' for r in profiles.values()),'Selected MICRO4 control required')
    for artifact in gate.policy.artifact_closure(qualified['policy']):p.pinned(artifact['path'],artifact['sha256'],'DFlash dependency')
    corpus=load(p.pinned(qualified['corpus']['path'],qualified['corpus']['sha256'],'Corpus'))
    c.validate_corpus(corpus,qualified['corpus']['render_config_sha256'])
    sources=p.corpus_rows(corpus,0,[])
    need(len(sources)==28 and [r['corpus_index'] for r in sources]==list(range(28)) and
         sum(r['effective_cap'] for r in sources)==12993,'Full frozen28 observed budgets required')
    mounts=[str(Path(x).resolve(strict=True)) for x in qualified['mounts']]
    need(all(Path(x).is_dir() for x in mounts),'Explicit model mounts required')
    short=load(p.pinned(plan['short_receipt'],plan['short_receipt_sha256'],'Own target short gate'))
    need(short['status']=='PASS_SHORT_OWN_TARGET_AND_BANKS' and short['plan_sha256']==plan['short_plan_sha256'] and
         short['kfd_after']=='EMPTY' and len(short['arms'])==3,'Short own target prerequisite incomplete')
    short_arms={x['arm']:x['result'] for x in short['arms']}
    need(set(short_arms)=={'off-t1','on-t1','on-spec'} and all(x['complete'] for x in short_arms.values()),
         'Own target arms incomplete')
    own=short_arms['on-spec']['own_target_comparison']
    need(all(own[k] for k in ('output_ids_equal','committed_state_equal','full_gdn_state_equal')) and
         short_arms['on-spec']['row']['offered']>0,'Own target state/spec prerequisite missing')
    if a.check_only:
        print(json.dumps({'status':'CPU_FULL28_ADMISSION_PASS','requests':28,'frozen_observed_budget':12993,
              'plan_sha256':a.plan_sha256,'gpu_execution':False},sort_keys=True));return
    campaign=Path(plan['campaign'])
    resources=module('affine_full28_campaign_resources',campaign/'campaign_resources.py')
    owner=resources.validate_lease(campaign,campaign/'lease-plan.private.json',plan['lease_plan_sha256'])
    need(sha(campaign/'binding.private.json')==plan['binding_sha256'],'Selected owner binding changed')
    registry=resources.read_registry(campaign)
    need(os.environ.get('ROCR_VISIBLE_DEVICES')=='0,1,2,3' and len(registry['jobs'])==1 and
         registry['jobs'][0]['resources']['gpus']==[0,1,2,3] and registry['jobs'][0]['resources']['exclusive'] and
         resources.is_descendant(os.getpid(),registry['jobs'][0]['pid'],registry['jobs'][0]['start_ticks']),
         'Exclusive owned whole-model reservation required')
    gate.inherited_locks(qualified['locks'])
    need(not list(Path('/sys/class/kfd/kfd/proc').iterdir()),'Unexpected initial GPU owner')
    name=os.environ.get('QWEN4_LAB_NAME','');need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+',name),'Current lease required')
    out=campaign/a.name;need(out.parent==campaign and re.fullmatch(r'[A-Za-z0-9_.-]+',a.name),'Output path contract')
    out.mkdir(mode=0o700)
    summary={'schema':'qwen4.affine-clean-full28-result.v1','status':'RUNNING','plan_sha256':a.plan_sha256,
             'short_receipt_sha256':plan['short_receipt_sha256'],'owner':owner,'arms':[],
             'fixed_inputs_and_budgets':True,'budgets_are_frozen_observed_counts':True,
             'quality_qualified':False,'ttcr_measured':False,'http_replay':False,'production_selected':False,
             'state_or_long_context_qualified':False,'numerical_outputs_may_differ':True}
    observed={}
    try:
        for label in ('reference','candidate'):
            need(not list(Path('/sys/class/kfd/kfd/proc').iterdir()),'Previous arm did not drain')
            profile=profiles[label];args=list(profile['args']);env=dict(profile['env'])
            need(not any(k in env for k in gate.STATE_ENV) and 'STRATA_STATE_HASH_GDN_FULL' not in env,
                 'Clean arm contains state observer')
            need(env.get(gate.numerical_policy.CONTROL)==(plan['dot'] if label=='candidate' else None),
                 'Numerical target configuration differs')
            armout=out/label;armout.mkdir(mode=0o700);process_owner=uuid.uuid4().hex
            command=gate.command(name,process_owner,qualified['image'],profile['binary'],args,env,mounts,[])
            write(armout/'resolved.private.json',{'profile':profile,'command':command,'clean':True})
            native=None;complete=False;result={'complete':False,'banks':None,'requests':0};rows=[]
            started=time.monotonic()
            try:
                native=q.Native(command,name,process_owner,armout/'native.private.log',plan['arm_timeout'])
                startup_deadline=min(native.end,time.monotonic()+plan['startup_timeout'])
                native.ready(plan['startup_timeout'])
                need(native.info.get('spec')=='8','Clean adaptive verifier capacity differs')
                if label=='candidate':result['banks']=gate.numerical_bank_startup(native,armout/'native.private.log',plan['dot'],startup_deadline)
                result['startup_seconds']=time.monotonic()-started;write(armout/'info.private.json',native.info)
                with (armout/'requests.private.jsonl').open('x',buffering=1) as stream:
                    for source in sources:
                        begin=time.monotonic_ns();cap=source['effective_cap']
                        native.send(q.native_request_line(source['ids'],cap,0,None))
                        until=min(native.end,time.monotonic()+plan['request_timeout'])
                        row=p.receive_profile(lambda:native.take(until),native.send,source,cap,'clean',4,begin)
                        rows.append(row);stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
                        need(row['reused']==0 and row['read_n']==row['prompt']==len(source['ids']),
                             'Clean request did not execute all fixed input tokens')
                        if label=='candidate':gate.numerical_policy.compare_work(observed['reference'][source['corpus_index']],row,cap)
                        print(json.dumps({'arm':label,'index':source['corpus_index'],'generated':row['generated'],
                              'pp_ms':row['pp_ms'],'tg_ms':row['tg_ms']},sort_keys=True),flush=True)
                complete=True;result['complete']=True
            finally:
                try:
                    if native is not None:native.close(complete)
                finally:
                    result.update(requests=len(rows),metrics=p.summarize(rows),wall_seconds=time.monotonic()-started)
                    write(armout/'result.private.json',result)
            log=(armout/'native.private.log').read_text()
            need(all(f'strata micro-pipeline: GPU{gpu} layers{gpu*10}..{gpu*10+10}, up to4 groups/window' in log
                     for gpu in range(4)),'MICRO4 activation missing')
            need(sha(profile['binary'])==profile['elf_sha256'] and sha(profile['config'])==profile['config_sha256'],
                 'Runtime/config changed during arm')
            observed[label]=rows
            summary['arms'].append({'arm':label,**result,'files':{f:sha(armout/f) for f in
                ('resolved.private.json','info.private.json','requests.private.jsonl','native.private.log','result.private.json')}})
        checks=compare_rows(observed['reference'],observed['candidate'],sources,gate.numerical_policy.compare_work)
        write(out/'request-comparisons.private.json',checks)
        left,right=[a['metrics'] for a in summary['arms']]
        summary['comparison']={'requests':28,'input_and_prefill_work_equal':True,
            'output_ids_equal_requests_diagnostic':sum(x['output_ids_equal_diagnostic'] for x in checks),
            'finish_equal_requests_diagnostic':sum(x['finish_equal_diagnostic'] for x in checks),
            'generated_work_equal_requests':sum(x['generated_work_equal_diagnostic'] for x in checks),
            'pooled_tg_ratio_descriptive':right['pooled_tg_tps']/left['pooled_tg_tps'],
            'pp_latency_ratio':right['pp_ms']/left['pp_ms'],
            'pp_plus_tg_latency_ratio_descriptive':(right['pp_ms']+right['tg_ms'])/(left['pp_ms']+left['tg_ms']),
            'task_quality_claim':False,'numerical_old_target_equality_required':False}
        summary['status']='PASS_FIXED_INPUT_NATIVE_FULL28_NUMERICAL_DIAGNOSTIC'
    except BaseException as exc:
        summary.update(status='FAIL',error=repr(exc));raise
    finally:
        summary['finished_ns']=time.time_ns();until=time.monotonic()+10
        while list(Path('/sys/class/kfd/kfd/proc').iterdir()) and time.monotonic()<until:time.sleep(.1)
        summary['kfd_after']='EMPTY' if not list(Path('/sys/class/kfd/kfd/proc').iterdir()) else 'HOLDERS_REMAIN'
        try:
            need(summary['kfd_after']=='EMPTY','Full28 left GPU holders')
            need(resources.validate_lease(campaign,campaign/'lease-plan.private.json',plan['lease_plan_sha256'])==owner,'Owner changed')
        except Exception as exc:summary.update(status='FAIL',closure_error=repr(exc))
        write(out/'receipt.private.json',summary)
    need(summary['status']=='PASS_FIXED_INPUT_NATIVE_FULL28_NUMERICAL_DIAGNOSTIC','Full28 closure failed')
    print(json.dumps({'status':summary['status'],'out':str(out)},sort_keys=True),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('plan','plan-sha256','name'):parser.add_argument('--'+key,required=True)
    parser.add_argument('--check-only',action='store_true');os.umask(0o077);run(parser.parse_args())
