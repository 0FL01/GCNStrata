#!/usr/bin/env python3
"""Original / diagnostic OFF / diagnostic ON, exact target and bounded observer cost."""
import argparse,json,os,time,uuid
from pathlib import Path
import campaign_resources
import micro_trace
import qualify_spec as s
q,p,c=s.q,s.p,s.c

def load(path,digest,label):
    return json.loads(Path(p.pinned(path,digest,label)).read_text())

def admit(a):
    plan=load(a.plan,a.plan_sha256,'Observer plan')
    q.need(plan['schema']=='qwen4.micro-compute-qualification.v1','Observer schema')
    mp=Path(plan['tools_manifest']);manifest=load(mp,plan['tools_manifest_sha256'],'Observer tools')
    for relative,digest in manifest['files'].items():
        rel=Path(relative);q.need(not rel.is_absolute() and '..' not in rel.parts,'Relative tools')
        p.pinned(mp.parent/rel,digest,'Observer tool '+relative)
    q.need(manifest['files'].get(Path(__file__).resolve().relative_to(mp.parent).as_posix())==q.sha(__file__),'Driver closure')
    original=load(plan['base_qualification'],plan['base_qualification_sha256'],'Original micro qualification')
    profiles={k:s.checked_profile(original[k]) for k in ('reference','candidate')}
    configs={k:json.loads(Path(v['config']).read_text()) for k,v in profiles.items()}
    s.kernel_policy.native_transition(original,profiles,configs)
    q.need(original['kernel_transition']=={'kind':'qwen4-dflash2-micro-pipeline4-kernel-v1',
        'environment_delta':{'STRATA_Q4_MICROPIPE':'4'}},'Micro cap4 qualification required')
    profile=profiles['candidate']
    q.need(profile['source_commit']=='e12e899feb9d40353267c149f2876946aa184e56' and
           profile['elf_sha256']=='ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2','Exact original e12')
    for item in s.policy.artifact_closure(original['policy']):p.pinned(item['path'],item['sha256'],'DFlash artifact')
    engine=plan['diagnostic'];p.pinned(engine['binary'],engine['elf_sha256'],'Diagnostic runtime')
    build=load(engine['build_receipt'],engine['build_receipt_sha256'],'Diagnostic build')
    q.need(build['status']=='COHERENT_DEPENDENCY_REBUILD_PASS' and build['source_commit']==engine['source_commit'] and
           build['elf_sha256']==engine['elf_sha256'] and build['previous_elf_sha256']==profile['elf_sha256'],'Build/ELF ancestry')
    q.need(set(build['objects_changed'])=={'CMakeFiles/strata_engine.dir/src/core/verify.cpp.o',
                                         'CMakeFiles/strata_kernels.dir/src/kernels/cuda/native_mmvq.cu.o'},'Changed objects')
    q.need(set(build['object_before'])==set(build['object_after']) and len(build['object_after'])==146,'Object closure')
    actual_changed={k for k in build['object_before'] if build['object_before'][k]!=build['object_after'][k]}
    q.need(actual_changed==set(build['objects_changed']),'Declared changed objects disagree with actual hashes')
    corpus=load(original['corpus']['path'],original['corpus']['sha256'],'Actual corpus')
    c.validate_corpus(corpus,original['corpus']['render_config_sha256'])
    q.need(plan['corpus_index']==23 and plan['cap']==128,'Bounded T8-heavy actual workload')
    selected=p.corpus_rows(corpus,plan['cap'],[plan['corpus_index']])[0]
    hp=Path(p.pinned(plan['historical'],plan['historical_sha256'],'Historical requests'))
    target={r['corpus_index']:r for r in map(json.loads,hp.read_text().splitlines())}[plan['corpus_index']]
    q.need(q.ids_sha(selected['ids'])==target['input_sha256'] and len(target['tokens'])>=plan['cap'],'Historical input/output closure')
    q.need(plan['off_over_original_limit']==1.15 and plan['on_over_off_limit']==1.20,'Diagnostic perturbation limits')
    return plan,original,profile,selected,target

def run(a):
    q.clean_environment(os.environ)
    plan,original,profile,selected,target=admit(a)
    if a.check_only:
        print(json.dumps({'status':'CPU_ADMISSION_PASS','gpu_execution':False,'corpus_index':23,'arms':3}));return
    base=Path(a.lease_plan).resolve().parent
    lease=campaign_resources.validate_lease(base,a.lease_plan,a.lease_plan_sha256)
    s.inherited_locks(original['locks'])
    q.need(os.environ.get('ROCR_VISIBLE_DEVICES')=='0,1,2,3','All-four exclusive mask')
    q.need(not list(Path('/sys/class/kfd/kfd/proc').iterdir()),'Exclusive empty KFD admission')
    out=Path(a.out).absolute();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    summary={'schema':'qwen4.micro-compute-qualification-result.v1','status':'RUNNING',
             'lease':lease,'plan_sha256':a.plan_sha256,'driver_sha256':q.sha(__file__),
             'clean_speed_claim':False,'arms':{}}
    reference={}
    try:
        for arm in ('original','diagnostic_off','diagnostic_on'):
            binary=profile['binary'] if arm=='original' else plan['diagnostic']['binary']
            elf=profile['elf_sha256'] if arm=='original' else plan['diagnostic']['elf_sha256']
            p.pinned(binary,elf,'Runtime before arm')
            args=s.state_args(profile['args'],'candidate')
            env=dict(profile['env']);env.update(s.STATE_ENV)
            env.update(STRATA_STATE_HASH_GDN_FULL='1',STRATA_DFLASH2_T='8',
                       STRATA_Q4_MICRO_TRACE='1' if arm=='diagnostic_on' else '0')
            q.need(env.get('STRATA_Q4_MICROPIPE')=='4','Micro cap4 retained')
            armout=out/arm;armout.mkdir(mode=0o700)
            name,owner=os.environ['QWEN4_LAB_NAME'],uuid.uuid4().hex
            cmd=s.command(name,owner,original['image'],binary,args,env,original['mounts'],[])
            q.dump(armout/'resolved.private.json',{'binary':binary,'elf_sha256':elf,'args':args,'env':env,'cmd':cmd})
            native,complete,rows,checks=None,False,{},{}
            try:
                native=s.FullGdnNative(cmd,name,owner,armout/'native.private.log',300)
                native.ready(180);q.need(native.info.get('spec')=='8','Capacity8')
                for case,ckpt in (('actual/cold',1),('reset/warm-graphs',0)):
                    row=native.request(selected['ids'],plan['cap'],ckpt,None,case,True,180)
                    q.need(row['reused']==0 and row['tokens']==target['tokens'][:128] and row['finish']=='length','Exact historical cold target')
                    q.need(len(row['states'])==4 and len(row['full_gdn_state']['layers'])==30,'All-owner/all30 witness')
                    width_lines=[line for line in row['diagnostics']['raw'] if line.startswith('strata dflash2: widths ')]
                    q.need(len(width_lines)==1,'Executed width counter frame')
                    counts=list(map(int,width_lines[0].split(' noninitial_counts ')[1].split(' noninitial_mean_ms ')[0].split()))
                    q.need(len(counts)==8 and counts[7]>=3,'First request must reach the third executed T8 window')
                    if arm=='original':reference[case]=row
                    else:
                        checks[case]=s.compare_target(reference[case],row)
                        q.need(checks[case]['full_gdn_state_equal'] and
                               (row['accept'],row['offered'])==(reference[case]['accept'],reference[case]['offered']),'Exact state/acceptance')
                    rows[case]=row
                    with (armout/'requests.private.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                complete=True
            finally:
                q.dump(armout/'result.private.json',{'complete':complete,'rows':rows,'checks':checks})
                if native:native.close(complete)
            p.pinned(binary,elf,'Runtime after arm');p.pinned(profile['config'],profile['config_sha256'],'Config after arm')
            log=armout/'native.private.log'
            if arm=='diagnostic_on':
                timeline=micro_trace.analyze(micro_trace.parse(log.read_text()))
                timeline['input_sha256']=q.sha(log);q.dump(armout/'timeline.private.json',timeline)
                summary['timeline']={'sha256':q.sha(armout/'timeline.private.json'),
                    'four_gpu_overlap_proven':timeline['four_gpu_overlap_proven'],
                    'overlap_ms':timeline['conservative_compute_overlap_ms_at_least']}
            else:q.need('Q4TRACE ' not in log.read_text(),'OFF arm emitted observer records')
            summary['arms'][arm]={'elf_sha256':elf,'result_sha256':q.sha(armout/'result.private.json'),
                'native_log_sha256':q.sha(log),'checks':checks,'tg_ms':{case:row['tg_ms'] for case,row in rows.items()}}
        warm=lambda arm:summary['arms'][arm]['tg_ms']['reset/warm-graphs']
        cold=lambda arm:summary['arms'][arm]['tg_ms']['actual/cold']
        ratio_off=warm('diagnostic_off')/warm('original')
        ratio_warm=warm('diagnostic_on')/warm('diagnostic_off')
        ratio_traced=cold('diagnostic_on')/cold('diagnostic_off')
        summary['perturbation']={'warm_off_over_original_codegen':ratio_off,
            'warm_on_over_off_markers_without_focused_recording':ratio_warm,
            'cold_on_over_off_including_focused_recording':ratio_traced,
            'recording_request':'actual/cold','recording_cost_scope':'cold first request including graph capture/calibration and focused samples',
            'single_matched_trials':True,'warm_second_request_has_no_focused_recording':True}
        q.need(ratio_off<=plan['off_over_original_limit'] and
               max(ratio_warm,ratio_traced)<=plan['on_over_off_limit'],'Observer timing perturbation exceeded admitted limits')
        p.pinned(a.plan,a.plan_sha256,'Plan after gate');p.pinned(plan['tools_manifest'],plan['tools_manifest_sha256'],'Tools manifest after gate')
        q.need(campaign_resources.validate_lease(base,a.lease_plan,a.lease_plan_sha256)==lease,'Lease changed')
        summary['status']='PASS_MICRO_TRACE_TARGET_CLOCK_CONTROLS'
    except BaseException as e:summary.update(status='FAIL',error=str(e));raise
    finally:
        until=time.monotonic()+45
        while list(Path('/sys/class/kfd/kfd/proc').iterdir()) and time.monotonic()<until:time.sleep(.1)
        summary['kfd_after']='EMPTY' if not list(Path('/sys/class/kfd/kfd/proc').iterdir()) else 'HOLDERS_REMAIN'
        q.dump(out/'summary.private.json',summary)
    q.need(summary['kfd_after']=='EMPTY','KFD did not drain')
    print(json.dumps({'status':summary['status'],'summary_sha256':q.sha(out/'summary.private.json'),
                      'perturbation':summary['perturbation'],'timeline':summary['timeline']}),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for key in ('plan','plan-sha256','lease-plan','lease-plan-sha256','out'):a.add_argument('--'+key,required=True)
    a.add_argument('--check-only',action='store_true');run(a.parse_args())
