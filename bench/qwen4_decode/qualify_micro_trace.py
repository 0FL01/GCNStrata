#!/usr/bin/env python3
"""Original / diagnostic OFF / diagnostic ON, exact target and bounded observer cost."""
import argparse,json,os,re,time,uuid
from pathlib import Path
import campaign_resources
import micro_trace
import qualify_spec as s
q,p,c=s.q,s.p,s.c

def receive_observed(take, send, ids, cap, case, state_mode, stop=None, started=None):
    """One actual native request, with both observers on the same ordered lines.

    FullGdnNative does not attach profile diagnostics. Keep q.receive's actual
    DONE+stderr boundary and the existing full-GDN observer, adding the existing
    clean diagnostic collector here instead of assuming a different row schema.
    """
    q.need(state_mode, 'Micro trace requires full canonical state')
    state=s.full_gdn_state.Observer()
    diagnostics=p.Diagnostics()
    def observed_take():
        item=take()
        state.feed(item[1])
        diagnostics.observe(item[1])
        return item
    row=state.finish(q.receive(observed_take,send,ids,cap,case,state_mode,stop,started))
    row['diagnostics']=diagnostics.finish(row,'clean',4)
    return row

class ObservedNative(q.Native):
    def request(self,ids,cap,ckpt,pipe,case,state_mode,timeout=240,stop=None):
        started=q.time.monotonic_ns()
        self.send(q.native_request_line(ids,cap,ckpt,pipe))
        until=q.time.monotonic()+timeout
        return receive_observed(lambda:self.take(until),self.send,ids,cap,case,
                                state_mode,stop,started)

def executed_widths(row):
    prefix='strata dflash2: widths '
    lines=[line for line in row['diagnostics']['raw'] if line.startswith(prefix)]
    q.need(len(lines)==1,'Executed width counter frame')
    match=re.fullmatch(r'strata dflash2: widths cost_mode=(affine|width) '
        r'noninitial_counts (\d+(?: \d+){7}) noninitial_mean_ms '
        r'([0-9.]+(?: [0-9.]+){7}) cost_samples (\d+(?: \d+){7})',lines[0])
    q.need(match is not None,'Malformed executed-width counter frame')
    counts=list(map(int,match[2].split()))
    means=list(map(p.finite,match[3].split()))
    q.need(all(count or mean==0 for count,mean in zip(counts,means)),
           'Width with no execution reported nonzero mean')
    q.need(counts[7]>=3,'Both requests must execute at least three T8 windows')
    return counts

def load(path,digest,label):
    return json.loads(Path(p.pinned(path,digest,label)).read_text())

def matched_target(spec, selected, historical):
    witness=load(spec['summary'],spec['summary_sha256'],'041 discriminator summary')
    q.need(witness['schema']=='qwen4.micro-target-discriminator-result.v1' and
           witness['status']=='COMPLETE_TARGET_DISCRIMINATOR' and
           witness['checkpoint']==1 and witness['fresh_process_per_arm'] and
           not witness['quality_gate_pass'],'Explicit bounded041 contract')
    rows={name:load(spec[name],spec[name+'_sha256'],'041 '+name)
          for name in ('selected64_t1','e12_t1')}
    for name,row in rows.items():
        arm=witness['arms'][name]
        q.need(spec[name+'_sha256']==arm['row_sha256'],'041 row/summary binding')
        q.need(row['input_sha256']==q.ids_sha(selected['ids']) and
               row['generated']==128 and row['reused']==0 and row['read_n']==3751 and
               row['finish']=='length' and row['accept']==row['offered']==0,'Fresh actualT1 work')
        q.need([int(x[0]) for x in row['progress']]==[768,1536,2304,3072,3747,3750],
               '041 prefill geometry')
    q.need(witness['arms']['selected64_t1']['source_commit']=='64fd1568a70aad4d1dc1c1f59babbb9eec2f2843' and
           witness['arms']['selected64_t1']['elf_sha256']=='a87abb1daae7b2a4fca51114566e5bf56ad2d0fe2a530583e8ceba0a7071649d' and
           witness['arms']['e12_t1']['source_commit']=='e12e899feb9d40353267c149f2876946aa184e56' and
           witness['arms']['e12_t1']['elf_sha256']=='ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2',
           '041 exact original/e12 identities')
    q.need(len(rows['selected64_t1']['states'])==len(rows['e12_t1']['states'])==4 and
           len(rows['e12_t1']['full_gdn_state']['layers'])==30,'041 witness coverage')
    legacy=dict(rows['e12_t1']);legacy.pop('full_gdn_state')
    s.compare_target(rows['selected64_t1'],legacy)
    s.full_gdn_state.compare(rows['e12_t1'],rows['e12_t1'])
    ids=rows['selected64_t1']['tokens']
    q.need(ids[:83]==historical['tokens'][:83] and ids[83]!=historical['tokens'][83] and
           [int(x[0]) for x in historical['progress']]==[768,1536,2304,3072,3750],
           'Retain040 historical mismatch separately')
    return rows['e12_t1']

def admit(a):
    plan=load(a.plan,a.plan_sha256,'Observer plan')
    q.need(plan['schema']=='qwen4.micro-compute-qualification.v2','Observer schema')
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
    historical={r['corpus_index']:r for r in map(json.loads,hp.read_text().splitlines())}[plan['corpus_index']]
    q.need(q.ids_sha(selected['ids'])==historical['input_sha256'] and len(historical['tokens'])>=plan['cap'],'Historical input/output closure')
    target=matched_target(plan['target_reference'],selected,historical)
    q.need(plan['repeat_semantics']=='hot/repeat without RESET','Explicit repeat semantics')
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
    summary={'schema':'qwen4.micro-compute-qualification-result.v2','status':'RUNNING',
             'lease':lease,'plan_sha256':a.plan_sha256,'driver_sha256':q.sha(__file__),
             'clean_speed_claim':False,'arms':{},'repeat_semantics':plan['repeat_semantics'],
             'target_reference':plan['target_reference'],
             'historical_scope':'040 cache0 historical comparison remains FAIL; same-geometry041 is a separate explicit target'}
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
                native=ObservedNative(cmd,name,owner,armout/'native.private.log',300)
                native.ready(180);q.need(native.info.get('spec')=='8','Capacity8')
                for case,ckpt in (('actual/cold',1),('hot/repeat',0)):
                    row=native.request(selected['ids'],plan['cap'],ckpt,None,case,True,180)
                    # Preserve every raw frame before target/work/state assertions.
                    rows[case]=row
                    with (armout/'requests.private.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    q.need(row['generated']==128 and row['finish']=='length','Bounded native work')
                    q.need(len(row['states'])==4 and len(row['full_gdn_state']['layers'])==30,'All-owner/all30 witness')
                    if case=='actual/cold':
                        checks['041_same_geometry_t1']=s.compare_target(target,row)
                        q.need(checks['041_same_geometry_t1']['full_gdn_state_equal'],'041 full30 target')
                    else:
                        q.need(0<row['reused']<row['n'] and row['read_n']==row['n']-row['reused'],
                               'Hot repeat must report actual cache reuse and read work')
                    executed_widths(row)
                    if arm=='original':reference[case]=row
                    else:
                        checks[case]=s.compare_target(reference[case],row)
                        q.need(checks[case]['full_gdn_state_equal'] and
                               (row['accept'],row['offered'])==(reference[case]['accept'],reference[case]['offered']),'Exact state/acceptance')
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
                'native_log_sha256':q.sha(log),'checks':checks,'tg_ms':{case:row['tg_ms'] for case,row in rows.items()},
                'request_work':{case:{k:row[k] for k in ('generated','reused','read_n','accept','offered','finish')}
                                for case,row in rows.items()}}
            q.dump(out/'summary.private.json',summary)
        warm=lambda arm:summary['arms'][arm]['tg_ms']['hot/repeat']
        cold=lambda arm:summary['arms'][arm]['tg_ms']['actual/cold']
        ratio_off=warm('diagnostic_off')/warm('original')
        ratio_warm=warm('diagnostic_on')/warm('diagnostic_off')
        ratio_traced=cold('diagnostic_on')/cold('diagnostic_off')
        summary['perturbation']={'hot_off_over_original_codegen':ratio_off,
            'hot_on_over_off_markers_without_focused_recording':ratio_warm,
            'cold_on_over_off_including_focused_recording':ratio_traced,
            'recording_request':'actual/cold','recording_cost_scope':'native TG of the cold first request containing focused samples; cold/graph mixed, not isolated-window overhead',
            'single_matched_trials':True,'hot_second_request_has_no_focused_recording':True,
            'repeat_semantics':'hot/repeat without RESET'}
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
