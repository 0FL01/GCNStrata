#!/usr/bin/env python3
"""Bounded cold target discriminator; mismatches are evidence, not a passed state gate."""
import argparse,json,os,time,uuid
from pathlib import Path
import campaign_resources
import qualify_spec as s
q,p,c=s.q,s.p,s.c

def load(path,digest,label):return json.loads(Path(p.pinned(path,digest,label)).read_text())
def prefix(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
def compare(a,b):
    result={'tokens_equal':a['tokens']==b['tokens'],'common_prefix':prefix(a['tokens'],b['tokens']),
            'prefill_boundaries_equal':[int(x[0]) for x in a['progress']]==[int(x[0]) for x in b['progress']],
            'bank4_equal':q.committed(a)==q.committed(b)}
    if result['tokens_equal'] and result['prefill_boundaries_equal'] and 'full_gdn_state' in a and 'full_gdn_state' in b:
        try:result['full30_equal']=bool(s.full_gdn_state.compare(a,b))
        except RuntimeError as e:result.update(full30_equal=False,full30_error=str(e))
    return result

def admit(a):
    plan=load(a.plan,a.plan_sha256,'Discriminator plan')
    q.need(plan['schema']=='qwen4.micro-target-discriminator.v1','Plan schema')
    mp=Path(plan['tools_manifest']);manifest=load(mp,plan['tools_manifest_sha256'],'Tools manifest')
    for rel,h in manifest['files'].items():
        r=Path(rel);q.need(not r.is_absolute() and '..' not in r.parts,'Relative tools')
        p.pinned(mp.parent/r,h,'Tool '+rel)
    q.need(manifest['files'].get(Path(__file__).resolve().relative_to(mp.parent).as_posix())==q.sha(__file__),'Driver closure')
    cross=load(plan['cross_plan'],plan['cross_plan_sha256'],'Selected64/e12 profiles')
    profiles={k:s.checked_profile(cross[k]) for k in ('reference','candidate')}
    q.need(profiles['reference']['source_commit']=='64fd1568a70aad4d1dc1c1f59babbb9eec2f2843' and
           profiles['candidate']['source_commit']=='e12e899feb9d40353267c149f2876946aa184e56','Exact old/new sources')
    q.need(cross['image']==q.IMAGE,'Pinned native image')
    corpus=load(cross['corpus']['path'],cross['corpus']['sha256'],'Actual corpus')
    c.validate_corpus(corpus,cross['corpus']['render_config_sha256'])
    selected=p.corpus_rows(corpus,128,[23])[0]
    hp=Path(p.pinned(plan['historical'],plan['historical_sha256'],'Historical cache0 requests'))
    history={r['corpus_index']:r for r in map(json.loads,hp.read_text().splitlines())}[23]
    q.need(q.ids_sha(selected['ids'])==history['input_sha256'] and len(selected['ids'])==3751,'Exact index23 input')
    return plan,cross,profiles,selected,history

def run(a):
    q.clean_environment(os.environ);plan,cross,profiles,selected,history=admit(a)
    if a.check_only:
        print(json.dumps({'status':'CPU_ADMISSION_PASS','gpu_execution':False,'arms':4,'conditional_old_linear8':True}));return
    base=Path(a.lease_plan).resolve().parent
    lease=campaign_resources.validate_lease(base,a.lease_plan,a.lease_plan_sha256);s.inherited_locks(cross['locks'])
    q.need(os.environ.get('ROCR_VISIBLE_DEVICES')=='0,1,2,3' and not list(Path('/sys/class/kfd/kfd/proc').iterdir()),'Exclusive fourGPU empty-KFD admission')
    out=Path(a.out).absolute();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    summary={'schema':'qwen4.micro-target-discriminator-result.v1','status':'RUNNING','lease':lease,
             'plan_sha256':a.plan_sha256,'driver_sha256':q.sha(__file__),'quality_gate_pass':False,'arms':{}}
    rows={}
    try:
        names=['selected64_t1','e12_t1','e12_linear8','e12_micro8']
        for arm in names:
            old=arm.startswith('selected64');t1=arm.endswith('_t1');profile=profiles['reference' if old else 'candidate']
            args=s.state_args(profile['args'],'reference' if t1 else 'candidate')
            env=dict(profile['env']);env.update(s.STATE_ENV);env['STRATA_Q4_MICROPIPE']='4' if arm=='e12_micro8' else '0'
            if t1:env=s.kernel_policy.state_reference_environment(env)
            else:env['STRATA_DFLASH2_T']='8'
            if not old:env['STRATA_STATE_HASH_GDN_FULL']='1'
            armout=out/arm;armout.mkdir(mode=0o700)
            name,owner=os.environ['QWEN4_LAB_NAME'],uuid.uuid4().hex
            cmd=s.command(name,owner,cross['image'],profile['binary'],args,env,cross['mounts'],[])
            q.dump(armout/'resolved.private.json',{'args':args,'env':env,'binary':profile['binary'],'elf_sha256':profile['elf_sha256'],'cmd':cmd})
            native,complete,row=None,False,None
            try:
                native=(q.Native if old else s.FullGdnNative)(cmd,name,owner,armout/'native.private.log',300)
                native.ready(180);q.need(native.info.get('spec')==('2' if t1 else '8'),'Actual verifier capacity')
                row=native.request(selected['ids'],128,1,None,'actual/cold',True,180)
                # Preserve raw result BEFORE any target/work/state assertion.
                rows[arm]=row;q.dump(armout/'row.private.json',row)
                q.need(row['reused']==0 and row['read_n']==3751 and row['generated']==128 and row['finish']=='length','Cold target accounting')
                q.need(len(row['states'])==4 and (old or len(row['full_gdn_state']['layers'])==30),'Canonical observer coverage')
                if t1:q.need(row['accept']==row['offered']==0,'Actual T1 required')
                complete=True
            finally:
                q.dump(armout/'result.private.json',{'complete':complete,'row':row})
                if native:native.close(complete)
            p.pinned(profile['binary'],profile['elf_sha256'],'Runtime after arm');p.pinned(profile['config'],profile['config_sha256'],'Config after arm')
            summary['arms'][arm]={'row_sha256':q.sha(armout/'row.private.json'),'native_log_sha256':q.sha(armout/'native.private.log'),
                'source_commit':profile['source_commit'],'elf_sha256':profile['elf_sha256'],
                'historical_prefix_equal':row['tokens']==history['tokens'][:128],
                'historical_common_prefix':prefix(row['tokens'],history['tokens'][:128]),
                'prefill_boundaries':[int(x[0]) for x in row['progress']],'accept':row['accept'],'offered':row['offered'],'tg_ms':row['tg_ms']}
            q.dump(out/'summary.private.json',summary)
            if arm=='e12_micro8' and rows['e12_linear8']['tokens']!=rows['e12_t1']['tokens']:
                names.append('selected64_linear8')
            print(json.dumps({'arm':arm,**summary['arms'][arm]}),flush=True)
        pairs=[('selected64_t1','e12_t1'),('e12_t1','e12_linear8'),('e12_t1','e12_micro8'),('e12_linear8','e12_micro8')]
        if 'selected64_linear8' in rows:pairs += [('selected64_t1','selected64_linear8'),('selected64_linear8','e12_linear8')]
        summary['comparisons']={a+'__'+b:compare(rows[a],rows[b]) for a,b in pairs}
        summary.update(status='COMPLETE_TARGET_DISCRIMINATOR',historical_scope='retained original cache0 adaptive, separately compared; no relaxed oracle',
                       checkpoint=1,fresh_process_per_arm=True,conditional_old_linear8='selected64_linear8' in rows)
        p.pinned(a.plan,a.plan_sha256,'Plan after discriminator')
        q.need(campaign_resources.validate_lease(base,a.lease_plan,a.lease_plan_sha256)==lease,'Lease changed')
    except BaseException as e:summary.update(status='FAIL',error=str(e));raise
    finally:
        until=time.monotonic()+45
        while list(Path('/sys/class/kfd/kfd/proc').iterdir()) and time.monotonic()<until:time.sleep(.1)
        summary['kfd_after']='EMPTY' if not list(Path('/sys/class/kfd/kfd/proc').iterdir()) else 'HOLDERS_REMAIN'
        q.dump(out/'summary.private.json',summary)
    q.need(summary['kfd_after']=='EMPTY','KFD did not drain')
    print(json.dumps({'status':summary['status'],'comparisons':summary['comparisons'],'summary_sha256':q.sha(out/'summary.private.json')}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('plan','plan-sha256','lease-plan','lease-plan-sha256','out'):ap.add_argument('--'+key,required=True)
    ap.add_argument('--check-only',action='store_true');run(ap.parse_args())
