#!/usr/bin/env python3
"""CPU-stage a private Front32 packet, or run one component under the inherited worker."""

import argparse
import importlib.util
import math
import os
from pathlib import Path
import struct
import subprocess as sp
import sys

import build_w4a4_front as build
from capture import read_capture
from export_prefill_fixture import parse_capture, GGUFFile

R = build.ROOT
MODEL = Path('/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/trunk40.gguf')
TARGET = 'ddf9620184778d9e286c97176ef8d0954dd29808e16755de722da8078fb12cbc'
SOURCES = {
    2: ('ep-window-capture-v1/t2/capture/moe-p7-d0-v4-l0-w10-t2.bin', 'd75fe78cc316e8d98919806b4e7d646f90b464ba57ab20c9d08bc8d526ec18fc'),
    3: ('ep-window-dflash-bridge-64fd1568/capture-t3/capture/moe-p7-d0-v4-l0-w1-t3.bin', '0bb1812314fbd87b1c4975f3dd8ebc771e5c0d0bec06430196c81b927ee7044f'),
    512: ('native-q4-actual-prefill-r10-v1/data/actual-prefill.bin', '8b7bdfb7a28474a3deffc3a63ebd48cd8d5daef068853bd428fd3a5f9707490e'),
}
NAMES = {'narrow':'081-phase-front32-narrow', 'bulk':'082-phase-front32-bulk-proxy'}
COLS = (2,3,512)
SIZES = (557056,557056,720896)
FLAGS = ('STRATA_MMQ_KQ','STRATA_MMQ_QWEN4_RESIDENT','STRATA_MMQ_QWEN4_BUCKET','STRATA_MMQ_QWEN4_GROUP_SORT')
need,sha,read,save=build.need,build.sha,build.read,build.save


def check(p, pin):
    p=Path(p)
    need(p.is_absolute() and p==p.resolve(strict=True) and p.is_file() and sha(p)==pin,f'Changed immutable input: {p}')
    return p


def module(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def print_json(value):
    import json
    print(json.dumps(value,sort_keys=True,allow_nan=False),flush=True)


def fingerprint():
    st=MODEL.stat()
    return dict(device=st.st_dev,inode=st.st_ino,bytes=st.st_size,mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns)


def quiet():
    need(os.sched_getaffinity(0)=={12} and os.nice(0)>=19,'CPU-stage on core 12 at nice 19 only')
    need(not (why:=build.guard(None)),f'No quiet CPU window: {why}')


def case_bank(width,out,fp,pack_cpu):
    quiet()
    cap=check(R/SOURCES[width][0],SOURCES[width][1])
    if width==512:
        t,n,k,ids=parse_capture(cap.read_bytes())
        need((t,n,k,len(ids))==(512,2048,8,198),'Wrong T512 route proxy')
    else:
        frame=read_capture(cap); m=frame['meta']; ids=sorted(set(frame['arrays']['ids']))
        need(m['T']==width and m['layer']==m['layer_begin']==m['device']==0 and m['layer_end']==10 and
             m['flags']==65536 and 8<=len(ids)<=width*8 and frame['sha256']==SOURCES[width][1],
             'Wrong original retained sequential owner-0 frame')
    gg=GGUFFile(MODEL);tensors={t.name:t for t in gg.tensors};need(len(tensors)==len(gg.tensors),'Duplicate model tensor')
    roles=[tensors[f'blk.0.ffn_{role}_exps.weight'] for role in ('gate','up','down')]
    for i,(tensor,size) in enumerate(zip(roles,SIZES)):
        need(tensor.type_id==(13 if i==2 else 23) and tensor.shape==([512,2048,256] if i==2 else [2048,512,256]) and
             tensor.expected_bytes()==size*256 and gg.data_start+tensor.offset+size*256<=fp['bytes'], 'Original tensor geometry differs')
    dest=out/f'T{width}-layer0-original.bin';ranges=[]
    import hashlib
    with MODEL.open('rb',buffering=0) as src,dest.open('xb') as f:
        s=os.fstat(src.fileno());need(s.st_ino==fp['inode'] and s.st_dev==fp['device'],'Opened wrong GGUF inode')
        f.write(struct.pack('<8s8Q',b'Q4W8PK01',1,0,23,13,2048,512,len(ids),sum(SIZES)))
        f.write(struct.pack(f'<{len(ids)}i',*ids))
        for expert in ids:
            quiet()
            for tensor,size in zip(roles,SIZES):
                offset=gg.data_start+tensor.offset+size*expert
                raw=os.pread(src.fileno(),size,offset)
                need(len(raw)==size,'Short original expert span')
                f.write(raw);ranges.append(dict(tensor=tensor.name,expert=expert,offset=offset,bytes=size,sha256=hashlib.sha256(raw).hexdigest()))
    dest.chmod(0o400);quiet()
    need(fp==fingerprint(),'Target changed during bounded read')
    # Chunked oracle terminates when a new campaign appears; it never loads HIP.
    log=out/f'T{width}-cpu-pack.private.json'
    with log.open('xb') as f:
        p=sp.Popen([str(pack_cpu),str(dest)],stdout=f)
        try:
            count=0
            while p.poll() is None:
                quiet();count+=1
                need(count<=600,'Bounded CPU oracle timed out')
                try:p.wait(timeout=.5)
                except sp.TimeoutExpired:pass
            need(p.returncode==0,'Actual pack oracle failed')
        finally:
            if p.poll() is None:p.kill();p.wait()
    log.chmod(0o400)
    report=read(log)
    need(report['status']=='PASS_CPU_FRONT32_PACK' and report['actual'] is True and report['experts']==len(ids),'Actual pack evidence missing')
    return {'width':width,'layer':0,'physical_gpu':0,'groups':len(ids),'iterations':8 if width==512 else 100,
            'capture':str(cap),'capture_sha256':SOURCES[width][1],'bank':str(dest),'bank_sha256':sha(dest),
            'source_bytes':len(ids)*sum(SIZES),'ranges':ranges,'cpu_pack':report,'cpu_pack_log':str(log),'cpu_pack_sha256':sha(log),
            'proxy':width==512}


def terminal(c,j):
    jp=c/'jobs'/f'{j}.json'; r=read(jp.with_suffix('.result.json'))
    need(r['job_sha256']==sha(jp) and r['returncode']==0 and r['timed_out'] is False and
         r['cleanup_error'] is None and r['stop_reason'] is None,'Clean prerequisite terminal is required')
    return sha(jp)


def stage(a):
    quiet()
    c=Path(a.campaign).resolve(strict=True); bpath=check(a.build_receipt,a.build_sha)
    d=bpath.parent; here=Path(__file__).resolve();out=Path(a.out).resolve()
    need(d.parent==c.parent==R and d.name.startswith('phase-front32-') and out.parent==d and
         not out.exists() and here.parent==d/'source/bench/qwen4_decode', 'Own verified build, fresh private stage and adjacent campaign required')
    b=read(bpath);need(b['status']=='PASS_FRONT32_CPU_BUILD' and b['math']==build.MATH and b['gpu_execution'] is False and
                     b['source_files'][str(here.relative_to(d/'source'))]==sha(here),'Unverified source identity')
    elf=check(b['elf'],b['elf_sha256']); pack=check(b['pack_cpu'],b['pack_cpu_sha256'])
    lease=read(check(c/'lease-plan.private.json',a.lease_sha)); binding=read(check(c/'binding.private.json',a.binding_sha))
    need(lease['base']==str(c) and lease['identity']==binding['identity'] and
         lease['identity']['source_commit']=='e12e899feb9d40353267c149f2876946aa184e56','Exact selected e12 campaign binding')
    # Bounded reads bind the selected receipt/stat; only the owner computes the
    # full model hash under the real GPU lease. Never copy a weight off amude.
    anchor=check(a.target_receipt,a.target_receipt_sha).read_bytes()
    import json
    target=json.loads(anchor)
    fp=fingerprint()
    need(target['status']=='FULL_TARGET_SHA256_PINNED' and target['path']==str(MODEL) and target['sha256']==TARGET and
         all(target[k]==v for k,v in fp.items()),'Retained full target receipt/stat identity differs')
    for j in NAMES.values():need(not (c/'jobs'/f'{j}.json').exists() and not (c/j).exists(),'Occupied job name')
    out.mkdir(mode=0o700)
    prior=out/'source-target-receipt.private.json'
    with prior.open('xb') as f:f.write(anchor)
    prior.chmod(0o400);check(prior,a.target_receipt_sha)
    cases={width:case_bank(width,out,fp,pack) for width in COLS}
    common=[here,bpath,elf,prior,c/'lease.sh',here.with_name('build_w4a4_front.py'),here.with_name('capture.py'),here.with_name('export_prefill_fixture.py'),here.parents[2]/'tools/gguf_reader.py',c/'lease-plan.private.json',c/'binding.private.json',c/'campaign_resources.py',c/'campaign_worker.py']
    pins={str(p):sha(p) for p in common}
    sys.path.insert(0,str(c));worker=module(c/'campaign_worker.py'); jobs={}
    for mode,widths,timeout in [('narrow',(2,3),260),('bulk',(512,),1080)]:
        quiet(); j=NAMES[mode]; selected=[cases[w] for w in widths]
        local=dict(pins)
        for row in selected:
            for key,hash_key in [('capture','capture_sha256'),('bank','bank_sha256'),('cpu_pack_log','cpu_pack_sha256')]:local[row[key]]=row[hash_key]
        plan=out/f'{j}.plan.private.json'
        save(plan,{'job':j,'mode':mode,'cases':selected,'campaign':str(c),'elf':str(elf),'elf_sha256':b['elf_sha256'],
                   'source_commit':b['source_commit'],'lease_sha':a.lease_sha,'binding_sha':a.binding_sha,'target_stat':fp,'pins':local})
        ph=sha(plan);job=out/f'{j}.json';argv=[sys.executable,'-B',str(here),'run','--plan',str(plan),'--plan-sha',ph]
        # Read-only worker schema admission; no job is placed in jobs/.
        save(job,{'argv':argv,'cwd':str(c),'resources':{'gpus':[0,1,2,3],'exclusive':True},'timeout_seconds':timeout,
                  'depends_on':['001-target-pin']+([NAMES['narrow']] if mode=='bulk' else []),'pins':dict(local,**{str(plan):ph})})
        jobs[j]=sha(job);need(worker.parse_job(job,c)['job_sha256']==jobs[j],'Worker admission differs')
    quiet();save(out/'staged.private.json',{'status':'STAGED_CPU_ONLY_NO_ENQUEUE','jobs':jobs,'runtime_changed':False,'quality_qualified':False})
    print_json({'stage':str(out),'receipt_sha256':sha(out/'staged.private.json'),'jobs':jobs,
                'weight_diagnostics':{w:{k:v for k,v in q['cpu_pack'].items() if 'nrmse' in k} for w,q in cases.items()}})


def analyze(text,case):
    import json
    rows=[json.loads(line) for line in text.splitlines() if line.startswith('{')]
    t=case['width'];need(len(rows)==4,'Incomplete native ledger'); ratios=[]
    for i,row in enumerate(rows[:3]):
        x=row['ms'];need(row['kind']=='timing' and row['T']==t and row['round']==i and row['iterations']==case['iterations'] and
                         len(x)==4 and all(math.isfinite(v) and v>0 for v in x),'Invalid ABBA sample')
        ratios.append((x[1]+x[2])/(x[0]+x[3]))
    s=rows[-1];need(s['status']=='PASS_FRONT32_COMPONENT' and s['profile']==build.MATH and s['T']==t and s['layer']==case['layer'] and
       s['original_gu_type']==23 and s['original_down_type']==13 and s['groups']==case['groups'] and s['changed_words']>0 and
       s['quality'] is False and s['runtime_changed'] is False and s['bulk_proxy'] is (t==512) and s['original_capture_parity'] is (t!=512) and
       s['GU_words']==2*t*8*1024 and s['down_words']==2*t*8*2048 and s['combine_words']==2*t*2048 and s['image_bytes']>0,
       'Original/numerical/closure evidence incomplete')
    return {'candidate_control_ratios':ratios,'median_ratio':sorted(ratios)[1],
            'screen':max(ratios)<=(1.05 if t==512 else .85),'same_fixture_not_model':True,'raw':s}


def run(a):
    p=read(check(a.plan,a.plan_sha));need(p['job']==NAMES[p['mode']],'Wrong plan job')
    for file,h in p['pins'].items():check(file,h)
    if a.check_only:
        print_json({'status':'PASS_CPU_ADMISSION','gpu_execution':False});return
    c=Path(p['campaign']);r=module(c/'campaign_resources.py')
    lease=lambda:r.validate_lease(c,c/'lease-plan.private.json',p['lease_sha'])
    owner=lease();need(owner['binding_sha256']==p['binding_sha'],'Binding differs')
    reg=r.read_registry(c)['jobs'];j=c/'jobs'/f'{p["job"]}.json'
    need(len(reg)==1 and reg[0]['job']==os.environ.get('QWEN4_CAMPAIGN_JOB')==p['job'] and reg[0]['job_sha256']==sha(j) and
         a.plan_sha in read(j)['argv'] and reg[0]['resources']=={'gpus':[0,1,2,3],'exclusive':True,'labels':[]} and
         os.environ.get('ROCR_VISIBLE_DEVICES')=='0,1,2,3' and r.is_descendant(os.getpid(),reg[0]['pid'],reg[0]['start_ticks']),
         'Exclusive worker binding required')
    tp=terminal(c,'001-target-pin');target=read(c/'target-sha256.private.json')
    fp=fingerprint();need(fp==p['target_stat'] and target['status']=='FULL_TARGET_SHA256_PINNED' and target['sha256']==TARGET and
      target['path']==str(MODEL) and target['lease_name']==owner['owner'] and target['lease_plan_sha256']==p['lease_sha'] and
      target['lease_binding_sha256']==p['binding_sha'] and all(target[k]==v for k,v in fp.items()),'Same-owner full target gate')
    if p['mode']=='bulk':
        h=terminal(c,NAMES['narrow']); prev=read(c/NAMES['narrow']/'receipt.private.json')
        need(prev['status']=='PASS_FRONT32_MEASURED' and prev['owner']==owner and prev['job_sha256']==h and prev['target_job_sha256']==tp and
             prev['elf_sha256']==p['elf_sha256'] and prev['kfd_after']['status']=='OWN_DEVICES_EMPTY' and
             all(v['screen'] for v in prev['measurements'].values()),'Bulk requires fresh and materially faster narrow')
        for log,digest in prev['logs'].items():check(log,digest)
    r.campaign_kfd([0,1,2,3],timeout=30)
    out=c/p['job'];out.mkdir(mode=0o700)
    result={'status':'FAIL','owner':owner,'job_sha256':sha(j),'plan_sha256':a.plan_sha,'elf_sha256':p['elf_sha256'],
            'target_job_sha256':tp,'measurements':{},'logs':{},'runtime_changed':False,'quality_qualified':False}
    env={k:v for k,v in os.environ.items() if not k.startswith(('STRATA_','HIP_','HSA_','ROCR_','CUDA_','GPU_'))}
    env.update({k:'1' for k in FLAGS});env['ROCR_VISIBLE_DEVICES']='0'
    try:
        for row in p['cases']:
            t=row['width'];log=out/f'T{t}.private.log'
            args=[p['elf'],str(t),str(row['iterations']),str(row['layer']),row['bank'],row['capture']]
            try:
                with log.open('xb') as f: child=sp.run(args,env=env,cwd=out,stdout=f,stderr=sp.STDOUT,timeout=1000 if t==512 else 80)
                need(child.returncode==0,'Probe returned failure; inspect private log')
            finally:result['logs'][str(log)]=sha(log)
            result['measurements'][str(t)]=analyze(log.read_text(),row)
        check(p['elf'],p['elf_sha256'])
        need(lease()==owner and read(c/'target-sha256.private.json')==target and fingerprint()==fp,'Final target/owner changed')
        result['status']='PASS_FRONT32_MEASURED'
    finally:
        try:result['kfd_after']=r.campaign_kfd([0,1,2,3],timeout=30)
        except BaseException:result['status']='FAIL_CLOSURE';raise
        finally:save(out/'receipt.private.json',result)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('stage')
    for arg in ('campaign','lease-sha','binding-sha','build-receipt','build-sha','target-receipt','target-receipt-sha','out'):s.add_argument('--'+arg,required=True)
    q=sub.add_parser('run');q.add_argument('--plan',required=True);q.add_argument('--plan-sha',required=True);q.add_argument('--check-only',action='store_true')
    a=p.parse_args();(stage if a.cmd=='stage' else run)(a)


if __name__=='__main__':main()
