# Private matched input experiment. The corpus belongs to e12, never relabel it.
import sys,os,hashlib,time,json,re
from pathlib import Path
R=Path('/home/radneon/strata-rd'); here=Path(__file__).parent.resolve()
sys.path[:0]=[str(R/'pp10-fixed/source/bench/qwen4_decode'),str(R/'warm-oracle')]
import profile_native as profile
import warm_oracle as w
q=profile.q
w.READERS=R/'pp10-fixed/source/bench/qwen4_decode'
# Load baseline via its own checked corpus binding, not a modified reference.
rows,refs,_,_=w.pinned_inputs();w.ELF=here/'build/strata';sha='41de34aa31f13c1de43fdf730194d9ce8e1b6c03f51eeb7f47bac2e42889dabf';profile.pinned(w.ELF,sha,'combined ELF');assert w.profile is profile
source='cfee419795262b31beca13ea98264bae8bc344c9'
root=R/'pp-screen-r1'
profile.pinned(root/'swift12.json','f6832c5e7d92b07b1ad0ecb29b986b70db33738240c3f329e3d57f8fc7c901e2','R12 config')
profile.pinned(w.READERS/'adaptive_phase_trace.py','5e4fe5de3a9ae1114385506a9968eec9c897e61b9a2f35b3f15cf40e2421a06b','V8 reader')
profile.pinned(w.READERS/'compare_resident_checkpoints.py','d7b59ccc60928f0cd4cc1a6bb22a179f76ed337075918d2f3f8443f76331487a','checkpoint reader')
w.MOUNTS+=(R.parent/'models-nvme/swift-qwen4-derived-r12-20261212',)
f=R/'swift13-phase/captured/release/requests.private.jsonl';profile.pinned(f,'eb870877e1603663d60152f083fa9e68f5ff457fd35cdd685f962d6de85521ba','Swift own release')
refs['swift']=w.jsonl(f)
for i,(r,z) in enumerate(zip(rows,refs['swift'],strict=True)):
 assert z['input_sha256']==q.ids_sha(r['ids'])
 r['expected_observation']=dict(engine_generated=z['generated'],reused_tokens=z['reused'],fresh_tokens=z['read_n'],finish=z['finish'],output_ids_sha256=z['output_sha256'])
 r['frozen_generated_cap']=z['generated']
configs={}
for name in ['swift12']:
 p=root/(name+'.json');cfg=json.loads(p.read_bytes());profile.validate_cache_policy(cfg['args'],True);profile.clean_profile_environment(cfg['env']);configs[name]=cfg
 assert '--vision' not in cfg['args'] and 'vision' not in cfg and cfg['exe']=='/qualified-strata'
 assert not any(re.search('API_KEY|SECRET|PASSWORD|ACCESS_TOKEN',k) for k in cfg['env'])
q.need(all(cfg['env'].get(k)=='1' for k in ('STRATA_Q4_GPU_CKPT','STRATA_HC5_Q8','STRATA_QSA_FRONT','STRATA_GFX906_QSA_ROW','STRATA_Q5_DOWN_EXACT','STRATA_TAIL56_EXACT','STRATA_Q4_TARGET_TP4','STRATA_DFLASH2_QWEN_HEAD_TP4')) and cfg['env'].get('STRATA_Q4_TARGET_CHECK','0')=='0','R10 selection')
if len(sys.argv)==1:print('input pins, flags, text launch config OK',sha);sys.exit()
q.need(len(sys.argv)==5 and sys.argv[4] in ('check','run') and sys.argv[3] in ('1','2','3') and sys.argv[2]=='swift12' and re.fullmatch('[a-zA-Z0-9_-]+',sys.argv[1]),'expected OUT swift12 CUT check|run')
os.umask(0o077);w.gpu_guard(9);out=here/sys.argv[1];assert out.parent==here;out.mkdir(mode=0o700)
sys.path.insert(0,str(R/'pp10-fixed/source/bench/qwen4_decode'))
import adaptive_phase_trace as phase
name=sys.argv[2];cfg=configs[name];read=profile.receive_profile
def observe(*a,**kw):
 before=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW);args=list(a);args[4]=mode;r=read(*args,**kw);r.update(raw_before_ns=before,raw_after_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW));return r
profile.receive_profile=observe
import struct
runs=[]
original_native=q.Native
def native(cmd,*args,**kwargs):
    mounts=['-v',f'{schedule}:/q4-width-out:rw']
    cmd[cmd.index('--entrypoint'):cmd.index('--entrypoint')]=mounts
    return original_native(cmd,*args,**kwargs)
q.Native=native

def stats(r):
    diag=r['diagnostics'];d=diag['dflash'];wd=diag['widths']
    depth=[m[11] for line in diag['raw'] if (m:=profile.DFLASH_RE.fullmatch(line))]
    q.need(len(depth)==1 and wd['cost_mode']=='micro4-median' and any(x.startswith('strata dflash2: policy greedy') for x in diag['raw']), 'missing greedy policy or depth')
    return (depth,wd['cost_samples'],wd['noninitial_counts'],*[d[k] for k in ('windows','generated','capacity','asks','context_rows','accepted','offered')])

def check_schedule(result):
    q.need(set(p.name for p in schedule.iterdir())=={f'{i}.private.bin' for i in range(len(rows))},'request inventory')
    timeline=[];digests=[]
    for i,(r,src) in enumerate(zip(result,rows)):
        f=schedule/f'{i}.private.bin';raw=f.read_bytes();digests.append(q.sha(f))
        records=list(struct.iter_unpack('<5q',raw)); d=r['diagnostics']['dflash'];widths=[x[4] for x in records[1:]]
        q.need(len(records)==d['windows']==d['asks']+1 and sum(t-1 for t in widths)==r['offered'] and
               [widths.count(t) for t in range(1,9)]==r['diagnostics']['widths']['noninitial_counts'],'window/ask/offer histogram mismatch')
        q.need(records[0]==(r['n']-1,src['ids'][-1],0,0,1),'initial anchor mismatch')
        for prev,cur in zip(records,records[1:]):
            p,a,b,steps,t=cur; idx=p-r['n']
            q.need(1<=p-prev[0]<=prev[4] and 0<=idx<len(r['tokens']) and a==r['tokens'][idx] and
                   1<=t<=steps+1<=b==8,'pending anchor, position or availability mismatch')
        timeline.extend((i,p,t) for p,_,_,_,t in records)
        q.need(r['resume']==r['reused'] and r['read_n']+r['reused']==r['n'] and r['output_sha256']==q.ids_sha(r['tokens']),'fresh/reused or output binding mismatch')
    return timeline,digests
def admission(arm,result,mode):
    log=(arm/'native.private.log').read_text()
    activation=phase.require_qsa_rows(log)
    banks=[]
    for gpu in range(4):
        lo,hi=10*gpu,min(10*gpu+10,32)
        banks.append(f'DOWN5_EXACT_READY dev={gpu} layers=[{lo},{hi}) down_bytes={(hi-lo)*256*1130496} ')
    banks.append(f'TAIL56_EXACT_READY dev=3 layers=[32,40) tail_bytes={8*256*(8192*16+2048*548)} ')
    for marker in banks+['EXACT_PP4_ACTIVE down=1 tail=1 mode=head4 prefill=original','target TP4: native Q8_0 4x62080 T2/4/6/8 check=0']:
        q.need(log.count(marker)==1,'R10 bank or compact target admission mismatch')
    if mode=='phase':
        expected=[];count=0
        for row in result:
            count+=sum(row['diagnostics']['widths']['noninitial_counts'][1::2]);expected.append(count)
        actual=[int(line.split('=')[-1]) for line in log.splitlines() if line.startswith('strata decode head split: target TP4 compact windows=')]
        q.need(actual==expected,'compact TP4 count mismatch')
    else:
        q.need('Q4PHASE ' not in log,'observer in matched control')
    return activation,phase.require_r10(log,result)
import math,statistics
cut=sys.argv[3]
mode='clean'
summary={}
for ordinal,tag in enumerate(['clean','sham','use']):
    arm=out/(str(ordinal)+'-'+tag)
    schedule=out/f'schedule-{ordinal}';schedule.mkdir(mode=0o700)
    print(arm.name,flush=True)
    env=dict(cfg['env'],STRATA_PRICE14='last',STRATA_Q4_WIDTH_DIAGNOSTIC='record',**profile.MODE_ENV[mode])
    if ordinal:
        env.update(STRATA_OFF13='0:2:5:8:1:1',STRATA_OFF13_EAGER='1',STRATA_OFF13_CAUSAL=tag,
                   STRATA_EXACT14=sys.argv[4],STRATA_OFF13_CUT=cut,STRATA_OFF13_CPU='31')
    result,startup=w.one_arm(arm,'clean',0,cfg['args'],env,rows)
    activation,r10=admission(arm,result,mode)
    timeline,digests=check_schedule(result)
    for r in result: stats(r)  # validate greedy MICRO4 policy, never equate adaptive counts
    ref=runs[0] if ordinal else refs['swift']
    identity=[r['output_sha256']==a['output_sha256'] and r['tokens']==a['tokens'] for r,a in zip(result,ref,strict=True)]
    q.dump(arm/'identity.private.json',dict(identical=identity,outputs=[r['output_sha256'] for r in result]))
    print('generated identity',sum(identity),'/',len(identity),flush=True)
    parity=profile.compare(ref,result,warm=True) # same inputs, outputs, caps, reuse; not same widths
    runs.append(result)
    warm=profile.summarize(result[1:]); summary[tag]=stats13=dict(warm=warm,identity=identity)
    q.dump(arm/'adaptive.private.json',dict(r10_admission=r10,qsa_row_activation=activation,parity=parity,
        width_policy='last',exact_mode=sys.argv[4],schedule_sha256=digests,source=source,elf=sha,cut=cut,
        config=q.sha(root/(name+'.json')),warm=warm,original_corpus=w.PIN[w.CORPUS]))
    lines=(arm/'native.private.log').read_text().splitlines()
    q.need(sum(x.startswith("PRICE14 ") for x in lines)==len(timeline)-len(result),"pricing coverage")
    if not ordinal:
        q.need(not any(x.startswith(('CAUSAL13','EAGER13','OFF13','TAP14','PREFIX14','EXACT14','MIR13','PIN13')) for x in lines),'probe in clean')
    else:
        q.need(lines.count(f'EXACT14_READY {tag} cut={cut} mode={sys.argv[4]} fp32=1')==1,'exact admission')
        for owner,layer in [(2,28),(3,36)]:
            q.need(lines.count(f'TAP14_READY owner={owner} final={layer} fp32=1')==1,'tap owner')
        q.need(not any(x.startswith(('CAUSAL13_READY','EAGER13_READY')) for x in lines),'legacy staging')
        q.need(sum(int(x.split()[2]) for x in lines if x.startswith('MIR13 '))==sum(r['diagnostics']['dflash']['context_rows'] for r in result),'mirror census')
        def markers(key,n):
            v=[list(map(float,x.split()[1:])) for x in lines if x.startswith(key+' ')]
            q.need(all(len(r)==n and all(map(math.isfinite,r)) for r in v),key+' format')
            return v
        obs=markers('CAUSAL13',13); eager=iter(markers('EAGER13',15)); pins=iter(markers('PIN13',14))
        taps=iter(markers('TAP14',7)); prefixes=iter(markers('PREFIX14',4)); bodies=iter(markers('OFF13',27))
        expected=[(i,p,t) for i,p,t in timeline if p!=result[i]['n']-1]
        q.need(len(obs)==len(expected),'causal coverage')
        prior=-1; prev_used=0; samples=[]; flights=[]; matched=[]; placement=[]
        for (i,p,t),r in zip(expected,obs):
            if i!=prior: prev_used=0; prior=i
            pos,T,k,raw,kept,eligible,hit,used,incoming,score,predict,wait,ask=r
            q.need((p,t)==(pos,T) and 0<=k<=T and 1<=kept<=raw<=T and incoming==prev_used and
                   used<=hit<=eligible and (not hit or k==raw==kept) and (not used or tag=='use'),'key or ownership')
            prev_used=used
            q.need(not used or k,'unlaunched use')
            if k:
                pin=next(pins)
                q.need(pin[:2]==[p,t] and pin[2]!=pin[4] and pin[3]==(-1 if t%2 else pin[2]) and
                       pin[4]==pin[5]==31 and pin[6:8]!=pin[8:10], 'worker affinity mismatch')
                if i: placement.append(pin)
                flight=next(eager)
                q.need(flight[:2]==[p,t] and flight[2]<=flight[3]<=flight[4] and (flight[5]<0)==bool(t%2),'branch timeline')
                tap=next(taps);body=next(bodies)
                end=t if t%2 else (int(k)+1)//2*2
                q.need(tap[:4]==[p,t,int(cut),end] and body[:8]==[p,t,0,2,5,8,1,1] and
                       abs(tap[4]-(flight[4]-flight[2]))<.00002 and abs(tap[5]-(flight[6]-flight[2]))<.00002 and
                       tap[6]==flight[14] and tap[6] in (0,1) and abs(body[18]-flight[10])<.00002 and
                       all(x>0 for x in body[21:21+int(cut)]) and not any(body[21+int(cut):]),'tap/body coverage')
                q.need(used==int(tag=='use' and hit and tap[6]),'late or missing use')
                if used and sys.argv[4]=='check':
                    q.need(next(prefixes)==[p+kept,int(cut),16384,0],'fresh/reused prefix')
                if i: flights.append(flight)
                if i and hit: matched.append(flight)
            if i: samples.append(r)
        q.need(next(eager,None) is None and next(pins,None) is None and placement,'unaccounted or absent branch')
        q.need(all(next(it,None) is None for it in (taps,prefixes,bodies)),'extra exact markers')
        def mean(v):return statistics.mean(v) if v else None
        def ratio(a,b):return a/b if b else None
        eligible=sum(x[5] for x in samples); hits=sum(x[6] for x in samples); used=sum(x[7] for x in samples)
        if tag=='use' and sys.argv[4]=='check': q.need(used>0,'no warm bitwise comparisons')
        asks=sum(x['diagnostics']['dflash']['asks'] for x in result[1:])
        q.need(sum(x[8] for x in samples)==used and sum(x[4] for x in samples)==sum(x['generated']-1 for x in result[1:]),'warm yield census')
        stats13.update(windows=len(samples),asks=asks,launched=len(flights),eligible=eligible,hits=hits,used=used,
            hit_coverage=ratio(hits,eligible),effective_use_all_asks=ratio(used,asks),
            hits_before_tp4=sum(x[13]==1 for x in matched),hits_with_tp4=sum(x[13]>=0 for x in matched),
            hits_before_decision=sum(x[14] for x in matched),
            exposed_join_ms=sum(x[11] for x in samples),predict_ms=sum(x[10] for x in samples),
            used_only_ms=mean([x[12] for x in samples if x[7]]),
            hit_ask_ms=mean([x[12] for x in samples if x[6]]),fresh_ask_ms=mean([x[12] for x in samples if not x[7] and x[12]]),
            used_yield=mean([x[4] for x in samples if x[8]]),fresh_yield=mean([x[4] for x in samples if not x[8]]),
            all_yield=mean([x[4] for x in samples]),
            worker_cpu_ms=mean([x[13] for x in placement]),
            worker_off_cpu_p50_ms=statistics.median(x[12]-x[13] for x in placement),
            submit_off_cpu_p50_ms=statistics.median(x[10]-x[11] for x in placement),
            branch_ms=mean([x[4]-x[2] for x in flights]),pp0_body_ms=mean([x[10] for x in flights]))
        by_width=stats13['by_width']={}
        for width in range(1,9):
            jobs=[(x,y) for x,y in zip(flights,placement,strict=True) if x[1]==width]
            if not jobs: continue
            median=statistics.median
            tp=[x for x,y in jobs if x[5]>=0]
            by_width[str(width)]=dict(n=len(jobs),tp4=len(tp),ready_before_tp4=sum(x[13] for x in tp),
                tp4_budget_p50=median(x[5]-x[2] for x in tp) if tp else None,
                ready_to_done_p50=median(y[12] for x,y in jobs),cpu_p50=median(y[13] for x,y in jobs),
                off_cpu_p50=median(y[12]-y[13] for x,y in jobs),
                submit_wall_p50=median(y[10] for x,y in jobs),submit_cpu_p50=median(y[11] for x,y in jobs),
                done_minus_decision_p50=median(x[4]-x[6] for x,y in jobs))
    q.dump(out/'summary.json',summary)
    print(tag,warm['pooled_tg_tps'],{k:v for k,v in stats13.items() if k not in ('warm','identity')},flush=True)
