"""Prepare the adaptive diagnostic from the pinned Swift native admission code.
Run from swift13-scale after the CPU build and synthetic fit. No inference here.
"""
import hashlib
import re
import sys
from pathlib import Path

source = sys.argv[1]
sha = Path('elf.sha').read_text().split()[0]
fit = Path('fit.bin')
assert re.fullmatch('[a-f0-9]{40}', source) and re.fullmatch('[a-f0-9]{64}', sha)
assert fit.stat().st_size == 65536
assert hashlib.sha256(fit.read_bytes()).hexdigest() == '88c8fd48a69667df9fa4a8e6f35da54e5f9b976f19583fabf1cea34eef19949f'
# Reuse input pins, TP4 admission, schedule census and per-request recovery
# checks, not the matched-width experiment's arm driver or width override.
s = Path('../swift13-defer/native.py').read_text().split("modes={'clean':None}")[0]
s = s.replace('9cb5955daf1b1ce652697d2eab7b20ff97f4481e', source)
s = s.replace('2363a24a8aad70038a29c8daa9fcf19a76a4eadb00931881120c6703fdb5d12c', sha)
s = s.replace('if len(sys.argv)==1:', f'''fit=here/'fit.bin'
fit_sha='{hashlib.sha256(fit.read_bytes()).hexdigest()}'
profile.pinned(fit,fit_sha,'synthetic suffix fit')
if len(sys.argv)==1:''')
s = s.replace('len(sys.argv)>=3',"len(sys.argv)==4 and sys.argv[3] in ('1','2','3','4','5')")
s = s.replace("if ordinal: mounts+=['-v',f'{reference}:/q4-width-in:ro']", "if ordinal: mounts+=['-v',f'{fit}:/swift-fit.bin:ro']")
s = '\n'.join(line for line in s.splitlines() if not any(x in line for x in (
    'width trajectory mismatch', 'DFlash request statistics differ', 'reference=out/')))
assert sha in s and source in s and '/swift-fit.bin:ro' in s and 'q4-width-in' not in s
assert 'pending anchor' in s and 'window/ask/offer histogram' in s and 'phase.require_r10' in s
s += r'''
import math,statistics
cut=sys.argv[3]
mode='clean'
summary={}
for ordinal,tag in enumerate(['clean','sham','use']):
    arm=out/(str(ordinal)+'-'+tag)
    schedule=out/f'schedule-{ordinal}';schedule.mkdir(mode=0o700)
    print(arm.name,flush=True)
    env=dict(cfg['env'],STRATA_Q4_WIDTH_DIAGNOSTIC='record',**profile.MODE_ENV[mode])
    if ordinal:
        env.update(STRATA_OFF13='0:2:5:8:1:1',STRATA_OFF13_EAGER='1',STRATA_OFF13_CAUSAL=tag,
                   STRATA_OFF13_FIT='/swift-fit.bin',STRATA_OFF13_CUT=cut,STRATA_OFF13_CPU='31')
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
        width_policy='record',schedule_sha256=digests,source=source,elf=sha,fit_sha=fit_sha,cut=cut,
        config=q.sha(root/(name+'.json')),warm=warm,original_corpus=w.PIN[w.CORPUS]))
    lines=(arm/'native.private.log').read_text().splitlines()
    if not ordinal:
        q.need(not any(x.startswith(('CAUSAL13','EAGER13','OFF13')) for x in lines),'probe in clean')
    else:
        q.need(lines.count(f'CAUSAL13_READY {tag} cut={cut} fit_bytes=65536 adaptive=1')==1,'causal admission')
        q.need(any(x.startswith('EAGER13_READY owner=2 layers=20,24,28 ') for x in lines),'PP2 admission')
        q.need(sum(int(x.split()[2]) for x in lines if x.startswith('MIR13 '))==sum(r['diagnostics']['dflash']['context_rows'] for r in result),'mirror census')
        def markers(key,n):
            v=[list(map(float,x.split()[1:])) for x in lines if x.startswith(key+' ')]
            q.need(all(len(r)==n and all(map(math.isfinite,r)) for r in v),key+' format')
            return v
        obs=markers('CAUSAL13',13); eager=iter(markers('EAGER13',15)); pins=iter(markers('PIN13',14))
        expected=[(i,p,t) for i,p,t in timeline if p!=result[i]['n']-1]
        q.need(len(obs)==len(expected),'causal coverage')
        prior=-1; prev_used=0; samples=[]; flights=[]; matched=[]; placement=[]
        for (i,p,t),r in zip(expected,obs):
            if i!=prior: prev_used=0; prior=i
            pos,T,k,raw,kept,eligible,hit,used,incoming,score,predict,wait,ask=r
            q.need((p,t)==(pos,T) and 0<=k<=T and 1<=kept<=raw<=T and incoming==prev_used and
                   used<=hit<=eligible and (not hit or k==raw==kept) and (not used or tag=='use'),'key or ownership')
            prev_used=used
            if k:
                pin=next(pins)
                q.need(pin[:2]==[p,t] and pin[2]!=pin[4] and pin[3]==(-1 if t%2 else pin[2]) and
                       pin[4]==pin[5]==31 and pin[6:8]!=pin[8:10], 'worker affinity mismatch')
                if i: placement.append(pin)
                flight=next(eager)
                q.need(flight[:2]==[p,t] and flight[2]<=flight[3]<=flight[4] and (flight[5]<0)==bool(t%2),'branch timeline')
                if i: flights.append(flight)
                if i and hit: matched.append(flight)
            if i: samples.append(r)
        q.need(next(eager,None) is None and next(pins,None) is None and placement,'unaccounted or absent branch')
        def mean(v):return statistics.mean(v) if v else None
        def ratio(a,b):return a/b if b else None
        eligible=sum(x[5] for x in samples); hits=sum(x[6] for x in samples); used=sum(x[7] for x in samples)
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
'''
compile(s, 'native.py', 'exec')
with open('native.py', 'x') as out:
    out.write(s)
