"""Post-reconciliation local-clock width service curves. Use the paired Wave48
and single-visit Grain57 roots as first and second arguments, respectively."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
import sys
import field_pair as pair
from window_service import read, reconcile, require


def observations(src, single):
    require((src/'pass.json').is_file(), 'unqualified input')
    ph=json.loads((src/'phase.json').read_text())['cards']
    ev=defaultdict(dict); width={}
    with (src/'2phase/native.private.log').open() as f:
        for line in f:
            if not line.startswith('Q4PHASE sample '):continue
            d={k:int(v) for k,v in (i.split('=') for i in line.split()[2:])}
            w=d['window'];width[w]=d['T']
            ev[w,d['row'],d['layer']][d['phase']]=d['tick']/ph[str(d['gpu'])]['khz']
    require(Counter(width.values())=={1:24,4:24,6:24,8:24},'width count')
    result=defaultdict(list)
    for w,t in sorted(width.items()):
        rows=[]
        for r in range(0,t,t if single else 2):
            group=Counter()
            for l in range(40):
                x=ev[w,r,l]
                k=Counter(total=x[30]-x[10],hc=x[12]-x[11]+x[20]-x[19],
                          route=x[24]-x[20],gu=x[25]-x[24],down=x[27]-x[26],
                          routed=x[27]-x[24],join=x[29]-x[27])
                k['qsa' if l%4==3 else 'gdn']=x[18]-x[13]
                k['rest']=k['total']-sum(k[i] for i in ['hc','route','routed','join','qsa','gdn'])
                require(min(k.values())>=0,'invalid time')
                group.update(k)
            rows.append(group)
        result[t].append(rows)
    return result


def compare(a,b):
    for j,m in enumerate(pair.ARMS):
        roots=[p/(str(j)+m) for p in (a,b)]
        batches=[]
        for d in roots:
            with (d/'native.private.log').open() as f:
                batches.append([[x[:3] for x in reconcile(r,0)] for r in read(f)])
        require(batches[0]==batches[1],'cross width/accept/emission')
        for i in range(5):
            x,y=[json.loads((d/f'{i}.private.json').read_text()) for d in roots]
            pair.q.compare(x,y);require(pair.full.compare(x,y),'canonical state')
    print('15 cross-geometry comparisons PASS')
    for d in (a,b):
        for r in json.loads((d/'summary.json').read_text()):
            print(d.name,r['mode'],r['T'],round(r['tps'],2),r['steady_us']['verify_commit']['median']/1000,r['windows'])
    A,B=observations(a,False),observations(b,True)
    for t in (1,4,6,8):
        obs=defaultdict(list)
        for paired,whole in zip(A[t],B[t]):
            x=whole[0];p=paired[0];acc=sum(paired,Counter())
            for k in ('total','hc','gdn','qsa','route','gu','down','join','rest'):
                obs[k].append((p[k],acc[k],x[k]))
            for n in (2,4):
                # Alternative 1: retain non-sharded work, scale mixer + routed.
                # Alternative 2: scale HC too, pay two more joins per layer.
                # Alternative 3: perfect scaling including router and tails.
                z=x['gdn']+x['qsa']+x['routed'];q=1-1/n
                obs[f'tp{n}'].append((x['total']-q*z+.8,x['total']-q*(z+x['hc'])+1.6,x['total']/n))
        for k,r in obs.items():print(t,k,*[round(median(v),3) for v in zip(*r)])


if __name__=='__main__':compare(*map(Path,sys.argv[1:]))
