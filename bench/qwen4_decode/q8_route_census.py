"""Offline diagnostic only. Check complete MICRO group coverage, not just totals."""
import collections
import json
from pathlib import Path
import sys
import window_service as ws

CUTS = (0,2,4,6,9,12,15,18,21,23,26,29,31,34,36,38,40)
OWNER = [v % 4 for v,(a,b) in enumerate(zip(CUTS,CUTS[1:])) for _ in range(a,b)]


def groups(t):
    n = min(4,max(1,t//2))
    for i in range(n):
        yield i, ((i+1)*t+n-1)//n - (i*t+n-1)//n


def reduce_log(path):
    with path.open() as f:
        requests = ws.read(f)
    expected = collections.Counter()
    for batch in requests:
        for t,*_ in ws.reconcile(batch,0):
            for i,n in groups(t):
                for layer in range(40):
                    expected[layer,t,i]+=1
    # Single cold request: before decoding the last assistant header can
    # be read by the verifier. Account separately, never infer from routes.
    pp = [int(x.split()[1]) for x in path.open() if x.startswith('PP ')]
    ws.require(len(requests)==1 and len(pp)>=2 and pp[-1]==requests[0][0][0], 'require complete prompt accounting')
    tail = pp[-1]-pp[-2]
    ws.require(tail==3 and requests[0][1][0][0]==1,'expected independent T3 short read')
    for layer in range(40): expected[layer,3,0]+=1
    seen = collections.Counter()
    hist = collections.defaultdict(collections.Counter)
    aligned = 0
    rows = set()
    for line in path.open():
        if 'SPAN24 ' in line: rows.clear()
        if 'RESOLVED24 ' not in line: continue
        d,l,t,g,k,num,same=map(int,line.split('RESOLVED24 ')[1].split())
        n=dict(groups(t))[g]
        ws.require(0<=l<40 and OWNER[l]==d and num>0 and 0<=k<=8*(n-1),'invalid route bin')
        if (l,t,g) not in rows:
            aligned+=same
            rows.add((l,t,g))
        seen[l,t,g]+=num
        for key in ('total',f'T{t}',f'local{n}',f'owner{d}',f'L{l}'):
            hist[key][n,k]+=num
    ws.require(expected and expected==seen,'missing or extra layer/group counts')
    def stats(h):
        entries=sum(8*n*v for (n,k),v in h.items()); hits=sum(k*v for (n,k),v in h.items())
        return dict(groups=sum(h.values()),entries=entries,duplicates=hits,share=hits/entries,
                    counts={f'{n}:{k}':v for (n,k),v in sorted(h.items())})
    report={k:stats(h) for k,h in hist.items()}
    report['same_rank_including_header']=aligned
    report['prompt_verifier_width']=tail
    return report


if __name__=='__main__':
    print(json.dumps(reduce_log(Path(sys.argv[1])),sort_keys=True))
