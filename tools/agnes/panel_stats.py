"""Compare targets on paired assistant tokens; resample whole conversations."""
import argparse
import json
from pathlib import Path
import numpy as np


def stats(path):
    rows=[r for r in map(json.loads,path.read_text().splitlines()) if r.get('case')]
    if len(rows)!=12 or len({r['case'] for r in rows})!=12 or any(r['rows']!=96 for r in rows):
        raise ValueError('incomplete panel')
    return sorted(rows,key=lambda x:x['case'])


def report(control,mixed):
    targets=[stats(p) for p in (control,mixed)]
    if [(r['case'],r['category'],r['NLL_reference']) for r in targets[0]]!=[
            (r['case'],r['category'],r['NLL_reference']) for r in targets[1]]:
        raise ValueError('different reference')
    fields=['KL','delta_NLL','top1']
    data=np.array([[[r[k] for k in fields] for r in t] for t in targets])
    categories=np.array([r['category'] for r in targets[0]])
    if len(set(categories))!=4 or not np.isfinite(data).all(): raise ValueError('invalid observations')
    def breakdown(a):
        return {key:dict(zip(fields,a[(categories==key) if key!='all' else slice(None)].mean(axis=0).tolist()))
                for key in ['all',*sorted(set(categories))]}
    diff=data[1]-data[0]
    rng=np.random.default_rng(20270102)
    boot=diff[rng.integers(0,len(diff),size=(20000,len(diff)))].mean(axis=1)
    return dict(control=breakdown(data[0]),mixed=breakdown(data[1]),delta=breakdown(diff),
                delta_paired_95=dict(zip(fields,np.quantile(boot,[.025,.975],axis=0).T.tolist())),
                lower_kl=int((diff[:,0]<0).sum()),lower_nll=int((diff[:,1]<0).sum()),n=len(diff))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('control',type=Path); p.add_argument('mixed',type=Path)
    a=p.parse_args()
    print(json.dumps(report(a.control,a.mixed),indent=2,allow_nan=False))
