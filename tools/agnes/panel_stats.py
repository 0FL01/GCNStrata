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
    if all('sampling_tv' in r for t in targets for r in t): fields.append('sampling_tv')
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


def confidence(reference,control,mixed):
    """Explain top-1 changes using *only* baseline confidence to form bins.

    This is full-vocabulary at T=1, without nucleus/truncation. Do not equate
    matching an almost deterministic token with handling a hard choice.
    """
    labels=('p<.5','.5<=p<.9','p>=.9')
    arrays=[]
    for path in (reference/'oracle.f32',control.with_suffix('.f32'),mixed.with_suffix('.f32')):
        data=np.memmap(path,dtype='<f4',mode='r').reshape(-1,248320)
        if data.shape[0]!=1152: raise ValueError('incomplete panel logits')
        arrays.append(data)
    rows=[[],[],[]]
    for base,a,b in zip(*arrays):
        target=int(base.argmax())
        p=np.exp(base.astype('f8')-float(base[target]))
        p/=p.sum()
        selected=p[target]
        if not np.isfinite(selected): raise ValueError('invalid reference')
        result=[selected]
        for test in (a,b):
            if not np.isfinite(test).all(): raise ValueError('invalid target')
            best=int(test.argmax())
            result.extend([int(target!=best),selected-p[best],int(np.count_nonzero(test>test[target])>=5)])
        rows[int(selected>=.5)+int(selected>=.9)].append(result)
    def describe(data):
        x=np.array(data)
        return dict(n=len(data),p=float(x[:,0].mean()),**{
            label:dict(disagree=int(x[:,j].sum()),top1_mass_loss=float(x[:,j+1].mean()),
                       below_fifth=int(x[:,j+2].sum())) for label,j in [('control',1),('mixed',4)]})
    return {k:describe(r) for k,r in zip(labels,rows) if r}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('control',type=Path); p.add_argument('mixed',type=Path)
    p.add_argument('--reference',type=Path)
    a=p.parse_args()
    result=report(a.control,a.mixed)
    if a.reference: result['confidence']=confidence(a.reference,a.control,a.mixed)
    print(json.dumps(result,indent=2,allow_nan=False))
