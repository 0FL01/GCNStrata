"""Summarize projection controls; mean over physical packs, not a held-out score."""
import collections
import json
from pathlib import Path
import statistics
import sys


def summarize(data,key):
    rows=[d[key] for d in data]
    mean=statistics.mean
    candidates={k:[mean(r['candidates'][k][i] for r in rows) for i in range(3)] for k in rows[0]['candidates']}
    return dict(packs=len(rows),selected=dict(collections.Counter(r['method'] for r in rows)),
                gains=dict(collections.Counter(str(r['compensation']) for r in rows)),
                output_rel_mse=mean(r['mse'] for r in rows),candidate_mse=candidates,
                fitter_seconds=sum(r['seconds'] for r in rows),
                route_coverage=sum(r['routed'] for r in rows)/(10*sum(d['calibration'] for d in data)))


def summary(reference):
    rows=json.loads((reference/'fit.json').read_text())
    meta=json.loads((reference/'oracle.json').read_text())
    if len(meta['checks'])!=56 or len(rows)!=48 or any(r['calibration']!=r['visits']*meta['ncal'] for r in rows):
        raise ValueError('incomplete calibration')
    result={}
    for key,test in [('all',lambda i:True),('triple',lambda i:i['visits']==3),('delta',lambda i:i['layer']%4!=3),
                     ('global',lambda i:i['layer']%4==3)]:
        result[key]={part:summarize([r for r in rows if test(r)],part) for part in ('gate_up','down')}
    return result

if __name__=='__main__':
    print(json.dumps(summary(Path(sys.argv[1])),indent=2,allow_nan=False))
