"""Read private price14 arms locally. Print warm aggregates only, never prompts or IDs."""
import json
from pathlib import Path
import statistics
import struct
import sys


def need(ok):
    if not ok:
        raise ValueError('inconsistent price14 evidence')


def read(root, ordinal, tag):
    arm = root / f'{ordinal}-{tag}'
    meta = json.loads((arm/'adaptive.private.json').read_bytes())
    ids = json.loads((arm/'identity.private.json').read_bytes())
    need(all(ids['identical']) and meta['parity']['output_ids_and_prefix_counters_equal'])
    lines = (arm/'native.private.log').read_text().splitlines()
    choices = iter(x.split()[1:] for x in lines if x.startswith('PRICE14 '))
    yields = iter(x.split()[1:] for x in lines if x.startswith('CAUSAL13 '))
    rows = {}
    for i in range(len(ids['outputs'])):
        data = (root/f'schedule-{ordinal}'/f'{i}.private.bin').read_bytes()
        schedule = list(struct.iter_unpack('<5q', data))
        previous = None
        total = 0.
        for j, (pos, anchor, _, steps, width) in enumerate(schedule[1:]):
            req,p,used,last,prior,actual,ms,mean,future,full,prefix = next(choices)
            row = dict(last=int(last), prior=int(prior), actual=int(actual), ms=float(ms),
                       mean=float(mean), used=int(used), full=full, prefix=prefix)
            need((int(req),int(p),row['actual']) == (i,pos,width))
            need(abs(row['mean'] - (total/j if j else row['ms'])) < 1e-7)
            total += row['ms']
            selected = meta['width_policy']
            need(width == (min(4,steps+1) if selected=='t4' else row[selected if ordinal else 'last']))
            if previous is not None:
                previous.update(hindsight=int(future), next_ms=row['ms'])
                need(1 <= int(future) <= 8)
            else:
                need(int(future)==0)
            previous = row
            if ordinal:
                y = next(yields)
                need((int(y[0]),int(y[1]),int(y[8])) == (pos,width,row['used']))
                row.update(leading=int(y[3])-1, kept=int(y[4]), join=float(y[11]))
            if i:
                key = (i,pos,anchor)
                need(key not in rows)
                rows[key] = row
    need(next(choices,None) is None and next(yields,None) is None)
    if ordinal:
        need(sum(x['kept'] for x in rows.values()) == meta['warm']['generated']-len(ids['outputs'])+1)
    return rows, (meta['elf'],meta['config'],meta['fit_sha'],meta['cut'],ids['outputs']), meta


def change(pairs):
    return dict(n=len(pairs), different=sum(a!=b for a,b in pairs),
                narrower=sum(a>b for a,b in pairs), t4_t2=pairs.count((4,2)), t2_t4=pairs.count((2,4)))


def prices(rows):
    following = [x for x in rows if 'next_ms' in x]
    result = dict(last_to_prior=change([(x['last'],x['prior']) for x in rows]))
    if following:
        result['next_ms'] = statistics.mean(x['next_ms'] for x in following)
        for field,price in [('last','ms'), ('prior','mean')]:
            result[field+'_to_realized'] = change([(x[field],x['hindsight']) for x in following])
            result[field+'_mae_ms'] = statistics.mean(abs(x[price]-x['next_ms']) for x in following)
    return result


def compare(a,b):
    out = {}
    for used in (0,1):
        pairs = [(a[k],b[k]) for k in a.keys() & b.keys() if b[k]['used']==used]
        same = [(x,y) for x,y in pairs if x['actual']==y['actual']]
        def sums(key):
            return [sum(r[i][key] for r in same) for i in (0,1)]
        out['reuse' if used else 'fresh'] = dict(
            eligible_b=sum(x['used']==used for x in b.values()),
            actual=change([(x['actual'],y['actual']) for x,y in pairs]),
            b_on_matched=prices([y for x,y in pairs]), equal_width=len(same),
            equal_full=sum(x['full']==y['full'] for x,y in same),
            equal_prefix=sum(x['prefix']==y['prefix'] for x,y in same),
            leading=sums('leading'), kept=sums('kept'), ask_ms=sums('ms'), join_ms=sums('join'))
    return out


def report(paths):
    binding = None
    runs = {}
    for root in paths:
        arms = {}
        for i,tag in enumerate(('clean','sham','use')):
            rows, identity, meta = read(root,i,tag)
            if binding is None:
                binding = identity
            need(binding==identity)
            arms[tag] = rows
            warm = meta['warm']
            print(root.name,tag,json.dumps(dict(tps=warm['pooled_tg_tps'],reused=warm['reused'],
                fresh=warm['read_n'],identity_and_cache=True,all_asks=prices(list(rows.values())),
                reuse=prices([x for x in rows.values() if x['used']]))))
        print(root.name,'sham_to_use',json.dumps(compare(arms['sham'],arms['use'])))
        runs[meta['width_policy']] = arms
    if 'last' in runs and 'prior' in runs:
        for tag in ('sham','use'):
            print(tag,'last_to_prior',json.dumps(compare(runs['last'][tag],runs['prior'][tag])))


if __name__ == '__main__':
    report(map(Path,sys.argv[1:]))
