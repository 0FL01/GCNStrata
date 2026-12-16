"""Stable sorting keeps wire order within each group of fragments."""
from itertools import groupby
from operator import itemgetter


def expected(req):
    key = itemgetter('choice', 'index')
    result = []
    for (choice, index), group in groupby(sorted(req['deltas'], key=key), key):
        rows = list(group)
        result.append(dict(choice=choice, index=index,
                           id=next(d['id'] for d in rows if 'id' in d),
                           name=''.join(d['name'] for d in rows if 'name' in d),
                           arguments=''.join(d['arguments'] for d in rows if 'arguments' in d)))
    return result


def cases(rng):
    yield dict(deltas=[dict(choice=31, index=31, id='only')])
    yield dict(deltas=[dict(choice=c, index=i, id=f'{c}/{i}')
                       for c in (10, 2, 0) for i in (31, 10, 2)])
    yield dict(deltas=[dict(choice=1, index=5, name='a', arguments=' ')] * 255
               + [dict(choice=1, index=5, id='late', name='')])
    for size in (1, 3, 8, 24):
        for _ in range(8):
            rows = []
            for choice, index in rng.sample([(c, i) for c in (0, 3, 12, 31)
                                             for i in (0, 1, 4, 9, 10, 31)], size):
                ident = f'call-{choice}-{index}'
                rows.append(dict(choice=choice, index=index, id=ident))
                for _ in range(rng.randint(1, 8)):
                    row = dict(choice=choice, index=index)
                    if rng.randrange(3) == 0:
                        row['id'] = ident
                    if rng.randrange(2):
                        row['name'] = rng.choice(['get', '_', 'x', '', 'data'])
                    row['arguments'] = rng.choice(['', ' ', '"', '\\', '雪', '\n', '{}', '42'])
                    rows.append(row)
            rng.shuffle(rows)
            yield dict(deltas=rows)
