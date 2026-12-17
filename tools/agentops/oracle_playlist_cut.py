"""Index appearances and find the earliest feasible stop for each start."""
from bisect import bisect_left
from itertools import accumulate


def expected(req):
    tracks = req['tracks']
    positions = {name: [i for i, (_, guests) in enumerate(tracks) if name in guests]
                 for name in req['required']}
    elapsed = list(accumulate((seconds for seconds, _ in tracks), initial=0))
    choices = []
    for start in range(len(tracks) + 1):
        stop = start
        for name, minimum in req['required'].items():
            indices = positions[name]
            last = bisect_left(indices, start) + minimum - 1
            if last >= len(indices):
                break
            stop = max(stop, indices[last] + 1)
        else:
            choices.append((elapsed[stop] - elapsed[start], stop - start, start, stop))
    if not choices:
        return dict(span=None, seconds=None)
    seconds, _, start, stop = min(choices)
    return dict(span=[start, stop], seconds=seconds)


def cases(rng):
    for tracks in [[], [[2, ['x', 'X', 'x']]], [[1, ['x']] for _ in range(10)],
                   [[3, ['x']], [1, ['y']], [3, ['x']], [1, ['y']]],
                   [[4, ['x']], [6, ['y']], [10, ['x', 'y']]],
                   [[3, ['y']], [9, []], [1, ['x']], [1, ['x']], [11, ['y']]]]:
        for required in [{}, {'x': 1}, {'x': 2}, {'x': 1, 'y': 1}, {'x': 2, 'y': 1}]:
            yield dict(tracks=tracks, required=required)
    names = list('abcdefghijkl')
    yield dict(tracks=[[3600, names]] * 200, required=dict.fromkeys(names, 10))
    yield dict(tracks=[[1, ['a']]] + [[3600, []]] * 198 + [[1, ['b']]],
               required={'a': 1, 'b': 1})
    for i in range(48):
        pool = names[:rng.randint(2, 8)]
        required = {name: rng.randint(1, 4) for name in pool[:rng.randint(1, len(pool))]}
        tracks = [[rng.randint(1, 6), rng.choices(pool, k=rng.randrange(6))]
                  for _ in range([6, 12, 24, 60][i % 4])]
        yield dict(tracks=tracks, required=required)
