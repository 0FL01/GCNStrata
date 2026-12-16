"""Sort the union of per-team marginal bids, using integer cross products."""
from functools import cmp_to_key


def compare(a, b):
    return a[0] * b[1] - b[0] * a[1] or (a[2] > b[2]) - (a[2] < b[2])


def expected(req):
    slots = req['slots']
    bids = []
    grants = {}
    for t in req['teams']:
        grants[t['id']] = 0
        for i in range(min(slots, t['limit'] - t['busy'])):
            bids.append((t['busy'] + i + 1, t['weight'], t['id']))
    for _, _, team in sorted(bids, key=cmp_to_key(compare))[:slots]:
        grants[team] += 1
    return dict(grants=grants, unused=max(0, slots - len(bids)))


def cases(rng):
    yield dict(slots=9, teams=[])
    big = 10**18
    for n in (1, 2, 9):
        yield dict(slots=n, teams=[dict(id='aa', weight=big - 1, busy=0, limit=big),
                                   dict(id='ab', weight=big, busy=0, limit=big)])
    yield dict(slots=1, teams=[dict(id='a', weight=1, busy=big - 1, limit=big),
                               dict(id='b', weight=1, busy=big - 2, limit=big)])
    for slots in [0, 500, *range(1, 45)]:
        teams = []
        for name in rng.sample(['a', 'aa', 'ab', 'b', 'c', 'd', 'y', 'z'], rng.randint(2, 8)):
            busy = rng.randrange(10)
            teams.append(dict(id=name, busy=busy, limit=busy + rng.randrange(15), weight=rng.randint(1, 7)))
        yield dict(slots=slots, teams=teams)
