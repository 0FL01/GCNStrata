"""Determine misses from distinct names between successive uses, without a cache."""


def expected(req):
    names = req['requests']
    previous = {}
    loads = []
    for i, name in enumerate(names):
        if name not in previous or len(set(names[previous[name] + 1:i])) >= req['slots']:
            loads.append(name)
        previous[name] = i
    return loads


def cases(rng):
    yield dict(slots=32, requests=[])
    yield dict(slots=1, requests=['a'] * 500)
    yield dict(slots=2, requests=list('abacbcacb'))
    yield dict(slots=3, requests=list('abcabdaecb'))
    yield dict(slots=2, requests=['A', 'a', 'A', 'a '] * 125)
    for slots in (1, 2, 3, 5, 16, 32):
        names = [f'model/{i}' for i in range(slots + 1)]
        yield dict(slots=slots, requests=names[:-1] * 3)
        yield dict(slots=slots, requests=names * 4)
        yield dict(slots=slots, requests=names[:-1] + names[:1] + names[-1:] + names)
        for _ in range(5):
            hot = rng.choice(names)
            requests = [rng.choice(names) if rng.randrange(3) else hot for _ in range(160)]
            yield dict(slots=slots, requests=requests)
