"""Build weight buckets, then peel off the largest permissible tail."""
from collections import defaultdict


def expected(req):
    buckets = defaultdict(list)
    for token, weight in enumerate(req['weights']):
        if weight > 0 and token not in req['blocked']:
            buckets[weight].append(token)
    ranked = [(w, i) for w in sorted(buckets, reverse=True) for i in buckets[w]]
    pool = ranked[:req['top_k'] or None]
    discard = sum(w for w, _ in pool) * (100 - req['p_percent']) // 100
    while pool and pool[-1][0] <= discard:
        discard -= pool.pop()[0]
    return dict(ids=[i for _, i in pool], mass=sum(w for w, _ in pool))


def cases(rng):
    for weights, blocked, k in [([], [], 0), ([0] * 256, [], 256),
                                ([1] * 256, [0, 0, 255], 101),
                                ([10**16, 10**16, 1], [], 0),
                                ([9, 3, 0, 6, 3, 2], [0, 0], 3),
                                ([2, 7, 1], [1, 0, 2], 1)]:
        for p in (1, 50, 75, 100):
            yield dict(weights=weights, blocked=blocked, top_k=k, p_percent=p)
    for _ in range(32):
        n = rng.randint(1, 256)
        ceiling = rng.choice([5, 100, 10**16])
        yield dict(weights=[rng.randint(0, ceiling) for _ in range(n)],
                   blocked=[rng.randrange(n) for _ in range(n // 3)],
                   top_k=rng.choice([0, 1, 256, rng.randint(1, n)]),
                   p_percent=rng.randint(1, 100))
