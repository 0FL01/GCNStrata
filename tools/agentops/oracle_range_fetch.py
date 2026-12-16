"""Coordinate compression followed by exact partition DP."""


def expected(req):
    need, cached = req['need'], req['cached']
    points = sorted({x for pair in need + cached for x in pair})
    missing = [(a, b) for a, b in zip(points, points[1:])
               if any(l <= a < r for l, r in need)
               and not any(l <= a < r for l, r in cached)]
    best = [(0, 0, [])]
    for i, (_, end) in enumerate(missing):
        best.append(min((best[j][0] + end - start + req['fee'], best[j][1] + 1,
                         best[j][2] + [[start, end]])
                        for j, (start, _) in enumerate(missing[:i + 1])))
    cost, _, reads = best[-1]
    return dict(cost=cost, reads=reads)


def cases(rng):
    yield dict(need=[], cached=[], fee=0)
    yield dict(need=[[0, 10**12]], cached=[[3, 10**12 - 1]], fee=10)
    yield dict(need=[[8, 8], [5, 6], [6, 8], [5, 6]], cached=[[6, 6]], fee=0)
    for gap in (2, 3, 4):
        yield dict(need=[[0, 19]], cached=[[4, 4 + gap], [10, 13]], fee=3)
    for _ in range(45):
        def spans(n):
            return [[a, a + rng.randrange(13)] for a in rng.choices(range(60), k=n)]
        yield dict(need=spans(rng.randrange(1, 16)), cached=spans(rng.randrange(10)), fee=rng.randrange(7))
