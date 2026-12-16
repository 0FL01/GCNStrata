"""Binary search the first feasible time over the full acceptance history."""


def expected(req):
    history = {}
    result = []
    window = req['window_ms']
    for t, tenant, charge in req['calls']:
        past = history.setdefault(tenant, [])
        low, high = 0, window
        while low < high:
            mid = (low + high) // 2
            total = sum(n for at, n in past if at > t + mid - window)
            if total + charge > req['limit']:
                low = mid + 1
            else:
                high = mid
        if low == 0:
            past.append((t, charge))
        result.append(low)
    return result


def cases(rng):
    yield dict(limit=5, window_ms=7, calls=[[0,'a',5],[7,'a',5],[7,'a',1]])
    yield dict(limit=9, window_ms=6, calls=[[0,'x',2],[0,'x',4],[1,'x',3],[1,'x',6],[1,'x',7]])
    yield dict(limit=8, window_ms=10, calls=[[1,'b',6],[2,'b',4],[3,'b',2],[4,'b',1]])
    yield dict(limit=3, window_ms=10**12, calls=[[10**16,'a',3],[10**16+1,'a',1]])
    yield dict(limit=1, window_ms=1, calls=[[t//3,'x',1] for t in range(500)])
    for _ in range(45):
        limit, window = rng.randint(1, 25), rng.randint(1, 12)
        calls = []
        t = 0
        for _ in range(rng.randint(10, 40)):
            t += rng.choice([0, 0, 1, 2, window])
            calls.append([t, rng.choice(['a', 'a', 'A', 'b']), rng.randint(1, limit)])
        yield dict(limit=limit, window_ms=window, calls=calls)
