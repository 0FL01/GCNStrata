"""Sweep report multiplicities; maintenance acts as an overriding sentinel."""
from collections import Counter, defaultdict


def expected(req):
    start, end = req['window']
    events = defaultdict(Counter)
    events[end] = Counter()
    rows = req['reports'] + [[None, a, b] for a, b in req['maintenance']]
    for key, a, b in rows:
        a, b = max(a, start), min(b, end)
        if a < b:
            events[a][key] += 1
            events[b][key] -= 1

    active = Counter()
    previous = start
    run = best = None
    outage = missing = 0
    for time in sorted(events):
        deficit = 0 if None in active else req['quorum'] - len(active)
        if deficit > 0 and previous < time:
            if run is None:
                run = previous
            outage += time - previous
            missing += (time - previous) * deficit
            if best is None or time - run > best[1] - best[0]:
                best = [run, time]
        else:
            run = None
        active += events[time]  # Counter addition drops keys returning to zero.
        previous = time
    return dict(outage_ms=outage, missing_replica_ms=missing, longest=best)


def cases(rng):
    limit = 10**16
    for reports, maintenance in [
        ([], []),
        ([['a', 0, 5], ['b', 25, 30]], [[1, 4], [26, 29]]),
        ([['a', 0, 30]] * 128, []),
        ([['a', 1, 23], ['a', 8, 12], ['b', 12, 24]], [[13, 14]]),
        ([['a', 5, 15], ['b', 15, 25], ['c', 0, 30]], []),
        ([['a', 10, 20], ['b', 10, 20]], [[11, 19]]),
        ([['a', 6, 9], ['b', 9, 12], ['c', 12, 15]], [[15, 16]]),
        ([], [[0, 30]] * 128),
        ([], [[14, 16], [13, 15], [16, 17], [14, 15]]),
    ]:
        for quorum in (1, 2, 3):
            yield dict(window=[5, 25], quorum=quorum, reports=reports, maintenance=maintenance)
    yield dict(window=[0, limit], quorum=16, reports=[['a', 1, limit]],
               maintenance=[[limit - 2, limit - 1]])
    yield dict(window=[limit - 1, limit], quorum=1, reports=[], maintenance=[])
    yield dict(window=[0, 256], quorum=1, reports=[['a', i, i + 1] for i in range(0, 256, 2)],
               maintenance=[[i, i + 1] for i in range(1, 256, 2)])

    for i in range(48):
        scale = rng.choice([1, 10**11])
        base = rng.choice([0, limit - 100 * scale])

        def interval(width):
            left = rng.randrange(100)
            right = min(100, left + rng.randint(1, width))
            return [base + scale * left, base + scale * right]

        replicas = rng.choice([2, 5, 16])
        reports = [[str(rng.randrange(replicas)), *interval(20)]
                   for _ in range(rng.choice([8, 32, 96]))]
        reports.extend(rng.sample(reports, len(reports) // 3))
        rng.shuffle(reports)
        yield dict(window=[base + 10 * scale, base + 90 * scale],
                   quorum=rng.randint(1, replicas), reports=reports,
                   maintenance=[interval(6) for _ in range(i % 9)])
