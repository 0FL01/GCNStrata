"""Find each threshold by walking the empirical cumulative distribution."""
from collections import Counter


def expected(req):
    samples = req['samples_ms']
    cumulative = []
    seen = 0
    for value, frequency in sorted(Counter(samples).items()):
        seen += frequency
        cumulative.append((value, seen))
    return [next((value for value, n in cumulative if 100 * n >= p * len(samples)), None)
            for p in req['percentiles']]


def cases(rng):
    for samples in ([], [0], [10**12, 0], [5] * 500, [2, 1, 1, 2, 3], list(range(499, -1, -1))):
        yield dict(samples_ms=samples, percentiles=[100, 1, 50, 99, 80, 5, 95, 50])
    yield dict(samples_ms=[], percentiles=[])
    for start in range(1, 101, 20):
        yield dict(samples_ms=list(range(100)), percentiles=list(range(start, start + 20)))
    for size in (3, 4, 7, 10, 19, 20, 25, 50, 99, 101, 199, 499):
        for ceiling in (4, 10**12):
            yield dict(samples_ms=[rng.randint(0, ceiling) for _ in range(size)],
                       percentiles=[1, 50, 90, 95, 99, 100] + rng.sample(range(1, 101), 14))
