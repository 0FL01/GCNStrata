"""Score reachable LOOK shadows. Supply one stderr file per independent prompt.

Each held-out prompt uses the other prompts' target CDFs only. Integrate over
20 equiprobable uniform bins (no repeated-seed training), then score both that
expectation and the original draw. Conditional on the original rollout: not
an estimate of changed downstream reachability or speed.
"""
import collections
import math
import sys

BINS = 20
K = 8


def rows(path):
    with open(path) as src:
        for line in src:
            if not line.startswith('LOOK '):
                continue
            _, at, kind, full, count, mass, actual, u, *raw = line.split()
            if len(raw) != 6*K:
                raise ValueError(f'bad LOOK row at {path}:{at}')
            yield (kind, int(full), int(count), float(mass), int(actual), float(u),
                   [list(map(float, raw[i:i+6])) for i in range(0, len(raw), 6)])


def samples(row):
    kind, full, count, mass, actual, u, items = row
    gap = items[1][0]
    # Identity residuals are frozen on proposal, not on verdict. Shrink
    # rare IDs and ask whether a different candidate has a persistent edge.
    bias = [err/(n+4) for _, n, err, *_ in items]
    alt = max(range(K), key=bias.__getitem__)
    challenger = alt if bias[alt]-bias[0] > .05 else 0
    cdf = []
    for score, *_ in items:
        cdf.append((cdf[-1] if cdf else 0.) + math.exp(-score)/mass)
    for j in range(BINS):
        a, b = j/BINS, (j+1)/BINS
        q = (a+b)/2
        rank = next((i for i, t in enumerate(cdf[:count]) if q < t), K)
        # Alternatives are draft ranks. All omitted target IDs still take
        # up space in the CDF and get zero credit for every alternative.
        credit = [max(0., min(b, hi)-max(a, lo))*BINS for *_, lo, hi in items]
        keys = [(kind, full, j, min(int(gap*2), 5)),
                (kind, full, j, rank, min(4, int(4/mass))),
                (kind, full, j, rank, min(4, int(4/mass)), challenger)]
        yield keys, credit, rank if rank < K else 0, actual if j == min(BINS-1, int(u*BINS)) else None


def evaluate(paths):
    data = [list(rows(path)) for path in paths]
    if len(paths) < 2 or not all(data):
        raise ValueError('need at least two separate nonempty LOOK traces')
    tables = [collections.defaultdict(lambda: [0.]*K) for _ in range(3)]
    skipped = collections.Counter()
    covered = collections.Counter()
    confusion = collections.Counter()
    for fold, trace in enumerate(data):
        for row in trace:
            kind, full, count, mass, actual, u, items = row
            covered[kind, full, actual] += 1
            if items[0][-1] < 0 or count < 0:
                skipped['target' if items[0][-1] < 0 else 'draft'] += 1
                continue
            for i, (*_, target, lo, hi) in enumerate(items, 1):
                confusion[i, min(9, int(target))] += 1
            for keys, credit, _, _ in samples(row):
                for table, key in zip(tables, keys):
                    for group in (-1, fold):
                        cell = table[group, key]
                        for i, x in enumerate(credit):
                            cell[i] += x
    print('unavailable (keep first):', dict(skipped))
    for kind, full in sorted({k[:2] for k in covered}):
        print(kind, 'full' if full else 'lex', 'outside, ranks 1..8:',
              [covered[kind, full, i] for i in range(K+1)])
    print('draft rank -> target absent, 1..8, 9+ (certified only)')
    for i in range(1, K+1):
        print(i, [confusion[i, j] for j in range(10)])
    total = collections.Counter()
    for fold, trace in enumerate(data):
        stats = collections.Counter()
        for row in trace:
            if row[-1][0][-1] < 0 or row[2] < 0:
                continue
            stats['parents'] += 1
            for keys, credit, rank, actual in samples(row):
                picks = [rank]
                for table, key in zip(tables, keys):
                    all_scores, holdout = table[-1, key], table[fold, key]
                    scores = [a-b for a, b in zip(all_scores, holdout)]
                    scores[0] += 2.  # require two net training hits to switch
                    picks.append(max(range(K), key=scores.__getitem__))
                stats['first'] += credit[0]/BINS
                stats['pair_ceiling'] += credit[1]/BINS
                stats['extra_ceiling'] += sum(credit[2:])/BINS
                for name, pick in zip(('cdf', 'gap', 'mass', 'history'), picks):
                    stats[name] += (credit[pick]-credit[0])/BINS
                    if actual is not None and pick:
                        stats[name+'+'] += actual == pick+1
                        stats[name+'-'] += actual == 1
        total.update(stats)
        print(fold, {k: round(v, 2) for k, v in stats.items()})
    print('total (expected deltas, actual +/-):', {k: round(v, 2) for k, v in total.items()})


if __name__ == '__main__':
    evaluate(sys.argv[1:])
