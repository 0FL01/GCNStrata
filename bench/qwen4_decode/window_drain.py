"""Reduce a private STRATA_NUMERIC_WINDOWS log. Host timings only, no raw rows."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
import re

from window_service import quantiles, report, require


# Same one-based points as SwiftEarly::DrainTrace. 'joined' is an upper
# bound, not an assertion that the device was busy until drain returned.
POINTS = ('none', 'launch', 'submitted', 'finish', 'commit', 'stage', 'staged', 'join', 'joined')


def measure(row, sample):
    t, a, emitted, wall, verify, commit, draft = row
    ready, launch, submitted, finish, entry, stage, staged, join, joined, publish, published, drained = sample
    require(entry and verify*1000 <= entry < (verify+commit+2)*1000, 'commit outside window')
    require(bool(launch) == bool(ready) and ready in (0, 2, 3, 4, 5, 6, 7, 8), 'invalid ready point')
    require(all(bool(x) == bool(launch) for x in (submitted, finish, join, joined)), 'partial PP0')
    require(all(bool(x) == bool(stage) for x in (staged, publish, published, drained)), 'partial PP3')
    require(not launch or (t >= 4 and a < 2 and finish < (verify+1)*1000), 'invalid provisional launch')
    require(not ready or sample[ready], 'missing ready milestone')
    stamps = [v for v in sample[1:] if v]
    require(stamps == sorted(stamps) and stamps[-1] < (verify+commit+2)*1000, 'unordered milestones')
    # Differences are host intervals, not additive GPU components. In
    # particular PP3's submitted-to-publish slack includes the PP0 join.
    return dict(ready=ready, staged=bool(stage), width=t, emitted=emitted,
                wall=wall, verify_commit=verify+commit, commit=commit, draft=draft,
                pp0_submit=(submitted-launch)/1000, pp0_drain=(joined-join)/1000,
                pp0_slack=(join-submitted)/1000, finish_to_join=(join-finish)/1000,
                pp3_stage=(staged-stage)/1000, pp3_slack=(publish-staged)/1000,
                pp3_publish=(published-publish)/1000, pp3_drain=(drained-published)/1000,
                concurrent_slack=(join-staged)/1000 if stage and join else 0)


def summarize(rows):
    def cost(group):
        n = len(group)
        g = sum(x['emitted'] for x in group)
        result = dict(windows=n, generated=g)
        for k in ('wall', 'verify_commit', 'commit', 'draft', 'pp0_submit', 'pp0_slack',
                  'finish_to_join', 'pp0_drain', 'pp3_stage', 'pp3_slack', 'pp3_publish',
                  'pp3_drain', 'concurrent_slack'):
            vals = [x[k] for x in group]
            result[k] = dict(total_us=round(sum(vals), 3), us=quantiles(vals))
        result['wall_us_per_generated'] = round(result['wall']['total_us']/g, 3) if g else None
        return result

    def split(key):
        return {k: cost([r for r in rows if key(r) == k]) for k in sorted(set(map(key, rows)))}

    return dict(all=cost(rows), first_ready=split(lambda r: POINTS[r['ready']]),
                staged=cost([r for r in rows if r['staged']]),
                by_width=split(lambda r: r['width']),
                # Separate the PP0 sync floor from windows still incomplete
                # at join entry; PP3-only controls do not have a PP0 wait.
                path=split(lambda r: ('no_pp0' if not r['ready'] else
                                      'pending' if r['ready'] == 8 else 'ready') +
                           ('_pp3' if r['staged'] else '_no_pp3')))


class Observer:
    def __init__(self):
        self.batches = deque()
        self.groups = {}
        self.counts = Counter()

    def feed(self, line):
        if re.search(r'\bSPAN24 ', line):
            self.batches.append(([], {}))
        elif re.search(r'\bWIN24 ', line):
            require(self.batches and (not self.batches[-1][0] or self.batches[-1][0][-1]), 'missing drain')
            self.batches[-1][0].append(None)
        elif re.search(r'\bDRAIN24 ', line):
            m = re.search(r'\bDRAIN24 ((?:\d+ ){12}\d+)\s*$', line)
            require(m and self.batches, 'invalid drain')
            index, *sample = map(int, m[1].split())
            rows = self.batches[-1][0]
            require(index == len(rows) and rows and rows[-1] is None, 'duplicate or misordered drain')
            rows[-1] = sample
        elif re.search(r'\bSWIFT_(?:CYCLE|EARLY) (?:active|predrain|appended)=', line):
            require(self.batches, 'orphan counters')
            stats = self.batches[-1][1]
            for k, v in re.findall(r'(\w+)=(\d+)', line):
                require(k not in stats, 'duplicate counter')
                stats[k] = int(v)

    def add(self, header, rows):
        samples, stats = self.batches.popleft()
        require(len(samples) == len(rows) and all(samples), 'missing samples')
        data = [measure(r, s) for r, s in zip(rows, samples)]
        require(stats.get('active') == stats.get('join') == 1 and stats.get('bad') == 0, 'inactive Swift')
        require(stats.get('launches') == stats.get('ready') == sum(bool(r['ready']) for r in data), 'PP0 count')
        require(stats.get('predrain') == sum(0 < r['ready'] <= 3 for r in data), 'finish count')
        require(stats.get('appended') == sum(r['staged'] for r in data), 'PP3 count')
        # Bucket by native emitted count, not HTTP total or inferred content.
        group = 'short' if header[3] < 6144 else 'cap_6144_6151' if header[3] <= 6151 else 'longer'
        self.groups.setdefault(group, []).extend(data)
        self.counts[group] += 1

    def summary(self):
        require(self.groups and not self.batches, 'missing or unmatched legs')
        return {k: dict(legs=self.counts[k], **summarize(rows)) for k, rows in self.groups.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(report(parser.parse_args().folder, Observer()), indent=2))
