"""CPU checks of the cross-fitted baseline with invented outcomes."""

import contextlib
import copy
import io
import itertools
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'tools/nemo_oracle')]
import credit
import credit_baseline as baseline
import credit_option as option
from test_nemo_credit import rollout
from test_nemo_credit_option import with_options, world


def pairs(x, projects=4):
    """Every project delivers twice, after 300 and 700 s of 900. x(side) gives
    the states of the fast (+1) and the slow (-1) rollout's thoughts."""
    return [with_options(rollout(f'p{p}', f'r{p}', name, won=True, elapsed_s=500 - 200 * side),
                         *[(0, 1, [float(a)]) for a in x(side)])
            for p in range(projects) for name, side in (('a', 1), ('b', -1))]


class Unbiased(unittest.TestCase):
    def test_exact_expectation_with_endogenous_length(self):
        # p0: the first sign decides whether a second turn and thought exist.
        def long(name, first, second):
            won = first > 0 and second > 0
            checks = [0.5, 1 if won else None] if first > 0 else [None]
            found = [(0, first, [1.0])] + [(1, second, [2.0])] * (first > 0)
            return with_options(rollout('p0', 'r0', name, won=won, turns=len(checks), checks=checks,
                                        elapsed_s=600 if name == 'a' else 750), *found)

        # The others deliver faster after +1; their outcomes fit p0's baseline.
        def short(p, name, sign):
            return with_options(rollout(f'p{p}', f'r{p}', name, won=True, elapsed_s=400 + 50 * p - 100 * sign),
                                (0, sign, [1.0 + p]))

        two = list(itertools.product((1, -1), repeat=2))
        names, count, different = ('p0', 'p1', 'p2'), 0, 0
        mean = {kind: dict.fromkeys(names, 0.0) for kind in ('current', 'new', 'leaky')}
        for a, b, c, d in itertools.product(two, repeat=4):
            rows = [long('a', *a), long('b', *b), *[short(p, n, s) for p, x in ((1, c), (2, d)) for n, s in zip('ab', x)]]
            now, new = option.pushes(rows), baseline.corrected(rows)
            # The number of thoughts is caused by the first sign: a wrong baseline.
            leaky = baseline.subtract(now, [len(row['options']) for row, *_ in now])
            for kind, items in (('current', now), ('new', new), ('leaky', leaky)):
                for row, o, _, push in items:
                    mean[kind][row['project']] += push * o['x'][0]
            different += any(abs(x[3] - y[3]) > 1e-3 for x, y in zip(now, new))
            count += 1
        self.assertEqual(count, 256)
        self.assertGreater(different, 200)
        for name in names:
            self.assertGreater(mean['current'][name] / count, 1e-3)
            self.assertAlmostEqual(mean['new'][name] / count, mean['current'][name] / count, places=12)
        self.assertGreater(abs(mean['leaky']['p0'] - mean['current']['p0']) / count, 1e-3)

    def test_reads_the_past_only(self):
        group = [rollout('p', 'r', 'a', won=True, turns=3, checks=[0.5, None, 1]),
                 rollout('p', 'r', 'b', won=True, turns=3, checks=[None, 0.5, 1])]
        row = group[0]
        before = baseline.past(group, row, 1)
        row.update(delivered=False, durable=False, elapsed_s=899)
        row['turns'][1]['checks'] = 0.75                # after the thought of turn 1
        row['turns'][2].update(start_s=850, checks=0)
        row['turns'].append(dict(start_s=890, checks=0.25))
        self.assertEqual(baseline.past(group, row, 1), before)
        self.assertEqual(before[1], 0)                  # just reached these checks
        row['turns'][0]['checks'] = None                # but the past counts
        self.assertAlmostEqual(baseline.past(group, row, 1)[1], 100 / 900)

    def test_own_outcome_does_not_reach_own_baseline(self):
        def change(rows):
            now, new = option.pushes(rows), baseline.corrected(rows)
            return [a - b for (row, *_), a, b in zip(now, baseline.credits(now), baseline.credits(new))
                    if credit.label(row) == 'p1/r1/a']

        rows = pairs(lambda side: (1, -1))
        before = change(rows)
        self.assertGreater(abs(before[0]), 0.1)
        rows[2].update(elapsed_s=880, delivered=False)
        for a, b in zip(change(rows), before):
            self.assertAlmostEqual(a, b)
        rows[3]['elapsed_s'] = 500                      # the sibling's does
        self.assertGreater(abs(change(rows)[0] - before[0]), 0.1)

    def test_current_baseline_is_sibling_plus_spent(self):
        rows = world(projects=3)
        rows[0]['turns'][1]['checks'] = 0.5
        items = option.pushes(rows)
        for (row, o, *_), state, a in zip(items, baseline.prefixes(rows, items), baseline.credits(items)):
            self.assertAlmostEqual(credit.episode(row)[1][o['turn']] - sum(state), a)


class Variance(unittest.TestCase):
    def test_sibling_noise_by_hand(self):
        # Returns are M +- 2/9, so siblings differ by 4/9. All projects share M:
        # a=0 leaves each return minus M, a quarter of the squared advantage.
        report = baseline.variance(pairs(lambda side: (1, -1)))
        for fold in report['per_project'].values():
            self.assertEqual(fold['keeps'], dict(sibling=0, spent=1))
        prefix = report['prefix']
        self.assertAlmostEqual(prefix['ratio'], 0.25)
        self.assertAlmostEqual(prefix['worst_without_one'], 0.25)
        self.assertEqual((prefix['holds'], prefix['improved']), (True, 4))
        self.assertAlmostEqual(report['if_root_mean_known'], 0.5)
        self.assertAlmostEqual(report['effective_projects'], 4)
        # x is the same in fast and slow rollouts: nothing to add.
        self.assertAlmostEqual(report['activation']['ratio'], 0.25)

    def test_activation_that_predicts_the_return(self):
        # x tells fast from slow. Ridge on three projects leaves 1/4 of the rest.
        report = baseline.variance(pairs(lambda side: (side,)))
        self.assertAlmostEqual(report['prefix']['ratio'], 0.25)
        self.assertAlmostEqual(report['activation']['ratio'], 0.25 / 16)

    def test_keeps_siblings_when_projects_differ(self):
        # Projects are 50 s apart and siblings 10 s: pairing is the right baseline.
        rows = pairs(lambda side: (1, -1))
        for i, row in enumerate(rows):
            row['elapsed_s'] = 300 + 50 * (i // 2) + 10 * (i % 2)
        report = baseline.variance(rows)
        for fold in report['per_project'].values():
            self.assertGreater(fold['keeps']['sibling'], 0.95)
        self.assertAlmostEqual(report['prefix']['ratio'], 1, delta=0.05)

    def test_selection_reads_no_sign(self):
        rows = pairs(lambda side: (side, 2, -1))
        flipped = copy.deepcopy(rows)
        for i, row in enumerate(flipped):
            for j, o in enumerate(row['options']):
                o['sign'] = -1 if (i * j + i) % 3 else 1
        reports = [baseline.variance(x) for x in (rows, flipped)]
        for kind in ('prefix', 'activation'):
            for key in ('ratio', 'worst_without_one', 'holds', 'improved'):
                self.assertEqual(reports[0][kind][key], reports[1][kind][key])
        # The realised gradient does depend on them.
        first, second = (r['per_project']['p1']['current']['squared'] for r in reports)
        self.assertGreater(abs(first / second - 1), 0.1)


class Transfer(unittest.TestCase):
    def rows(self):
        rows = world(projects=3)
        rows[0]['options'].pop()
        for i, row in enumerate(rows):
            row['elapsed_s'] = 400 + 60 * i
        return rows

    def test_policy_is_the_learners(self):
        rows = self.rows()
        for kind in ('state', 'joint'):
            self.assertEqual(baseline.policy(option.pushes(rows), kind == 'state'), option.policies_from(rows)[kind])

    def test_current_direction_reproduces_conditioning(self):
        rows = self.rows()
        found, known = baseline.transfer(rows), option.conditioning(rows)
        for kind in ('state', 'joint'):
            self.assertGreater(abs(known['mean'][kind]['gain']), 1e-3)
            for key in ('gain', 'outcome', 'speed'):
                self.assertAlmostEqual(found[kind]['current'][key], known['mean'][kind][key])
            for direction in ('current', 'prefix'):
                part = found[kind][direction]
                self.assertAlmostEqual(sum(part['per_project'].values()), part['gain'])


class Command(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(options=str(self.root / 'options'), out=str(self.root / 'candidate'), state_only=True)

    def save(self, rows):
        for row in rows:
            row.update(state=['d', 'j'], live_dj=['d', 'j'])
            for o in row['options']:
                o['x'] = struct.pack('>f', 8 + o['x'][0]).hex() * option.WIDTH
        credit.save(self.args.options, b''.join(credit.canonical(r) + b'\n' for r in rows))

    def run_quiet(self, command, args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            command(args)
        return json.loads(out.getvalue().splitlines()[-1])

    def test_candidate_is_exportable(self):
        self.save(pairs(lambda side: (side,), projects=3))
        report = self.run_quiet(baseline.run, self.args)
        self.assertTrue(report['variance']['prefix']['holds'])
        self.assertEqual((report['executed_kind'], report['supported']), ('state', False))
        self.assertNotIn('v', report)
        self.assertEqual(os.stat(self.args.out).st_mode & 0o777, 0o600)
        candidate = json.loads(credit.read_private(self.args.out))
        logit = option.Logit(candidate['offset'], candidate['limit'], candidate['v'])
        # +1 was drawn everywhere and the fast state did better than average.
        self.assertGreater(option.score(logit, [9.0] * option.WIDTH), 0)
        self.assertLess(option.score(logit, [7.0] * option.WIDTH), 0)

        (self.root / 'base').write_bytes(option.pack(0.5, bytes(16)))
        arms = self.run_quiet(option.export_command, SimpleNamespace(
            candidate=self.args.out, base=str(self.root / 'base'), out=str(self.root / 'arms')))
        data = (self.root / 'arms' / f"{arms['learned']}.option").read_bytes()
        self.assertEqual(data[:8], option.LEARNED)
        self.assertEqual(option.read_policy(data)[2].limit, logit.limit)

    def test_refuses(self):
        self.save(pairs(lambda side: (side,), projects=2))
        with self.assertRaisesRegex(SystemExit, 'three projects'):
            self.run_quiet(baseline.run, self.args)
        self.save(pairs(lambda side: (side,), projects=3))
        worse = dict(prefix=dict(holds=False, ratio=1.1, worst_without_one=1.2, leak_z=0.0))
        with patch.object(baseline, 'variance', lambda rows: worse):
            with self.assertRaisesRegex(SystemExit, 'Keep the current estimator'):
                self.run_quiet(baseline.run, self.args)
            self.assertFalse(os.path.exists(self.args.out))
            self.args.out = None        # the report alone is always allowed
            self.assertEqual(self.run_quiet(baseline.run, self.args)['variance'], worse)


if __name__ == '__main__':
    unittest.main()
