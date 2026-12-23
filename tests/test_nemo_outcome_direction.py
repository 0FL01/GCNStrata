"""Synthetic residuals and costs only."""

import contextlib
import io
import itertools
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/nemo_bench'))
import outcome_direction as od

EFFORT = [0., 2.] + [0.] * 14


def corpus(sign=lambda project: 1, by_length=False, shape=(4, 3, 3, 2, 2, 1)):
    """Coordinate 0 follows the later cost (or only the length of the thought)."""
    rng = random.Random(3)
    rows = []
    for project, prompts in enumerate(shape):
        for prompt in range(prompts):
            offset = [rng.gauss(0, 9) for _ in range(16)]
            for arm in ('stock', 'stock', 'min_p'):
                think = rng.randint(200, 2000)
                quick = -math.log(think) if by_length else rng.gauss(0, 1)
                mean = [a + rng.gauss(0, .1) for a in offset]
                mean[0] += 5 * sign(project) * quick
                rows.append(dict(project=f'p{project}', prompt=prompt, arm=arm, think=think, rows=100,
                                 cost=think + 4000 * math.exp(-.5 * quick), mean=mean))
    return rows


def load(rows):
    return od.load([json.dumps(row) for row in rows])[0]


class OutcomeDirectionTests(unittest.TestCase):
    def setUp(self):
        for name, value in (('WIDTH', 16), ('DRAWS', 499)):
            change = patch.object(od, name, value)
            change.start()
            self.addCleanup(change.stop)

    def fit(self, rows):
        return od.fit(load(rows), od.DRAWS)

    def test_shared_direction(self):
        rows = corpus()
        report = self.fit(rows)
        self.assertTrue(report['pass'], report)
        self.assertEqual((report['prompts'], report['responses'], report['exchangeable_prompts'],
                          report['distinct_residuals']), (15, 45, 15, 45))
        self.assertLessEqual(report['saving'], report['saving_best_possible'] + 1e-9)
        v, about = od.direction(load(rows), EFFORT)
        self.assertAlmostEqual(math.sqrt(od.dot(v, v)), 2)
        self.assertGreater(v[0], 1.9)  # toward the cheaper outcome
        self.assertLess(abs(about['cosine_to_shipped']), .3)
        with self.assertRaises(ValueError):
            od.direction(load(rows), EFFORT, 'absent')

    def test_direction_that_does_not_transfer(self):
        report = self.fit(corpus(sign=lambda project: (-1) ** project))
        self.assertFalse(report['pass'], report)
        self.assertGreater(report['p'], .05)
        self.assertLess(report['positive_projects'], 5)

    def test_length_alone_is_not_an_outcome(self):
        report = self.fit(corpus(by_length=True))
        self.assertFalse(report['pass'], report)
        self.assertEqual(report['p'], 1)
        self.assertAlmostEqual(report['saving'], 0)

    def test_withheld_project_cannot_reach_training(self):
        rows = corpus()
        rng = random.Random(5)
        outcomes, everything = [], []
        for row in rows:
            changed = row
            if row['project'] == 'p0':
                # Large, and different by sampler and by length.
                changed = dict(row, think=row['think'] * rng.randint(2, 9),
                               cost=row['cost'] * (900 if row['arm'] == 'min_p' else rng.randint(20, 40)))
            outcomes.append(changed)
            if row['project'] == 'p0':
                changed = dict(changed, mean=[a + rng.gauss(70 * (row['arm'] == 'min_p'), 50) for a in row['mean']])
            everything.append(changed)
        before, after = load(rows), load(everything)
        self.assertEqual(od.direction(before, EFFORT, 'p0'), od.direction(after, EFFORT, 'p0'))
        self.assertNotEqual(od.direction(before, EFFORT, 'p1'), od.direction(after, EFFORT, 'p1'))
        # Its predictions need its residuals, never its outcomes.
        first, second = od.crossfit(before)[0], od.crossfit(load(outcomes))[0]
        held = [i for i, r in enumerate(before) if r.project == 'p0']
        self.assertEqual([first[i] for i in held], [second[i] for i in held])
        self.assertNotEqual(first, second)

    def test_prediction_is_along_the_written_vector(self):
        rows = corpus()
        responses = load(rows)
        guess = od.crossfit(responses)[0]
        for project in ('p0', 'p5'):
            v = od.direction(responses, EFFORT, project)[0]
            train = [r for r in responses if r.project != project]
            raw = [od.dot(od.learn(train)[0], column) for column in zip(*(r.shift for r in train))]
            size = math.sqrt(od.dot(raw, raw))
            base, retry = [i for i, r in enumerate(responses) if r.project == project and r.arm == 'stock'][:2]
            along = [od.dot(v, responses[i].shift) * size / 2 for i in (base, retry)]
            self.assertAlmostEqual(guess[base] - guess[retry], along[0] - along[1])

    def test_exchange_equals_refitting(self):
        rows = corpus(shape=(2, 2, 1))
        scores = []
        for swaps in itertools.product((0, 1), repeat=5):
            mixed = [dict(row) for row in rows]
            for prompt, swap in enumerate(swaps):
                if swap:
                    a, b = mixed[3 * prompt:3 * prompt + 2]
                    a['mean'], b['mean'] = b['mean'], a['mean']
            guess, goals, *_ = od.crossfit(load(mixed))
            scores.append(od.dot(guess, goals))
        p = sum(score >= scores[0] - 1e-9 for score in scores) / 32
        self.assertEqual(self.fit(rows)['p'], p)

    def test_equal_residuals(self):
        rows = corpus()
        for i in range(0, len(rows), 3):
            rows[i + 1]['mean'] = rows[i]['mean']
        report = self.fit(rows)
        self.assertEqual((report['p'], report['exchangeable_prompts'], report['distinct_residuals']), (1, 0, 30))
        self.assertFalse(report['pass'])
        backwards = [row for i in range(0, len(rows), 3) for row in rows[i:i + 3][::-1]]
        self.assertAlmostEqual(self.fit(backwards)['saving'], report['saving'])
        for i in range(0, len(rows), 3):  # also across samplers, up to rounding
            rows[i + 2]['mean'] = [a * (1 + 1e-9) for a in rows[i]['mean']]
        report = self.fit(rows)
        self.assertEqual((report['p'], report['distinct_residuals']), (1, 15))
        self.assertAlmostEqual(report['saving'], 0)

    def test_inputs(self):
        rows = corpus()
        zeros = [0] * 15
        for change in (dict(rows=99), dict(rows='100'), dict(rows=100.), dict(think=150), dict(think=True),
                       dict(think=300.5), dict(cost=1), dict(cost=math.inf), dict(cost=math.nan), dict(cost='9999'),
                       dict(arm='other'), dict(arm='min_p'), dict(project=None), dict(mean=zeros),
                       *(dict(mean=[*zeros, v]) for v in (math.nan, math.inf, 1e39, 10 ** 400, True, '1', None))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                load([rows[0] | change, *rows[1:]])
        load([rows[0] | dict(mean=[*zeros, 1]), *rows[1:]])  # integers are numbers
        short = [json.dumps(row | dict(rows=31)) for row in rows[:3]] + [json.dumps(row) for row in rows[3:]]
        responses, dropped = od.load(short)
        self.assertEqual((len(responses), dropped), (42, 1))

    def test_files(self):
        self.assertEqual(od.pack([1, -2] + [0] * 14), bytes.fromhex('0000803f000000c0') + bytes(56))
        self.assertEqual(od.unpack(od.pack(EFFORT)), tuple(EFFORT))
        for data in (bytes(63), bytes(68), bytes(60) + bytes.fromhex('0000c07f')):
            with self.assertRaises(ValueError):
                od.unpack(data)
        with tempfile.TemporaryDirectory() as tmp:
            source, steering, out = (Path(tmp) / name for name in ('rows', 'steering', 'out'))
            steering.write_bytes(od.pack(EFFORT))

            def run(rows):
                source.write_text('\n'.join(map(json.dumps, rows)))
                argv = ['fit', str(source), '--steering', str(steering), '--out', str(out), '--without', 'p0']
                with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    return od.main()

            self.assertEqual(run(corpus(by_length=True)), 1)
            self.assertFalse(out.exists())
            self.assertEqual(run(corpus()), 0)
            expected = od.direction(load(corpus()), EFFORT, 'p0')[0]
            self.assertEqual(out.read_bytes(), od.pack(expected))
            self.assertEqual(Path(f'{out}.minus').read_bytes(), od.pack([-a for a in expected]))
            with self.assertRaises(SystemExit):  # never overwrites
                run(corpus())


if __name__ == '__main__':
    unittest.main()
