"""Gate fitting on synthetic policies with a known answer. No model, no recorded runs."""

import importlib.util
import json
import random
import unittest
from pathlib import Path

path = Path(__file__).resolve().parents[1] / 'tools/nemo_bench/gate_fit.py'
spec = importlib.util.spec_from_file_location('gate_fit', path)
gate_fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate_fit)

EPS = 0.25


def runs(cost, shift=0.0, seed=7, verified=lambda i: True):
    """Each thought draws x ~ N(shift, 1) per weight; a policy at w claims N(w, 1)."""
    rng = random.Random(seed)
    lines = []
    for i in range(40):
        draws = [[rng.gauss(shift, 1) for _ in range(2)] for _ in range(8)]
        thoughts = []
        for k, x in enumerate(draws):
            def loss(j, w):  # the other weight stays at zero
                return 10 + (x[j] - w) ** 2 / 2 + x[1 - j] ** 2 / 2
            thoughts.append([10.0 * k, loss(0, 0), loss(0, -EPS), loss(0, EPS), loss(1, -EPS), loss(1, EPS)])
        lines.append(json.dumps(dict(project=f'p{i % 8}', policy='t2', verified=verified(i), horizon=600,
                                     seconds=cost(draws, rng), thoughts=thoughts)))
    return gate_fit.load(lines)


class GateFitTests(unittest.TestCase):
    def test_finds_the_weight_that_saves_time(self):
        out = gate_fit.fit(runs(lambda draws, rng: 300 - 20 * sum(x[0] for x in draws) + rng.gauss(0, 5)), EPS)
        self.assertEqual(out['decision'], 'move')
        self.assertGreater(out['weights'][0], 0)
        self.assertLess(abs(out['weights'][1]), 0.7 * out['weights'][0])
        self.assertGreater(out['predicted_gain'], out['noise_gain'])
        self.assertEqual((out['runs'], out['projects'], out['thoughts']), (40, 8, 320))

    def test_sign_follows_the_outcome(self):
        out = gate_fit.fit(runs(lambda draws, rng: 300 + 20 * sum(x[1] for x in draws) + rng.gauss(0, 5)), EPS)
        self.assertEqual(out['decision'], 'move')
        self.assertLess(out['weights'][1], 0)

    def test_equal_outcomes_keep_the_weights(self):
        out = gate_fit.fit(runs(lambda draws, rng: 300.0), EPS, at=(0.5, -0.5))
        self.assertTrue(out['decision'].startswith('keep'))
        self.assertEqual(out['weights'], [0.5, -0.5])

    def test_rejects_tapes_of_another_policy(self):
        out = gate_fit.fit(runs(lambda draws, rng: 300 - 20 * sum(x[0] for x in draws), shift=1.0), EPS)
        self.assertTrue(out['decision'].startswith('invalid'))
        self.assertEqual(out['weights'], [0.0, 0.0])

    def test_failure_costs_the_horizon(self):
        # A fast unverified run is not a fast run, and thoughts after the end do not count.
        data = runs(lambda draws, rng: 35.0, verified=lambda i: i % 2 == 0)
        self.assertEqual({run['cost'] for run in data}, {35.0, 600})
        self.assertEqual(gate_fit.fit(data, EPS)['thoughts'], 20 * 4 + 20 * 8)

    def test_needs_enough_runs_of_one_policy(self):
        data = runs(lambda draws, rng: 300.0)
        with self.assertRaises(ValueError):
            gate_fit.fit(data[:15], EPS)
        run = dict(project='a', verified=True, seconds=1, horizon=2, thoughts=[])
        with self.assertRaises(ValueError):
            gate_fit.load([json.dumps(dict(run, policy=x)) for x in ('t1', 't2')])


if __name__ == '__main__':
    unittest.main()
