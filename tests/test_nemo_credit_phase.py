import sys
import unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'tools/nemo_oracle')]
import credit_option as option
import credit_phase as phase
from test_nemo_credit_option import world


def training():
    rows = world()
    for r in rows:
        r.update(state=['d', 'j'], live_dj=['d', 'j'])
        for i, t in enumerate(r['turns']):
            t.update(kit=i % 2 == 0, checks=1)
    return rows


class Phase(unittest.TestCase):
    def test_only_prior_progress(self):
        r = training()[0]
        self.assertEqual(phase.progress(r), [False, True, False, True])
        r['turns'][2]['checks'] = .9
        self.assertEqual(phase.progress(r), [False, True, False, False])
        del r['turns'][0]['kit']
        with self.assertRaises(SystemExit):
            phase.progress(r)

    def test_direction_is_not_a_reward(self):
        rows = training()
        original = phase.policy(rows)
        self.assertGreater(option.score(original, [1.]), 0)
        for r in rows:
            r['delivered'] = not r['delivered']
            r['durable'] = r['delivered']
        self.assertEqual(phase.direction(rows), [-2.])
        reverse = phase.policy(rows)
        self.assertAlmostEqual(option.score(original, [1.]), -option.score(reverse, [1.]))

    def test_no_within_rollout_contrast(self):
        rows = training()
        for r in rows:
            for t in r['turns']:
                t['kit'] = False
        with self.assertRaisesRegex(SystemExit, 'no transition'):
            phase.policy(rows)

    def test_reject_held_or_learned(self):
        rows = training()
        rows[0]['split'] = 'dev'
        with self.assertRaisesRegex(SystemExit, 'TRAIN only'):
            phase.policy(rows)
        rows[0]['split'] = 'train'
        rows[0]['options'][0]['propensity'] = .6
        with self.assertRaisesRegex(SystemExit, 'uniform exploration'):
            phase.policy(rows)
