"""CPU checks of per-thought random write credit with invented IDs and outcomes."""

import contextlib
import io
import itertools
import json
import math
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
import credit_option as option
from test_nemo_credit import CLOSE, CONTROLS, OPEN, TOOLS, rollout


def with_options(row, *found):
    """found: (turn, sign, x), each with later sampled IDs."""
    row.update(policy=f"{row['root']}/{row['rollout']}", strength=0.5, options=[
        dict(turn=t, opening=100 * i, sign=s, after=5, x=x) for i, (t, s, x) in enumerate(found)])
    return row


def world(reverse=()):
    """The rollout whose signs follow x[0] wins; its sibling does the opposite."""
    rows = []
    for p in range(2):
        for name, side in (('a', 1), ('b', -1)):
            won = (side > 0) != (p in reverse)
            rows.append(with_options(rollout(f'p{p}', f'r{p}', name, won=won, turns=4),
                                     *[(t, side * x, [float(x)]) for t, x in enumerate((1, -1, 1, -1))]))
    return rows


class Policy(unittest.TestCase):
    def test_file_and_prf(self):
        salt = bytes(range(16))
        # Reference SipHash-2-4 vector, also asserted when the engine compiles.
        self.assertEqual(option.prf(salt, 0x0706050403020100), 0x93f5f5799a932462)
        data = option.pack(0.5, salt)
        self.assertEqual((len(data), option.unpack(data)), (32, (0.5, salt)))
        for bad in (data[:-1], data + b'0', b'X' + data[1:], data[:12] + b'\1' + data[13:],
                    data[:8] + struct.pack('<f', math.nan) + data[12:], data[:8] + struct.pack('<f', -0.0) + data[12:]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                option.unpack(bad)
        signs = [option.sign(salt, i) for i in range(1000)]
        self.assertEqual(set(signs), {-1, 1})
        self.assertLess(abs(sum(signs)), 200)


class Actions(unittest.TestCase):
    def found(self, *turns):
        row = rollout('p', 'r', 'a', turns=len(turns))
        for turn, (prompt, output) in zip(row['turns'], turns):
            turn.update(prompt=prompt, output=output)
        return [x for *_, x in option.actions(row, CONTROLS)]

    def test_keys(self):
        first = ([1, OPEN], [7] * 70 + [CLOSE, TOOLS, 9, 2])
        self.assertEqual(self.found(first, (dict(keep=76, ids=[9, OPEN]), [8] * 70 + [CLOSE, 2])), [[1], [77]])
        # [THINK] has age 1, so 64 more rows make the first steered one.
        self.assertEqual(self.found(([1, OPEN], [7] * 63 + [CLOSE])), [[]])
        self.assertEqual(self.found(([1, OPEN], [7] * 64)), [[1]])
        self.assertEqual(self.found(([1, OPEN] + [7] * 60, [7] * 4 + [CLOSE, OPEN] + [8] * 64)), [[1, 67]])
        moved = dict(keep=1, ids=[5, OPEN] + [7] * 70 + [CLOSE, 9, OPEN])
        with self.assertRaisesRegex(SystemExit, 'moved or rewritten'):
            self.found(first, (moved, [8] * 70))
        with self.assertRaisesRegex(SystemExit, 'moved or rewritten'):
            self.found(([1, OPEN] + [7] * 64, [7]))
        # A retry of the same prompt would reuse the random sign.
        with self.assertRaisesRegex(SystemExit, 'used twice'):
            self.found(first, ([1, OPEN], [7] * 70 + [CLOSE, 2]))


class Learner(unittest.TestCase):
    def test_gradient_is_unbiased(self):
        # Two thoughts; the second one's input and value depend on the first.
        def episode(name, first, second):
            checks = [0.5 if first > 0 else None, 1 if first > 0 and second > 0 else None]
            return with_options(rollout('p', 'r', name, won=first > 0 and second > 0, turns=2, checks=checks),
                                (0, first, [1.0]), (1, second, [2.0 if first > 0 else -1.0]))

        def value(theta):
            total = 0
            for first, second in itertools.product((1, -1), repeat=2):
                row = episode('a', first, second)
                chance = math.prod(1 / (1 + math.exp(-o['sign'] * theta * o['x'][0])) for o in row['options'])
                total += chance * credit.episode(row)[1][0]
            return total

        estimates = []
        for a in itertools.product((1, -1), repeat=2):
            for b in itertools.product((1, -1), repeat=2):
                items = option.pushes([episode('a', *a), episode('b', *b)])
                estimates.append(sum(push * o['x'][0] for _, o, _, push in items))
        h = 1e-4
        self.assertGreater(value(h) - value(-h), 0)
        self.assertAlmostEqual(sum(estimates) / 16, (value(h) - value(-h)) / (2 * h), places=6)

    def test_gradient_matches_finite_differences(self):
        items = option.pushes(world(reverse=(1,)))
        f, _, _ = option.features([o['x'] + [i * i, 1.0] for i, (_, o, *_) in enumerate(items)])

        def objective(theta):
            return sum(2 * push * o['sign'] * -math.log1p(math.exp(-o['sign'] * option.inner(theta, x)))
                       for (_, o, _, push), x in zip(items, f))

        for j in range(4):
            step = [1e-4 * (i == j) for i in range(4)]
            numeric = (objective(step) - objective([-x for x in step])) / 2e-4
            self.assertAlmostEqual(sum(push * x[j] for (*_, push), x in zip(items, f)), numeric, places=6)

    def test_last_row_has_no_effect(self):
        rows = world()
        rows[0]['options'][3]['after'] = 0      # last ID of the rollout
        rows[0]['options'][1]['after'] = 0      # later turns still read it
        self.assertEqual(len(option.pushes(rows)), 15)

    def test_fit(self):
        offset, v, report = option.fit(world())
        self.assertAlmostEqual(offset, 0)
        self.assertGreater(v[0], 0)
        self.assertEqual((report['actions'], report['roots'], report['propensity']), (16, 2, 0.5))
        self.assertAlmostEqual(report['average']['gradient'], 0)
        self.assertGreater(report['average']['null_sd'], 0)
        self.assertLessEqual(report['kl_per_trajectory'], credit.KL + 1e-9)
        self.assertLessEqual(report['rms_logit'], credit.CAP + 1e-9)
        self.assertLess(report['cross_project']['p'], 0.02)
        self.assertTrue(report['supported'])

    def test_disagreeing_projects(self):
        rows = world(reverse=(1,))
        with self.assertRaisesRegex(SystemExit, 'cancel exactly'):
            option.fit(rows, draws=9)
        for row in rows[2:]:        # a stronger effect in the second project
            row['elapsed_s'] = 400
        report = option.fit(rows, draws=99)[2]
        self.assertLess(report['cross_project']['value'], 0)
        self.assertFalse(report['supported'])

    def test_conditioning_separates_state_from_shift(self):
        report = option.conditioning(world())
        for fold in report['projects'].values():
            state = fold['state']
            self.assertEqual((fold['actions'], fold['constant']['gain']), (8, 0))
            self.assertGreater(min(state['outcome'], state['speed'], state['within'], state['null_sd']), 0)
            self.assertAlmostEqual(state['gain'], state['outcome'] + state['speed'])
            self.assertAlmostEqual(state['gain'], state['within'])      # its mean logit is 0 here
        self.assertAlmostEqual(report['mean']['joint']['gain'], report['mean']['state']['gain'])

        # +1 helps in every state: the state part must find nothing.
        rows = [with_options(rollout(f'p{p}', f'r{p}', name, won=side > 0, turns=4),
                             *[(t, side, [float(x)]) for t, x in enumerate((1, -1, 3, 2))])
                for p in range(2) for name, side in (('a', 1), ('b', -1))]
        for fold in option.conditioning(rows)['projects'].values():
            self.assertGreater(fold['constant']['gain'], 0)
            self.assertAlmostEqual(fold['constant']['within'], 0)
            self.assertEqual(fold['state']['gain'], 0)
            self.assertAlmostEqual(fold['joint']['gain'], fold['constant']['gain'])

        rows = world(reverse=(1,))
        self.assertLess(option.conditioning(rows)['mean']['state']['gain'], 0)
        self.assertIsNone(option.conditioning(rows[:2]))

    def test_held_out_project_fits_nothing(self):
        before = option.conditioning(world())['projects']['p1']
        rows = world()
        for i, row in enumerate(rows[2:]):
            row.update(elapsed_s=400 + i, delivered=False)
            for o in row['options']:
                o.update(x=[1000 * o['x'][0]], sign=1)
        after = option.conditioning(rows)['projects']['p1']
        self.assertNotEqual(before['state']['gain'], after['state']['gain'])
        for kind in ('constant', 'state', 'joint'):
            self.assertEqual(before[kind]['train'], after[kind]['train'])
            self.assertLessEqual(after[kind]['train']['kl'], credit.KL + 1e-9)
            self.assertLessEqual(after[kind]['train']['rms'], credit.CAP + 1e-9)
            # Even far outside the training range.
            self.assertLessEqual(after[kind]['held']['largest'], after[kind]['train']['largest'])

    def test_barely_moving_feature_stays_small(self):
        # In p0 the second feature copies the first at 1e-9 of its size; in p1
        # it is large and opposite. Plain whitening would follow it.
        rows = world()
        for i, row in enumerate(rows):
            for o in row['options']:
                o['x'].append((1e-9 if i < 2 else -1.0) * o['x'][0])
        for fold in option.conditioning(rows)['projects'].values():
            self.assertGreater(fold['state']['gain'], 0)
        # Features that never move give no state policy, and no error.
        for row in rows:
            for o in row['options']:
                o['x'] = [0.1, 0.3]
        report = option.conditioning(rows)
        self.assertEqual(report['mean']['state']['gain'], 0)
        # Nor does a project without a single action.
        for row in rows[:2]:
            row['options'] = []
        self.assertIsNone(option.conditioning(rows)['mean'])

    def test_refuses(self):
        rows = world()
        for bad, message in (([rows[0] | dict(policy=rows[1]['policy'])] + rows[1:], 'own salt'),
                             ([rows[0] | dict(strength=0.25)] + rows[1:], 'mixed'),
                             ([r | dict(options=[]) for r in rows], 'no outcome contrast'),
                             (rows[1:], 'at least two')):
            with self.subTest(message=message), self.assertRaisesRegex(SystemExit, message):
                option.fit(bad)


class Fake:
    """Replays GO from the IDs and the installed policy."""
    flip = 1

    def __init__(self, args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def install(self, data):
        self.salt = option.unpack(data)[1]

    def prompt(self, ids):
        self.tokens = ids

    def call(self, line, kind):
        command, *output = line.split()
        assert command == 'GO' and kind == ('O',)
        output = list(map(int, output))
        found = option.thoughts(self.tokens + output, len(self.tokens), CONTROLS)
        reply = ['O', len(output), len(credit.steered(self.tokens, output, CONTROLS)), len(found)]
        for opening in found:
            reply += [opening, self.flip * option.sign(self.salt, opening),
                      struct.pack('>3072f', *[opening + 0.5] * 3072).hex()]
        return list(map(str, reply))

    def state(self):
        return ['d' * 64, 'e' * 64]


class Commands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # The first signs differ, so the two outcomes cannot cancel exactly.
        salts = [bytes(16)]
        salts.append(next(bytes([i]) * 16 for i in range(1, 256)
                          if option.sign(bytes([i]) * 16, 1) != option.sign(salts[0], 1)))
        self.rows = []
        for name, salt in zip('ab', salts):
            data = option.pack(0.5, salt)
            (self.root / f'{credit.sha(data)}.option').write_bytes(data)
            row = rollout('p', 'r', name, won=name == 'a', turns=2, policy=credit.sha(data))
            row['live_dj'] = ['d' * 64, 'e' * 64]
            n = 70 if name == 'a' else 71
            row['turns'][0].update(prompt=[1, OPEN], output=[7] * n + [CLOSE, TOOLS, 9, 2])
            row['turns'][1].update(prompt=dict(keep=n + 6, ids=[9, OPEN]), output=[8] * 70 + [CLOSE, 2])
            self.rows.append(row)
        self.save()
        for name in ('engine', 'steer'):
            (self.root / name).write_text(name)
        self.args = SimpleNamespace(rollouts=str(self.root / 'train'), model='mock', policies=str(self.root),
                                    engine=str(self.root / 'engine'), steer=str(self.root / 'steer'),
                                    out=str(self.root / 'options'))
        for p in (patch.object(credit, 'controls', lambda model: CONTROLS), patch.object(credit, 'Native', Fake)):
            p.start()
            self.addCleanup(p.stop)

    def save(self):
        credit.save(self.root / 'train', b''.join(credit.canonical(r) + b'\n' for r in self.rows))

    def run_quiet(self, command, args=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            command(args or self.args)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_policy_command(self):
        args = SimpleNamespace(out=str(self.root / 'new'), strength=0.5)
        first, second = (self.run_quiet(option.policy_command, args)[-1] for _ in range(2))
        self.assertNotEqual(first['sha256'], second['sha256'])
        data = Path(first['path']).read_bytes()
        self.assertEqual((credit.sha(data), option.unpack(data)[0]), (first['sha256'], 0.5))

    def test_audit_reports_every_rollout(self):
        self.rows[1]['turns'][1]['prompt'] = [1, OPEN]
        self.save()
        lines = self.run_quiet(option.audit_command)
        self.assertEqual([x.get('usable') for x in lines[:2]], [True, False])
        self.assertEqual((lines[0]['actions'], lines[-1]['refused']), (2, 1))

    def test_capture_and_fit(self):
        lines = self.run_quiet(option.capture_command)
        self.assertEqual((lines[-1]['actions'], lines[-1]['captured_now']), (4, 2))
        self.assertLess(max(len(json.dumps(x)) for x in lines), 1000)   # no features on stdout
        self.assertEqual(os.stat(self.args.out).st_mode & 0o777, 0o600)
        stored = credit.read_lines(self.args.out)
        self.assertNotIn('output', stored[0]['turns'][0])
        self.assertEqual([(o['turn'], o['opening'], o['after']) for o in stored[0]['options']], [(0, 1, 10), (1, 77, 8)])

        # New grades need no engine; changed IDs are refused.
        self.rows[0]['elapsed_s'] = 500
        self.save()
        with patch.object(credit, 'Native', side_effect=AssertionError):
            self.run_quiet(option.capture_command)
        self.assertEqual(credit.read_lines(self.args.out)[0]['elapsed_s'], 500)

        args = SimpleNamespace(options=self.args.out, out=str(self.root / 'candidate'), draws=19)
        report = self.run_quiet(option.fit_command, args)[-1]
        self.assertIsNone(report['cross_project'])      # one project cannot support itself
        self.assertIsNone(report['conditioning'])
        self.assertFalse(report['supported'])
        self.assertNotIn('v', report)
        self.assertEqual(len(json.loads(credit.read_private(args.out))['v']), 3072)

        self.rows[0]['turns'][0]['output'][3] = 6
        self.save()
        with self.assertRaisesRegex(SystemExit, 'IDs changed'):
            self.run_quiet(option.capture_command)

    def test_refuse_drift_even_on_resume(self):
        self.run_quiet(option.capture_command)
        self.rows[0]['live_dj'][1] = 'a' * 64
        self.save()
        with self.assertRaisesRegex(SystemExit, 'differs from live'):
            self.run_quiet(option.capture_command)

    def test_native_must_follow_the_policy(self):
        with patch.object(Fake, 'flip', -1), self.assertRaisesRegex(SystemExit, 'disagree on a sign'):
            self.run_quiet(option.capture_command)
        self.assertFalse(os.path.exists(self.args.out))


if __name__ == '__main__':
    unittest.main()
