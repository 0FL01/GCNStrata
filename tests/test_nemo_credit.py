"""CPU checks of the t2-credit learner with invented outcomes and a fake pipe."""

import contextlib
import io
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/nemo_oracle'))
import credit

IDENTITY = dict(basis='b', base='z', engine='e')
OPEN, CLOSE, TOOLS = CONTROLS = (40, 41, 42)

# log P = -2n + late*(v0 - v0^2): the exact score of direction 0 is late.
# D and J hash the whole history and the gate, like the native digests.
ENGINE = '''#!/usr/bin/env python3
import hashlib, os, struct, sys
env = {k: v for k, v in os.environ.items() if k.startswith('NEMO_')}
assert (env['NEMO_RAM_MIB'], env['NEMO_LOCK_EMBED'], env['NEMO_MTP'], env['NEMO_STATE_TEST']) == ('32768', '1', '1', '1')
assert sys.argv[2] == '500000' and not {'OPERATOR_SECRET', 'NEMO_CHUNK'} & set(os.environ)
profile = env['NEMO_PROFILE']
assert ('NEMO_CREDIT_LAB' in env) == (profile == 't2-credit')
assert ('NEMO_CREDIT_SCORE' in env) == (profile == 't2-credit')
print('READY', profile, 'mi50 h5mx1', flush=True)
gate, tokens, calls = [1.0, 0.0, 0.0], [], 0
digest = lambda *x: hashlib.sha256(repr(x).encode()).hexdigest()
for line in sys.stdin:
    cmd, *args = line.split()
    v = gate[0] * gate[2] * SENSITIVE
    if cmd == 'Q': break
    if cmd in ('GA', 'GV'):
        data = open(args[1], 'rb').read()
        assert hashlib.sha256(data).hexdigest() == args[0]
        loaded = struct.unpack('<3074f', data)
        if cmd == 'GA': tokens = []
        else: assert loaded[0] == gate[0] == 0
        gate = loaded
        print('OK', len(tokens), flush=True)
    if cmd == 'P':
        tokens = list(map(int, args))
        print('MORE 1', flush=True)
    if cmd == 'C': print('OK', len(tokens), flush=True)
    if cmd == 'S':
        tokens.append(50 + int(digest(args, len(tokens), v)[:4], 16) % 40)
        print('T', tokens[-1], flush=True)
    if cmd == 'D': print(digest(tokens, v, gate[:3] if gate[0] and any(gate[1:]) else ''), flush=True)
    if cmd == 'J': print(digest(tokens, v), flush=True)
    if cmd == 'GS':
        calls += 1
        if calls == FAIL: sys.exit(1)
        n, late, age, old = len(args) - 1, 0, 0, len(tokens)
        tokens += map(int, args[1:])
        for i, t in enumerate(tokens):
            age = 1 if t == 40 else age + 1 if age and t not in (41, 42, 2) else 0
            late += i >= old and age > 64
        print('G', n, repr(-2.0 * n + late * (v - v * v)), late, 0.0, float(late), flush=True)
'''


def rollout(project, root, name, *, won=False, turns=1, checks=None, **fields):
    checks = checks or [None] * (turns - 1) + [1 if won else None]
    row = dict(schema=credit.SCHEMA, split='train', project=project, root=root, rollout=name, stamp='s',
               policy='t2', sampling=[1, 1, 0, 0], budget_s=900, elapsed_s=800, checks0=0, forced=0,
               delivered=won, durable=won, identity=IDENTITY, tokens=name, opening=root, draws=name,
               turns=[dict(start_s=100 * i, checks=checks[i]) for i in range(turns)])
    return row | fields


def scored(row, *scores):
    row['scored'] = [dict(n=10, late=5, logp=-1.0, score=list(s), second=[-x * x for x in s]) for s in scores]
    return row


def world(reverse=()):
    """Two rollouts per root; the one that moved along +x delivers."""
    rows = []
    for p in range(3):
        for r in range(2):
            sign = -1 if (p, r) in reverse else 1
            for name, x in (('a', 1.0), ('b', -1.0)):
                rows.append(scored(rollout(f'p{p}', f'p{p}r{r}', name, won=x * sign > 0),
                                   (x, 0.2 * (-1) ** r)))
    return rows


class Learner(unittest.TestCase):
    def close(self, got, want):
        self.assertEqual([len(x) for x in got], [len(x) for x in want])
        for a, b in zip(got, want):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y)

    def test_credit_by_hand(self):
        a = rollout('p', 'r', 'a', won=True, turns=2, checks=[0.5, 1])
        b = rollout('p', 'r', 'b', turns=2)
        self.close([credit.episode(a)[1], credit.episode(b)[1]],
                   [[1.5 - 800 / 900, 1.25 - 700 / 900], [-1, -800 / 900]])
        # Turn 1 of a stands on half the checks. b never got there, so its best
        # state (the start) is the reference. Time already spent is neutral.
        first = 1.5 - 800 / 900 + 1
        self.close(credit.advantages([a, b]), [[first, 1.25 - 700 / 900 + 1], [-first, -first]])
        # A copied prefix is state, not a decision of this rollout.
        states, rest = credit.episode(a | dict(forced=1))
        self.assertEqual(states, [(0.5, 100)])
        self.assertAlmostEqual(rest[0], 1.25 - 700 / 900)

    def test_faster_verified_delivery_wins(self):
        # Both pass everything; first correct code at about the same time.
        def run(name, correct, elapsed):
            row = rollout('p', 'r', name, won=True, turns=3, checks=[None, 1, None], elapsed_s=elapsed)
            for turn, start in zip(row['turns'], (0, correct - 50, correct)):
                turn['start_s'] = start
            return row
        slow, fast = credit.advantages([run('a', 146, 412.95), run('b', 151, 323.86)])
        gap = (412.95 - 323.86) / 900
        self.close([slow, fast], [[-gap, -gap, -gap - 5 / 900], [gap, gap, gap + 5 / 900]])

    def test_only_verified_success_earns_speed(self):
        def value(**fields):
            return credit.episode(rollout('p', 'r', 'a', **fields))[1][0]
        # Same outcome and time: turn count is irrelevant.
        self.assertAlmostEqual(value(won=True), value(won=True, turns=5))
        # Quitting early costs the same as the deadline, and less than any win.
        self.assertEqual(value(elapsed_s=30), value(elapsed_s=900))
        self.assertLess(value(elapsed_s=30), value(won=True, elapsed_s=900))
        self.assertLess(value(checks=[1], durable=True, elapsed_s=30), value(won=True, elapsed_s=900))
        # A patch that later regressed earns nothing.
        self.assertAlmostEqual(value(turns=2, checks=[1, 0]), value(turns=2))
        with self.assertRaisesRegex(SystemExit, 'final revision'):
            credit.check_outcome(rollout('p', 'r', 'a', won=True, turns=2, checks=[1, 0.9]), 'train')

    def test_recovers_direction(self):
        w, sham, report = credit.fit(world())
        self.assertGreater(w[0], 0)
        self.assertGreater(w[0], 10 * abs(w[1]))
        self.assertLessEqual(math.hypot(*w), credit.CAP + 1e-12)
        self.assertLessEqual(report['kl_per_trajectory']['learned'], credit.KL + 1e-12)
        metric = credit.damped(report['fisher'])
        self.assertAlmostEqual(credit.dot(sham, credit.matvec(metric, w)), 0)
        self.assertAlmostEqual(credit.dot(sham, credit.matvec(metric, sham)),
                               credit.dot(w, credit.matvec(metric, w)))
        cv = report['heldout']
        self.assertGreater(cv['value'], 0)
        self.assertEqual((cv['p'], cv['smallest_p']), (1 / 32, 1 / 32))
        self.assertTrue(report['supported'])
        self.assertGreater(report['signal'], 2)
        self.assertEqual(report['roots_with_delivery_contrast'], 6)
        self.assertAlmostEqual(sum(report['predicted'].values()), credit.dot(w, report['gradient']))

    def test_inconsistent_projects_are_not_supported(self):
        # One project of three disagrees: a candidate is still written, but at
        # least two of the 32 root flips score as well as the data.
        w, _, report = credit.fit(world(reverse={(0, 0), (0, 1)}))
        self.assertGreater(w[0], 0)
        self.assertGreaterEqual(report['heldout']['p'], 2 / 32)
        self.assertFalse(report['supported'])

    def test_refuses(self):
        rows = world()
        same = [r | dict(delivered=True, durable=True, turns=[dict(start_s=0, checks=1)]) for r in rows]
        off_policy = [scored(rollout('p', 'r', name, won=name == 'a', turns=40), *[(1.0, 1.0)] * 40) for name in 'ab']
        for bad, message in ((same, 'no outcome contrast'), (rows[1:], 'at least two'),
                             ([rows[0] | dict(stamp='other')] + rows[1:], 'epochs'),
                             ([rows[0] | dict(opening='other')] + rows[1:], 'first prompt'),
                             ([rows[0] | dict(draws='b')] + rows[1:], 'same draws'),
                             (off_policy, 'not sampled from the replayed policy')):
            with self.subTest(message=message), self.assertRaisesRegex(SystemExit, message):
                credit.fit(bad)

    def test_compare(self):
        rows = [rollout(f'h{p}', f'h{p}', arm, won=arm == 'learned', policy=arm, split='heldout')
                for p in range(5) for arm in ('learned', 't2')]
        out = credit.compare(rows, 'learned', 't2')
        self.assertEqual((out['a']['delivered'], out['b']['delivered']), (5, 0))
        self.assertAlmostEqual(out['a']['delivered_per_hour'], 4.5)
        self.assertEqual(out['delivery'], dict(difference=1.0, p=1 / 32))
        with self.assertRaisesRegex(SystemExit, 'used for training'):
            credit.compare(rows, 'learned', 't2', ['h0'])


class Rows(unittest.TestCase):
    def test_steered_ages(self):
        # Ages: [THINK] itself is 1, so 64 more rows pass before the first 65.
        self.assertEqual(credit.steered([1, OPEN], [7] * 66, CONTROLS), [63, 64, 65])
        self.assertEqual(credit.steered([1], [OPEN] + [7] * 65, CONTROLS), [64, 65])
        self.assertEqual(credit.steered([OPEN] + [7] * 90, [7, 7, CLOSE, 7], CONTROLS), [0, 1])
        self.assertEqual(credit.steered([OPEN] + [7] * 90 + [TOOLS], [7] * 90, CONTROLS), [])
        self.assertEqual(credit.steered([OPEN] + [7] * 90 + [2, OPEN], [7] * 64, CONTROLS), [63])

    def test_spread(self):
        rows = [dict(project=p, root=r, rollout=n) for p, r, n in
                (('p', 'r1', 'a'), ('p', 'r1', 'b'), ('p', 'r2', 'a'), ('q', 'r3', 'a'))]
        self.assertEqual(credit.spread(rows, 3), [rows[0], rows[3], rows[2]])

    def test_prompt_delta(self):
        turns = [dict(prompt=[1, 2], output=[3, 4]), dict(prompt=dict(keep=3, ids=[9]), output=[5])]
        self.assertEqual(list(credit.sampled(dict(turns=turns, forced=0))), [([1, 2], [3, 4]), ([1, 2, 3, 9], [5])])
        self.assertEqual(list(credit.sampled(dict(turns=turns, forced=1))), [([1, 2, 3, 9], [5])])
        turns[1]['prompt']['keep'] = 5
        with self.assertRaises(SystemExit):
            list(credit.sampled(dict(turns=turns, forced=0)))


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.steer = self.root / 'axis'
        self.steer.write_bytes(struct.pack('<9216f', *([1.0] * 3072 + [0.0] * 6144)))
        self.engine = self.root / 'engine'
        self.fake()
        for p in (patch.object(credit, 'controls', lambda model: CONTROLS),
                  patch.dict(os.environ, OPERATOR_SECRET='x', NEMO_CHUNK='1')):
            p.start()
            self.addCleanup(p.stop)

    def fake(self, sensitive=1, fail=0):
        self.engine.write_text(ENGINE.replace('SENSITIVE', str(sensitive)).replace('FAIL', str(fail)))
        self.engine.chmod(0o700)

    def save(self, rows, name='train.jsonl', mode=0o600):
        path = self.root / name
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        path.chmod(mode)
        return str(path)

    def rows(self):
        """A short first request without steered rows, then one long thought."""
        rows = []
        for name, won, n in (('a', True, 1200), ('b', False, 600)):
            row = rollout('p', 'r', name, won=won, turns=2)
            row['turns'][0].update(prompt=[1, OPEN], output=[7] * 30 + [TOOLS, 9])
            row['turns'][1].update(prompt=dict(keep=33, ids=[9, OPEN]), output=[8] * n + [CLOSE, 2])
            rows.append(row)
        return rows

    def args(self, **fields):
        return SimpleNamespace(**dict(dict(engine=str(self.engine), model='mock', steer=str(self.steer), base=None,
                                           basis=str(self.root / 'basis'), reference=str(self.root / 'ref'),
                                           features=2, blocks=16, seed=1), **fields))

    def run_quiet(self, command, args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            command(args)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(lines[-1]['event'], 'done')
        return lines

    def basis(self, train):
        return self.run_quiet(credit.basis_command, self.args(rollouts=train, out=str(self.root / 'basis')))

    def test_calibration_reuses_only_disabled_axes(self):
        train = self.save(self.rows())
        files = [self.root / name for name in ('separate', 'shared')]
        for i, path in enumerate(files):
            args = self.args(rollouts=train, out=str(path), features=8, shared=bool(i))
            self.run_quiet(credit.basis_command, args)
        self.assertEqual(files[0].read_bytes(), files[1].read_bytes())

    def test_price_matches_suffixes_and_probes(self):
        train = self.save(self.rows())
        self.basis(train)
        prices = []
        for mode in ('scalar', 'batch', 'check'):
            dest = self.root / mode
            with patch.dict(os.environ, NEMO_CREDIT_SCORE=mode):
                out = self.run_quiet(credit.price_command, self.args(rollouts=train, out=str(dest)))
            r = json.loads(dest.read_bytes())
            self.assertEqual(out[-1]['scorer'], mode)
            self.assertEqual(r['slopes'], out[-1]['slopes'])
            self.assertTrue(any(r['slopes']))
            self.assertTrue(any(t['rows'] == 960 for t in r['prices']))
            prices.append([{k: v for k, v in t.items() if not k.endswith('_s')} for t in r['prices']])
        self.assertEqual(prices[0], prices[1])
        self.assertEqual(prices[0], prices[2])

    def test_lab_only_scorer(self):
        with patch.dict(os.environ, NEMO_CREDIT_SCORE='unknown'):
            with self.assertRaisesRegex(SystemExit, 'unknown credit head'):
                credit.score_mode()
        for mode in ('scalar', 'batch', 'check'):
            with patch.dict(os.environ, NEMO_CREDIT_SCORE=mode):
                self.assertEqual(credit.score_mode(), mode)
                with credit.Native(self.args(), 't2'):
                    pass
                with credit.Native(self.args()):
                    pass

    def test_zero_gate_and_move(self):
        self.assertEqual(len(credit.ZERO), 12296)
        self.assertEqual(credit.unpack(credit.ZERO), (1, 0, [0] * 3072))
        basis = dict(vectors=credit.directions(self.steer, 1, 3), mean=[2.0, 0.0, 0.0], sd=[4.0, 1.0, 1.0])
        self.assertEqual(basis['vectors'][0], [1.0] * 3072)
        self.assertEqual(credit.move(credit.ZERO, basis, [0, 0, 0]), credit.ZERO)
        limit, offset, v = credit.unpack(credit.move(credit.ZERO, basis, [0.5, 0, 0]))
        self.assertEqual((limit, offset, v), (1, -0.25, [0.125] * 3072))

    def test_rejects(self):
        good = rollout('p', 'r', 'a')
        self.assertEqual(len(credit.load_rollouts(self.save([good]), 'train')), 1)
        for bad in (dict(split='heldout'), dict(sampling=[1, 1, 0, 0.005]), dict(forced=1), dict(checks0=2),
                    dict(delivered=None), dict(elapsed_s=-1), dict(durable=True), dict(delivered=True, elapsed_s=901)):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                credit.load_rollouts(self.save([good | bad]), 'train')
        with self.assertRaises(SystemExit):
            credit.load_rollouts(self.save([good, good]), 'train')
        with self.assertRaises(SystemExit):
            credit.load_rollouts(self.save([good], mode=0o644), 'train')

    def test_basis_and_parity_use_late_rows(self):
        train = self.save(self.rows())
        done = self.basis(train)[-1]
        # 1137 and 537 steered rows; tails under 64 rows are dropped.
        self.assertEqual((done['rows'], done['mean'], done['sd']), (1137 + 512, [0, 0], [1, 1]))
        blocks = json.loads((self.root / 'basis').read_text())['blocks']
        self.assertEqual({turn for _, turn, *_ in blocks}, {1})
        self.run_quiet(credit.reference_command, self.args(rollouts=train, out=str(self.root / 'ref')))
        lines = self.run_quiet(credit.parity_command, self.args(rollouts=train))
        self.assertAlmostEqual(lines[-1]['sensitivity'][0]['slope'], 256)
        self.assertAlmostEqual(lines[-1]['sensitivity'][0]['half_step_slope'], 256)
        self.assertTrue(lines[-1]['same_engine'])
        # A gate that only changes the digest recipe must not pass.
        self.fake(sensitive=0)
        with self.assertRaisesRegex(SystemExit, 'every hidden row unchanged'):
            self.run_quiet(credit.parity_command, self.args(rollouts=train))
        short = self.rows()
        for row in short:
            row['turns'].pop()
            row.update(durable=False)
        with self.assertRaisesRegex(SystemExit, 'only 0 steered rows'):
            self.basis(self.save(short))

    def test_replay_to_gate(self):
        rows, out = self.rows(), str(self.root / 'scores')
        train = self.save(rows)
        self.basis(train)
        replay = self.args(rollouts=train, out=out)
        # Die in the third arm of the second rollout, then resume.
        self.fake(fail=2 * 5 + 2 * 2 + 1)
        with self.assertRaisesRegex(SystemExit, 'GS: EOF'):
            self.run_quiet(credit.replay_command, replay)
        self.assertEqual(len(credit.read_lines(out)), 1)
        partial = json.loads(credit.read_private(out + '.partial'))
        self.assertEqual(len(partial['results']), 2)
        # The fake's identity is its file hash: restore those exact bytes.
        self.fake()
        text = Path(out).read_text()
        engine = credit.sha(self.engine.read_bytes())
        old = partial['identity']['engine']
        with self.assertRaisesRegex(SystemExit, 'another basis, gate or engine'):
            self.run_quiet(credit.replay_command, replay)
        credit.save(out, text.replace(old, engine).encode())
        credit.save(out + '.partial', json.dumps(partial).replace(old, engine).encode())
        lines = self.run_quiet(credit.replay_command, replay)
        progress = [x for x in lines if x['event'] == 'progress']
        self.assertEqual((progress[0]['arm'], progress[-1]['done']), (3, progress[-1]['total']))
        self.assertFalse(os.path.exists(out + '.partial'))

        scores = credit.read_lines(out)
        self.assertEqual([r['rollout'] for r in scores], ['a', 'b'])
        self.assertEqual(os.stat(out).st_mode & 0o777, 0o600)
        self.assertNotIn('"output"', Path(out).read_text())
        short, long = scores[0]['scored']
        self.assertEqual((short['late'], short['score']), (0, [0, 0]))
        self.assertEqual((long['n'], long['late'], long['logp']), (1202, 1137, -2404))
        self.assertAlmostEqual(long['score'][0], 1137)
        self.assertAlmostEqual(abs(long['score'][1]), 1137)
        self.assertAlmostEqual(long['second'][0], -2 * 1137)

        # A regrade is picked up without an engine; changed IDs are refused.
        rows[0]['elapsed_s'] = 500
        self.save(rows)
        with patch.object(credit, 'Native', side_effect=AssertionError):
            self.run_quiet(credit.replay_command, replay)
        self.assertEqual(credit.read_lines(out)[0]['elapsed_s'], 500)

        fit = self.root / 'fit'
        report = self.run_quiet(credit.fit_command, self.args(scores=out, out=str(fit), seed=0))[-1]
        self.assertIsNone(report['heldout'])       # one project cannot support itself
        self.assertFalse(report['supported'])
        self.assertGreater(report['learned'][0], 0)
        for name in ('learned', 'sham'):
            data = (fit / f'{name}.gate').read_bytes()
            self.assertEqual(credit.sha(data), report[f'{name}_sha256'])
            self.assertNotEqual(data, credit.ZERO)

        rows[0]['turns'][1]['output'][5] = 9
        self.save(rows)
        with self.assertRaisesRegex(SystemExit, 'IDs changed'):
            self.run_quiet(credit.replay_command, replay)
        rows[0]['policy'] = 'f' * 64
        self.save(rows)
        with self.assertRaisesRegex(SystemExit, 'different gate'):
            self.run_quiet(credit.replay_command, replay)


if __name__ == '__main__':
    unittest.main()
