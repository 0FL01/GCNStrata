"""CPU checks of paired one-flip credit with invented IDs, states and outcomes."""

import contextlib
import io
import json
import math
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'tools/nemo_oracle')]
import credit
import credit_option as option
import credit_pair as pair
import test_nemo_credit_option as base
from test_nemo_credit import CLOSE, CONTROLS, OPEN, rollout

WIDTH = pair.WIDTH
SALT = bytes(range(16))
_rng = random.Random(3)
GAINS = struct.unpack(f'<{WIDTH}f', struct.pack(f'<{WIDTH}f', *[_rng.uniform(0.2, 2) * _rng.choice((1, -1)) for _ in range(WIDTH)]))


def normed(b):
    """x as wide_norm makes it: RMS norm, then the gain, in FP32."""
    scale = 1 / math.sqrt(math.fsum(a * a for a in b) / WIDTH + 1e-5)
    return struct.unpack(f'>{WIDTH}f', struct.pack(f'>{WIDTH}f', *[a * scale * g for a, g in zip(b, GAINS)]))


def gauss(seed):
    rng = random.Random(seed)       # a mean square near .008, as measured: the epsilon is visible
    return [rng.gauss(0, 0.09) for _ in range(WIDTH)]


def state(ids):
    """The input of the thought whose decision row is the last ID."""
    return normed(gauss(credit.sha(credit.canonical(ids))))


HOST = r'''
#include "credit_option.hpp"
#include <cstdio>
using namespace nemo::credit_option;
int main(int argc,char** argv) {    // a policy, then rows of native FP32
    const auto p=load(argv[1]);
    if(argc!=3 || !p || !p->active()) return 1;
    std::ifstream in(argv[2],std::ios::binary);
    std::array<float,inputs> x;
    for(int i=0;in.read(reinterpret_cast<char*>(x.data()),sizeof(x));++i)
        for(int at=0;at<50;++at) std::printf("%d ",p->sign(1000*i+at,p->logit(x.data())));
}
'''


class Flip(unittest.TestCase):
    def setUp(self):
        target = gauss(0)
        near = [a + 0.05 * b for a, b in zip(target, gauss(1))]     # 1-cos is about 0.00125
        self.states = [normed(b) for b in (target, near, [-a for a in target], *map(gauss, range(2, 8)))]

    def test_only_the_target_flips(self):
        for sign in (1, -1):
            plain = option.read_policy(pair.base_policy(0.5, SALT, sign))[2]
            logit = option.read_policy(pair.flip_policy(0.5, SALT, sign, self.states[0], GAINS))[2]
            for i, x in enumerate(self.states):
                self.assertEqual(option.score(plain, x), 32 * sign)
                self.assertEqual(option.score(logit, x), -32 * sign if i == 0 else 32 * sign)
                # Whatever the position, so diverged runs keep the same signs.
                self.assertEqual({option.sign(SALT, at, 32 * sign) for at in range(500)}, {sign})

    def check(self, policy, states, sign=1, strength=0.5):
        actions = [dict(x=struct.pack(f'>{WIDTH}f', *x).hex()) for x in states]
        return pair.check('run', policy, strength, SALT, sign, actions, 0)

    def test_measured_norms(self):
        # Extremes of <x,x>/3072 on 52 real H5 states: the RMS epsilon.
        for norm in (0.9981823, 0.9991035):
            b = gauss(0)
            scale = math.sqrt(1e-5 * norm / (1 - norm) * WIDTH / math.fsum(a * a for a in b))
            x = normed([scale * a for a in b])
            self.assertAlmostEqual(math.fsum((a / g) ** 2 for a, g in zip(x, GAINS)) / WIDTH, norm, places=6)
            for sign in (1, -1):
                policy = pair.flip_policy(0.5, SALT, sign, x, GAINS)
                self.assertAlmostEqual(self.check(policy, [x, *self.states[1:]], sign), 0.99875, delta=1e-3)

    def test_a_longer_parallel_state_also_flips(self):
        # The target is not the largest u, so only the check can exclude this.
        policy = pair.flip_policy(0.5, SALT, 1, self.states[0], GAINS)
        longer = normed([3 * a for a in gauss(0)])
        self.assertEqual(option.score(option.read_policy(policy)[2], longer), -32)
        with self.assertRaisesRegex(SystemExit, 'thought 1 is on the wrong side'):
            self.check(policy, [self.states[0], longer])
        with self.assertRaisesRegex(SystemExit, 'thought 0 is on the wrong side'):
            self.check(policy, self.states[1:])
        with self.assertRaisesRegex(SystemExit, 'another strength'):
            self.check(policy, self.states, strength=0.25)

    def test_wrong_gain(self):
        with self.assertRaisesRegex(SystemExit, 'this gain'):
            pair.flip_policy(0.5, SALT, 1, self.states[0], GAINS[1:] + GAINS[:1])

    @unittest.skipUnless(shutil.which(base.CXX[0]), 'no host C++ compiler')
    def test_the_engine_header_agrees(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'host.cpp').write_text(HOST)
            (tmp / 'x').write_bytes(b''.join(struct.pack(f'={WIDTH}f', *x) for x in self.states))
            source = Path(__file__).resolve().parents[1] / 'src/nemo'
            subprocess.run([*base.CXX, '-std=c++17', '-O2', '-I', source, tmp / 'host.cpp', '-o', tmp / 'host'], check=True)
            for sign in (1, -1):
                for data, first in ((pair.base_policy(0.5, SALT, sign), sign),
                                    (pair.flip_policy(0.5, SALT, sign, self.states[0], GAINS), -sign)):
                    (tmp / 'policy').write_bytes(data)
                    run = subprocess.run([tmp / 'host', tmp / 'policy', tmp / 'x'], capture_output=True, text=True, check=True)
                    self.assertEqual(list(map(int, run.stdout.split())),
                                     [first] * 50 + [sign] * 50 * (len(self.states) - 1))


def action(turn, x):
    return dict(turn=turn, opening=100 * turn, x=x)


class Learner(unittest.TestCase):
    def test_weighting_is_unbiased(self):
        # One run with three thoughts. Averaged over the thought drawn, the
        # gradient is the sum over all of them, half of effect * x each.
        for sign in (1, -1):
            a, effects, states, total = rollout('p', 'r', 'a', won=True, turns=3), (90, -45, 60), (1.0, 2.0, -3.0), 0
            for turn, (seconds, x) in enumerate(zip(effects, states)):
                b = rollout('p', 'r', 'b', won=True, turns=3, elapsed_s=800 + sign * seconds)      # +1 saves seconds
                rows = pair.arms(a, b, action(turn, [x]), sign, 3)
                total += sum(push * o['x'][0] for _, o, _, push in option.pushes(rows)) / 3
            self.assertAlmostEqual(total, sum(s / 900 * x for s, x in zip(effects, states)) / 2)

    def test_clock_before_the_flip_cancels(self):
        for won, saved in ((True, 0), (True, 20), (False, 0)):
            a = rollout('p', 'r', 'a', won=won, turns=3)
            b = rollout('p', 'r', 'b', won=won, turns=3, elapsed_s=830 - saved)
            for turn, start in zip(b['turns'], (0, 130, 230)):
                turn['start_s'] = start
            rows = pair.arms(a, b, action(1, [1.0]), -1, 1)
            self.assertAlmostEqual(credit.advantages(rows)[1][0], saved / 900 if won else 0)

    def test_both_runs_get_the_same_time_left(self):
        # The run that began the flipped turn 10 s earlier loses its last 10 s.
        for elapsed, kept in ((885, True), (895, False)):
            early = rollout('p', 'r', 'a', won=True, turns=2, elapsed_s=elapsed)
            late = rollout('p', 'r', 'b', won=True, turns=2, elapsed_s=890)
            late['turns'][1]['start_s'] = 110
            for order in ((early, late), (late, early)):
                rows = pair.arms(*order, action(1, [1.0]), 1, 1)
                got = {row['tokens']: (row['delivered'], row['turns'][1]['checks'], row['elapsed_s']) for row in rows}
                self.assertEqual(got, dict(a=(kept, 1 if kept else None, elapsed + 10), b=(True, 1, 890)))
            self.assertEqual((early['turns'][1]['start_s'], early['turns'][1]['checks']), (100, 1))    # inputs are kept

    def study(self, slots, projects=6):
        """x says which sign delivers. A base run fails; a flip to that sign delivers."""
        rows = []
        for p in range(projects):
            sign = 1 if p % 2 else -1
            for slot, x in enumerate(slots):
                a, b = (rollout(f'p{p}', f'r{p}', name, won=won, turns=2) for name, won in (('a', False), ('b', x != sign)))
                rows += pair.arms(a, b, action(0, [float(x)]), sign, 2, slot)
        return rows

    def test_learns_which_state_wants_which_sign(self):
        logit, _, report = pair.learn(self.study((1, -1)))
        self.assertGreater(logit.v[0], 0)
        within = report['project_test']['outcome']['within']
        self.assertGreater(min(within['per_project'].values()), 0)
        self.assertEqual((report['projects'], within['p'], report['supported']), (6, 1 / 32, True))
        self.assertLessEqual(report['executed']['kl'], credit.KL + 1e-9)
        self.assertFalse(pair.learn(self.study((1, -1), 5))[2]['supported'])

    def test_one_flip_per_project_cannot_test_the_state(self):
        within = pair.learn(self.study((1,)))[2]['project_test']['outcome']['within']
        self.assertEqual((within['p'], within['smallest_p']), (1, 1))

    def test_no_contrast(self):
        a = rollout('p', 'r', 'a', turns=2)
        with self.assertRaisesRegex(SystemExit, 'no pair differs'):
            pair.learn(pair.arms(a, a, action(0, [1.0]), 1, 1))


class Fake(base.Fake):
    def call(self, line, kind):
        output = list(map(int, line.split()[1:]))
        tokens = self.tokens + output
        found = option.thoughts(tokens, len(self.tokens), CONTROLS)
        reply = ['O', len(output), len(credit.steered(self.tokens, output, CONTROLS)), len(found)]
        for opening in found:
            x = state(tokens[:opening + pair.FIRST])
            reply += [opening, option.sign(self.salt, opening, option.score(self.logit, x)), struct.pack(f'>{WIDTH}f', *x).hex()]
        return list(map(str, reply))


class Commands(unittest.TestCase):
    KEYS = ['p0/r', 'p1/r']

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        name = pair.GAIN.encode()
        header = struct.pack('<4sIQQQ', b'GGUF', 3, 1, 0, len(name)) + name + struct.pack('<IQIQ', 1, WIDTH, 0, 0)
        (self.root / 'model').write_bytes(header + bytes(-len(header) % 32) + struct.pack(f'<{WIDTH}f', *GAINS))
        for name in ('engine', 'steer'):
            (self.root / name).write_text(name)
        self.study = self.root / 'study'
        self.args = SimpleNamespace(study=str(self.study), policies=str(self.study), rollouts=str(self.root / 'train'),
                                    captures=str(self.root / 'captures'), out=str(self.root / 'candidate'),
                                    **{k: str(self.root / k) for k in ('model', 'engine', 'steer')})
        self.rows = []
        for p in (patch.object(credit, 'controls', lambda model: CONTROLS), patch.object(credit, 'Native', Fake)):
            p.start()
            self.addCleanup(p.stop)

    def quiet(self, command, args=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            command(args or self.args)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def solo(self, key, name, policy, turns=3, world=None, **fields):
        """An ordinary run: IDs follow the seeds until a sign differs; +1 saves 20 s a turn."""
        _, salt, logit = option.read_policy((self.study / f'{policy}.option').read_bytes())
        before, clock, found = [], 0, []
        for t in range(turns):
            fresh = [200 + (t == world), OPEN]
            prompt, rng = before + fresh, random.Random(f'{key}:{t}')
            head = [rng.randrange(100, 200) for _ in range(64)]
            sign = option.sign(salt, len(prompt) - 1, option.score(logit, state(prompt + head)))
            output = head + [300 + sign] * 3 + [CLOSE, 2]
            found.append(dict(prompt=dict(keep=len(before), ids=fresh) if t else fresh, output=output, start_s=clock,
                              checks=1 if t == turns - 1 else None))
            clock += 100 - 10 * sign
            before = prompt + output
        self.rows.append(rollout(*key.split('/'), name, won=True, elapsed_s=clock) |
                         dict(turns=found, policy=policy, exogenous=key, grader='g1', live_dj=['d' * 64, 'e' * 64]) | fields)
        self.save()

    def save(self):
        credit.save(self.args.rollouts, b''.join(credit.canonical(r) + b'\n' for r in self.rows))

    def start(self, turns=3):
        """Plan, base runs and flip policies."""
        lines = self.quiet(pair.plan_command, SimpleNamespace(out=str(self.study), strength=0.3, flips=2, roots=self.KEYS))
        for line in lines[:-1]:
            self.solo(line['root'], 'base', line['policy'], turns)
        self.quiet(pair.capture_command)
        return [x for x in self.quiet(pair.flip_command) if x['event'] == 'flip']

    def audit(self):
        return self.quiet(pair.audit_command)

    def test_plan_is_drawn_once(self):
        flips = self.start()
        plan = json.loads(credit.read_private(self.study / 'plan.json'))
        for row in self.rows:
            key = f"{row['project']}/{row['root']}"
            _, _, logit = option.read_policy((self.study / f"{row['policy']}.option").read_bytes())
            self.assertEqual(logit.offset, 32 * pair.base_sign(plan, key))
        self.assertEqual([(f['root'], f['slot'], f['actions']) for f in flips], [(k, s, 3) for k in self.KEYS for s in (0, 1)])
        self.assertEqual(self.quiet(pair.flip_command)[:-1], flips)         # nothing is redrawn
        with self.assertRaisesRegex(SystemExit, 'has a plan'):
            self.quiet(pair.plan_command, SimpleNamespace(out=str(self.study), strength=0.3, flips=2, roots=self.KEYS))
        # Every thought is equally likely to come first.
        drawn = [pair.targets(dict(nonce=str(i), flips=1), 'k', [dict(opening=o) for o in range(3)])[0]['opening'] for i in range(600)]
        self.assertGreater(min(drawn.count(o) for o in range(3)), 150)

    def test_study(self):
        flips = self.start()
        self.assertEqual(self.audit()[-1]['pairs'], dict(missing=4))
        with self.assertRaisesRegex(SystemExit, 'accounted for'):
            self.quiet(pair.fit_command)
        for f in flips:
            self.solo(f['root'], f"flip{f['slot']}", f['policy'])
        self.assertEqual(self.quiet(pair.capture_command)[-1]['captured_now'], 4)

        *lines, last = self.audit()
        self.assertTrue(last['fit_ready'])
        for line, f in zip(lines, flips):
            self.assertEqual((line['status'], line['turn'], line['actions']), ('pair', f['turn'], 3))
            self.assertAlmostEqual(line['speed'], 20 / 900)     # R(+1) - R(-1), whichever ran first
            self.assertAlmostEqual(line['outcome'], 0)
            self.assertEqual(*line['prefix_s'])

        report = self.quiet(pair.fit_command)[-1]
        self.assertEqual((report['status'], report['supported']), (dict(pair=4), False))    # speed alone is no support
        candidate = json.loads(credit.read_private(self.args.out))
        self.assertGreater(candidate['constant'], 0)            # +1 helps in every state
        (self.root / 'uniform').write_bytes(option.pack(0.3, SALT))
        arms = self.quiet(option.export_command, SimpleNamespace(
            candidate=self.args.out, base=str(self.root / 'uniform'), out=str(self.root / 'arms')))[-1]
        logit = option.read_policy((self.root / 'arms' / f"{arms['learned']}.option").read_bytes())[2]
        self.assertEqual((logit.offset, logit.limit), (candidate['offset'], candidate['limit']))

    def test_changed_world_may_run_again(self):
        f = self.start()[0]
        self.solo(f['root'], 'x', f['policy'], world=0)
        self.quiet(pair.capture_command)
        line = self.audit()[0]
        self.assertEqual((line['status'], line['reason']), ('prefix', ['turn 0: prompt']))
        self.solo(f['root'], 'y', f['policy'])
        self.quiet(pair.capture_command)
        line = self.audit()[0]
        self.assertEqual((line['status'], line['earlier_attempts']), ('pair', ['turn 0: prompt']))
        self.solo(f['root'], 'z', f['policy'])          # but never after a valid pair
        self.quiet(pair.capture_command)
        line = self.audit()[0]
        self.assertEqual(line['status'], 'broken')
        self.assertIn('ran again', line['reason'])

    def test_broken_pairs(self):
        f = self.start()[0]
        self.solo(f['root'], 'x', f['policy'])
        self.quiet(pair.capture_command)
        line, good = self.audit()[0], dict(self.rows[-1])
        self.assertEqual(line['status'], 'pair')
        self.assertLess(line['nearest'], 0.5)
        for change, reason in ((dict(exogenous='other'), 'another exogenous'), (dict(grader='g2'), 'another grader'),
                               (dict(live_dj=['a' * 64, 'e' * 64]), 'live D/J')):
            self.rows[-1] = good | change
            self.save()
            line = self.audit()[0]
            self.assertEqual(line['status'], 'broken')
            self.assertIn(reason, line['reason'])
        self.rows[-1] = good | dict(policy='0' * 64)        # would otherwise only look like a missing run
        self.save()
        for command in (pair.audit_command, pair.fit_command):
            with self.assertRaisesRegex(SystemExit, 'no policy of this study'):
                self.quiet(command)
        self.rows[-1] = good
        self.save()
        path = self.study / f"{f['policy']}.option"
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        self.assertIn('policy file changed', self.audit()[0]['reason'])
        path.write_bytes(data)
        self.assertEqual(self.audit()[0]['status'], 'pair')
        captures = credit.read_lines(self.args.captures)
        other = next(o for o in captures[-1]['actions'] if o['turn'] != f['turn'])
        other['sign'] = -other['sign']
        credit.save(self.args.captures, b''.join(credit.canonical(c) + b'\n' for c in captures))
        line = self.audit()[0]
        self.assertEqual(line['status'], 'broken')
        self.assertIn('exactly one', line['reason'])
        with self.assertRaisesRegex(SystemExit, 'exactly one'):
            self.quiet(pair.fit_command)

    def test_equal_ids_count_as_zero(self):
        flips = self.start()
        f = flips[0]
        self.solo(f['root'], 'x', f['policy'])
        self.quiet(pair.capture_command)
        # As if the flip had changed no ID: the base run's turns, a slower clock.
        first, last = self.rows[self.KEYS.index(f['root'])], self.rows[-1]
        last.update(turns=[dict(t) for t in first['turns']], elapsed_s=first['elapsed_s'] + 50)
        self.save()
        captures = credit.read_lines(self.args.captures)
        captures[-1]['tokens'] = credit.tags(last)['tokens']
        captures[-1]['actions'] = [o | dict(sign=-o['sign'] if o['turn'] == f['turn'] else o['sign'])
                                   for o in captures[self.KEYS.index(f['root'])]['actions']]
        credit.save(self.args.captures, b''.join(credit.canonical(c) + b'\n' for c in captures))
        line = self.audit()[0]
        self.assertEqual((line['status'], line['identical'], line['speed'], line['outcome']), ('pair', True, 0, 0))
        last['turns'][1]['checks'] = 0.5
        self.save()
        self.assertEqual(self.audit()[0]['status'], 'broken')

    def test_fewer_thoughts_than_flips(self):
        flips = self.start(turns=1)
        self.assertEqual([(f['slot'], f['actions']) for f in flips], [(0, 1), (0, 1)])
        for f in flips:
            self.solo(f['root'], 'flip', f['policy'], turns=1)
        self.quiet(pair.capture_command)
        lines = self.audit()
        self.assertEqual([x['status'] for x in lines[:-1]], ['pair', 'no thoughts'] * 2)
        self.assertTrue(lines[-1]['fit_ready'])
        self.quiet(pair.fit_command)


if __name__ == '__main__':
    unittest.main()
