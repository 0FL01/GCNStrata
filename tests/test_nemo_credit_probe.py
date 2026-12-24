"""CPU checks of the t2-credit diagnostic with an invented loop and engine."""

import contextlib
import io
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'tools/nemo_oracle')]
import credit
import credit_probe as probe
from test_nemo_credit import CLOSE, CONTROLS, OPEN, TOOLS, rollout, scored

LONG = [7] * 600 + [CLOSE, TOOLS, 9, 2]


def world(won=True):
    """One rollout falls into a loop at turn 3, its sibling passes at turn 2."""
    loop = rollout('p', 'r', 'loop', turns=6)
    good = rollout('p', 'r', 'good', won=won, turns=3, checks=[None, 1, None])
    outputs = dict(loop=[LONG, [6] * 20 + [CLOSE, TOOLS, 8, 2]] + [LONG] * 4,
                   good=[[11] * 70 + [CLOSE, TOOLS, k, 2] for k in (21, 22, 23)])
    rows = [loop, good]
    for row in rows:
        size = 0
        for i, (turn, output) in enumerate(zip(row['turns'], outputs[row['rollout']])):
            turn.update(prompt=dict(keep=size, ids=[9, OPEN]) if i else [1, OPEN], output=output)
            size += 2 + len(output)
    scores = []
    for row, x in ((loop, [(.5, 0), (.2, 0), (2, .5), (0, 0), (0, 0), (0, 0)]), (good, [(-1, .1), (-2, .3), (-.5, 0)])):
        kept = dict(row, **credit.tags(row), identity=dict(basis='b', base=credit.sha(credit.ZERO), engine=credit.sha(b'fake-engine')))
        kept['turns'] = [dict(start_s=t['start_s'], checks=t['checks']) for t in row['turns']]
        scores.append(scored(kept, *x))
    facts = {credit.label(r): probe.study(s, credit.sampled(r), CONTROLS) for r, s in zip(rows, scores)}
    return rows, scores, facts


class Fake:
    """Zero and sham repeat the originals. Learned leaves the loop."""
    replies, broken, asked = {}, set(), {}

    def __init__(self, args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def install(self, gate):
        self.arm = {credit.ZERO: 'zero', b'learned': 'learned', b'sham': 'sham'}[gate]

    def prompt(self, ids):
        self.at, self.key = 0, tuple(ids)

    def append(self, ids, late):
        assert ids == self.replies[self.key] and late == len(credit.steered(list(self.key), ids, CONTROLS))
        return [-4.0 if self.arm == 'learned' else -1.0, late, 0.0, 0.0]

    def call(self, line, kind):
        *head, seed = line.split()
        assert head == ['S', '1', '1', '0'] and kind == ('T',)
        self.asked.setdefault((self.arm, self.key), []).append(int(seed))
        reply = [8] * 10 + [CLOSE, TOOLS, 77, 2] if self.arm == 'learned' else self.replies[self.key]
        self.at += 1
        return ['T', '99' if self.key in self.broken else str(reply[self.at - 1])]


class Probe(unittest.TestCase):
    def test_within_is_aligned(self):
        self.assertTrue(probe.within([1] + list(range(600)), list(range(5, 517))))
        self.assertFalse(probe.within([1] + list(range(600)), list(range(5, 516))))
        # The same bytes one byte later are not the same IDs.
        self.assertFalse(probe.within([256] * 600, [1] * 512))

    def test_kinds(self):
        *_, facts = world()
        loop, good = facts['p/r/loop'], facts['p/r/good']
        self.assertEqual([t['kind'] for t in loop], ['other', 'other', 'entry', 'exact', 'exact', 'exact'])
        self.assertEqual([t['kind'] for t in good], ['lead', 'gain', 'green'])
        self.assertEqual([t['again'] for t in loop], [False, False, True, True, True, True])
        self.assertEqual(probe.longest(loop), [3, 4, 5])
        # An action is new again once the checks changed.
        self.assertEqual([len(t['earlier']) for t in good], [0, 1, 0])

    def test_select(self):
        _, scores, facts = world()
        self.assertEqual(probe.select(scores, facts), {
            ('p/r/loop', 2): 'entry', ('p/r/loop', 4): 'run', ('p/r/good', 1): 'gain', ('p/r/good', 0): 'lead'})
        with self.assertRaisesRegex(SystemExit, 'back to back'):
            probe.select(scores[1:], facts)

    def test_explain(self):
        _, scores, facts = world()
        w, sham, report = credit.fit(scores)
        lines = probe.explain(scores, facts, report)
        table = {x['kind']: x for event, x in lines if event == 'table'}
        self.assertEqual(sum(x['turns'] for x in table.values()), 9)
        self.assertAlmostEqual(sum(sum(x['push'].values()) for x in table.values()), credit.dot(w, report['gradient']))
        self.assertAlmostEqual(sum(x['fisher_share'] for x in table.values()), 1)
        # The saturated copies carry no gradient however bad the outcome was.
        self.assertEqual((table['exact']['turns'], sum(table['exact']['push'].values())), (3, 0))
        self.assertLess(table['entry']['learned'][0], 0)
        self.assertGreater(table['gain']['learned'][0], 0)
        loop, = (x for event, x in lines if event == 'loop')
        self.assertEqual((loop['repeats'], loop['nats']), (3, 3))
        self.assertAlmostEqual(loop['leave']['zero'], loop['leave']['learned'])
        refit = {x['evidence']: x for event, x in lines if event == 'refit'}
        self.assertAlmostEqual(refit['full']['cosine'], 1)
        self.assertLess(refit['without copies']['entry'][0], 0)
        self.assertIsNone(refit['without p/r']['w'])
        with self.assertRaisesRegex(SystemExit, 'does not follow'):
            probe.explain(scores, facts, report | dict(learned=[-x for x in w]))

    def test_leave_is_a_mean_over_the_observed_prefixes(self):
        _, scores, facts = world()
        for turn, logp in zip(scores[0]['scored'][-3:], (-1, -2, -8)):
            turn['logp'] = logp
        lines = probe.explain(scores, facts, credit.fit(scores)[2])
        loop, = (x for event, x in lines if event == 'loop')
        self.assertAlmostEqual(loop['leave']['zero'], sum(-math.expm1(x) for x in (-1, -2, -8)) / 3)

    def test_undelivered_green_turns_have_only_a_time_offset(self):
        _, scores, facts = world(won=False)
        lines = probe.explain(scores, facts, credit.fit(scores)[2])
        green, = (x for event, x in lines if event == 'table' and x['kind'] == 'green')
        self.assertEqual((green['push']['delivery'], green['push']['checks']), (0, 0))
        self.assertNotEqual(green['push']['speed'], 0)


class Commands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.rows, scores, _ = world()
        text = {name: b''.join(credit.canonical(r) + b'\n' for r in rows)
                for name, rows in (('rollouts', self.rows), ('scores', scores))}
        report = credit.fit(scores)[2]
        report.update(scores_sha256=credit.sha(text['scores']), learned_sha256=credit.sha(b'learned'),
                      sham_sha256=credit.sha(b'sham'))
        text.update({'report.json': json.dumps(report).encode(), 'learned.gate': b'learned', 'sham.gate': b'sham'})
        for name, data in text.items():
            credit.save(root / name, data)
        credit.save(root / 'engine', b'fake-engine')
        self.args = SimpleNamespace(rollouts=str(root / 'rollouts'), scores=str(root / 'scores'), fit=str(root),
                                    model='mock', engine=str(root / 'engine'), steer='mock', limit=700)
        Fake.replies = {tuple(p): o for r in self.rows for p, o in credit.sampled(r)}
        Fake.broken, Fake.asked = set(), {}
        for p in (patch.object(credit, 'controls', lambda model: CONTROLS), patch.object(credit, 'Native', Fake)):
            p.start()
            self.addCleanup(p.stop)

    def run_quiet(self, command):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            command(self.args)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_explain_needs_no_engine(self):
        lines = self.run_quiet(probe.explain_command)
        self.assertEqual((lines[-1]['event'], sum(x['event'] == 'would_redraw' for x in lines)), ('done', 4))
        self.assertEqual(Fake.asked, {})

    def test_redraw(self):
        prompts = [tuple(p) for p, _ in credit.sampled(self.rows[0])]
        lines = self.run_quiet(probe.redraw_command)
        entry = {x['arm']: x for x in lines if x.get('role') == 'entry'}
        self.assertTrue(entry['zero']['valid'] and entry['zero']['copies_prompt'])
        self.assertIsNone(entry['zero']['diverged_at'])
        self.assertEqual((entry['learned']['diverged_at'], entry['learned']['change']), (0, -3))
        self.assertEqual((entry['learned']['repeats_action'], entry['sham']['repeats_action']), (False, True))
        rng = random.Random('D13:loop:3')
        stream = [rng.getrandbits(63) for _ in LONG]
        self.assertEqual(Fake.asked['zero', prompts[2]], stream)
        self.assertEqual(Fake.asked['learned', prompts[2]], stream[:14])
        done = lines[-1]
        self.assertEqual((done['refused'], done['change']['learned']['loop'], done['change']['sham']['useful']),
                         (0, dict(turns=2, nats=-6), dict(turns=2, nats=0)))

    def test_refuse_changed_outcome_or_binary(self):
        Path(self.args.engine).write_bytes(b'different engine')
        with self.assertRaisesRegex(SystemExit, 'scored engine'):
            self.run_quiet(probe.redraw_command)
        self.rows[0]['turns'][0]['checks'] = .25
        Path(self.args.rollouts).write_bytes(b''.join(credit.canonical(r) + b'\n' for r in self.rows))
        with self.assertRaisesRegex(SystemExit, 'outcomes changed'):
            self.run_quiet(probe.explain_command)
        self.assertFalse(Fake.asked)

    def test_unreproduced_turns_are_not_interpreted(self):
        prompts = [tuple(p) for p, _ in credit.sampled(self.rows[0])]
        Fake.broken = {prompts[2]}
        lines = self.run_quiet(probe.redraw_command)
        self.assertEqual(lines[-1]['refused'], 1)
        self.assertNotIn(('learned', prompts[2]), Fake.asked)
        self.assertIn(('learned', prompts[4]), Fake.asked)
        Fake.broken = set(Fake.replies)
        with self.assertRaisesRegex(SystemExit, 'no original draw'):
            self.run_quiet(probe.redraw_command)


if __name__ == '__main__':
    unittest.main()
