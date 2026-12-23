"""Synthetic sessions, residuals and replies only."""

import base64
import contextlib
import io
import json
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/nemo_bench'))
import hindsight as hs

C = hs.Controls(eos=2, think=34, tools=9, args=32, result=7, request=3)
WIDTH = 8


def call(*content, thought=60, result=()):
    return [34, *[50] * thought, 35, 9, 60, 32, *content, 2, 7, *result, 8]


def session():
    """100+k in a result is evidence, 200+k in a later turn relies on it."""
    return [1, 3, 40, 4,
            *call(result=[101]),            # 0: reads what 2 needs
            *call(result=[102]),            # 1: a check
            *call(201, result=[103]),       # 2: works on it
            *call(result=[102]),            # 3: the same check again
            34, *[50] * 70, 35, 202, 203, 2]  # 4: the answer relies on the check and the work


class Tape:
    """In place of Reader: IDs that rely on evidence out of the context cost 20 nats more."""

    def __init__(self):
        self.prompts = []

    def read(self, ids, spans):
        self.prompts.append(ids)

        def nats(i):
            return 20.5 if 200 <= ids[i] < 300 and ids[i] - 100 not in ids[:i] else .5
        out = []
        for lo, hi, kind in spans:
            assert 0 < lo < hi <= len(ids)
            out.append([sum(ids[lo:hi]) / (hi - lo)] + [float(ids[0])] * (WIDTH - 1) if kind else sum(map(nats, range(lo, hi))))
        return out


class Pipe:
    """In place of Engine: the prefix below reuse is not computed again until R."""

    def __init__(self, reuse):
        self.reuse, self.spans, self.computed, self.commands = reuse, [], None, []

    def _round_trip(self, command, timeout):
        self.commands.append(command)
        name, *fields = command.decode().split()
        if name == 'R':
            self.reuse = 0
            return 'OK\n'
        if name == 'A':
            return 'HINDSIGHT 2 | 7 60 1 0 0 | 90 40 0 1500000 1000000\n'
        out = [f'SPANS {len(self.spans)}']
        for lo, hi, kind in self.spans:
            at = max(lo, self.reuse)
            out.append(f'{at} {hi - at} 1250' + ' 0.5' * WIDTH * kind if at < hi else '-1 0 0')
        numbers = list(map(int, fields))
        self.spans = list(zip(*(iter(numbers),) * 3))
        return ' | '.join(out) + '\n'

    def _reset_prompt(self):
        pass

    def prefill(self, ids, check):
        return self.reuse


def corpus(sessions=7, turns=14, flips=False, by_position=False):
    """Coordinate 0 marks detours, coordinate 1 is the step."""
    rng = random.Random(4)
    rows = []
    for s in range(sessions):
        offset = [rng.gauss(0, 1) for _ in range(WIDTH)]
        for j in range(turns):
            detour = j >= turns // 2 if by_position else j % 3 == rng.randrange(3)
            first = [a + rng.gauss(0, .2) for a in offset]
            first[0] += j if by_position else 9 * detour
            step = [rng.gauss(0, .1) for _ in range(WIDTH)]
            step[1] += 2 * ((-1) ** s if flips else 1)
            rows.append(dict(session=f's{s}', turn=j, detour=detour, follows=j + 1 if detour else None,
                             written=100, brought=50, first=first, step=step if detour else None))
    return rows


def encoded(rows):
    return [json.dumps(dict(r, **{k: r[k] and base64.b64encode(hs.pack(r[k])).decode() for k in ('first', 'step')}))
            for r in rows]


class HindsightTests(unittest.TestCase):
    def setUp(self):
        for name, value in (('WIDTH', WIDTH), ('DRAWS', 199)):
            change = patch.object(hs, name, value)
            change.start()
            self.addCleanup(change.stop)

    def test_turns(self):
        ids = session()
        all_turns = hs.turns(ids, C)
        self.assertEqual([ids[t.start] for t in all_turns], [34] * 5)
        self.assertEqual([t.calls for t in all_turns], [True] * 4 + [False])
        self.assertEqual([t.answered for t in all_turns], [True] * 4 + [False])
        for t in all_turns[:4]:
            self.assertEqual((t.pre, ids[t.start + t.pre], ids[t.stop - 1], ids[t.end - 1]), (64, 32, 2, 8))
        self.assertEqual((all_turns[4].pre, all_turns[4].end), (74, len(ids)))
        # A request before the results, or an action without a thought behind them, is no episode.
        answer = [34, 50, 35, 50, 2]
        for tail in ([3, 40, 4, 7, 8], [7, 8, 9, 60, 32, 2, 7, 8]):
            self.assertFalse(hs.turns([1, 34, 35, 9, 60, 32, 2, *tail, *answer], C)[0].answered)
        for bad in ([], ids[:-1], [1, 40, 2], [1, *call()[:-2]], [34, 2]):
            with self.subTest(bad=bad[-3:]), self.assertRaises(ValueError):
                hs.turns(bad, C)

    def test_the_second_of_two_equal_checks_is_the_detour(self):
        ids, tape = session(), Tape()
        all_turns = hs.turns(ids, C)
        verdicts, kept = hs.audit(tape, ids, all_turns, 8.)
        self.assertEqual([v[0] for v in verdicts], [False, False, False, True, None])
        self.assertEqual(kept, [0, 1, 2, 4])
        self.assertEqual([v[1] for v in verdicts], [20, 20, 20, 0, None])
        # Once found it stays out, so that the first check alone carries the answer.
        answer = ids[all_turns[4].start:]
        self.assertEqual(tape.prompts[1:3], [ids[:all_turns[3].start] + answer, ids[:all_turns[2].start] + answer])

        measured = hs.measure(tape, ids, all_turns, verdicts, kept)
        self.assertEqual([m[2:] for m in measured], [(0, None), (0, None), (0, None), (32, 4), (0, None)])
        self.assertEqual([m[1] is None for m in measured], [True, True, True, False, True])
        self.assertIsNone(measured[4][0])

    def test_small_losses_add_up(self):
        # Nothing relies on the first result.
        ids = [1, 3, 40, 4, *call(result=[103]), *call(result=[104]), *call(result=[105]), 34, *[50] * 40, 35, 204, 205, 2]
        all_turns = hs.turns(ids, C)
        verdicts, kept = hs.audit(Tape(), ids, all_turns, 8.)
        self.assertEqual(([v[0] for v in verdicts], kept), ([True, False, False, None], [1, 2, 3]))

        class Drift(Tape):  # 5 nats in each later turn, whatever is left out
            def read(self, ids, spans):
                lost = 5 if self.prompts else 0
                return [v + lost for v in super().read(ids, spans)]
        verdicts, _ = hs.audit(Drift(), ids, all_turns, 8.)
        self.assertEqual(verdicts[0], (False, 5, 15))

    def test_reader(self):
        pipe = Pipe(reuse=20)
        reader = hs.Reader(pipe)
        nats, mean = reader.read(list(range(50)), [(20, 30, 0), (30, 40, 1)])
        self.assertEqual((nats, mean, reader.computed), (1.25, [.5] * WIDTH, 30))
        self.assertNotIn(b'R\n', pipe.commands)
        self.assertEqual(reader.read(list(range(50)), [(19, 30, 0)]), [1.25])  # cut by the reuse: once more, cold
        self.assertEqual((pipe.commands.count(b'R\n'), reader.computed), (1, 110))
        self.assertEqual(reader.gates(), {7: (0, 0), 90: (1.5, 1)})
        for spans in ([], [(1, 2, 0)] * (hs.SPANS + 1)):
            with self.assertRaises(ValueError):
                reader.read([1, 2, 3], spans)

    def test_linear_algebra(self):
        rng = random.Random(1)
        points = [[rng.gauss(0, 1) for _ in range(4)] for _ in range(6)]
        matrix = [[hs.dot(a, b) + (i == j) for j, b in enumerate(points)] for i, a in enumerate(points)]
        x = hs.solve(hs.factor(matrix), [1, 2, 3, 4, 5, 6])
        for line, value in zip(matrix, range(1, 7)):
            self.assertAlmostEqual(hs.dot(line, x), value)
        self.assertEqual(hs.auc([1, 2, 2, 0], [0, 1, 0, 1], [[0, 1, 2, 3]]), 1.5 / 4)
        self.assertEqual(hs.signs([[1., 0.]] * 6)[0], 1 / 32)

    def test_learns_both_parts(self):
        rows = corpus()
        report, adapter = hs.fit(rows)
        self.assertTrue(report['passed'], report)
        read, write, bias = adapter
        self.assertAlmostEqual(write[1], 2, delta=.1)
        self.assertLess(max(map(abs, [write[0], *write[2:]])), .1)
        level = [hs.dot(read, r['first']) + bias for r in rows]
        self.assertGreater(min(v for v, r in zip(level, rows) if r['detour']), max(v for v, r in zip(level, rows) if not r['detour']))
        opened = [r['detour'] for v, r in zip(level, rows) if v > 0]
        self.assertLessEqual(opened.count(False), .25 * len(opened))
        self.assertGreaterEqual(opened.count(True), .9 * sum(r['detour'] for r in rows))

    def test_a_held_out_session_only_needs_its_residuals(self):
        rows = corpus()
        gram = [[hs.dot(a['first'], b['first']) for b in rows] for a in rows]
        smooth = hs.smoother(gram, [r['session'] for r in rows])
        for i, a in enumerate(rows):
            self.assertAlmostEqual(sum(smooth[i]), 1)
            self.assertTrue(all(not smooth[i][j] for j, b in enumerate(rows) if a['session'] == b['session']))

    def test_refuses(self):
        for rows, part in ((corpus(flips=True), 'write'), (corpus(by_position=True), 'read'), (corpus(sessions=5), None)):
            report, adapter = hs.fit(rows)
            self.assertFalse(report['passed'])
            self.assertIsNone(adapter)
            if part == 'write':
                self.assertGreater(report['write']['p'], .05)
            elif part:
                self.assertEqual(report['read']['auc_position'], 1)
        rare = [dict(r, written=1 if r['detour'] else 100) for r in corpus()]
        self.assertFalse(hs.fit(rare)[0]['passed'])  # nothing to save

    def test_judge(self):
        def turn(detour, own, direct, gate):
            return dict(detour=detour, own=own, direct=direct, gate=gate, reading=0)
        shadow = {0: turn(False, 9, None, 0), 1: turn(True, 9, 9, .5), 2: turn(True, 9, 9, 0)}
        opened = {0: turn(False, 9, None, 1), 1: turn(True, 11, 8, 1), 2: turn(True, 10, 9, 1)}
        report = hs.judge(shadow, opened)
        self.assertEqual((report['gains'], report['needed_opened'], report['detours_opened'], report['passed']), ([3, 1], 0, 1, True))
        self.assertFalse(hs.judge(shadow, {**opened, 1: turn(True, 8, 9, 1), 2: turn(True, 8, 9, 1)})['passed'])
        self.assertFalse(hs.judge({**shadow, 0: turn(False, 9, None, .1)}, opened)['passed'])
        with self.assertRaises(ValueError):
            hs.judge(shadow, {0: opened[0]})

    def test_replay(self):
        ids = session()
        all_turns = hs.turns(ids, C)
        rows = [dict(turn=j, detour=j == 3, follows=4 if j == 3 else None, first=[0]) for j in range(4)] + [
            dict(turn=4, detour=None, follows=None, first=None)]

        class Replay(Tape):
            def reset(self):
                pass

            def gates(self):
                return {t.start: (0, float(j == 3)) for j, t in enumerate(all_turns)}
        tape = Replay()
        out = hs.replay(tape, ids, all_turns, rows)
        self.assertEqual({k: (v['own'], v['direct'], v['gate']) for k, v in out.items()},
                         {0: (16, None, 0), 1: (16, None, 0), 2: (16, None, 0), 3: (16, 16, 1)})
        at, other = all_turns[3].start, all_turns[4].start
        self.assertEqual(tape.prompts[1], ids[:at] + ids[other:other + 65])

    def test_files(self):
        rows = corpus(sessions=8)
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / 'rows', Path(tmp) / 'out'

            def run(rows, *extra):
                source.write_text('\n'.join(encoded(rows)))
                with patch.object(sys, 'argv', ['hindsight', 'fit', str(source), '--out', str(out), *extra]), \
                        contextlib.redirect_stdout(io.StringIO()):
                    return hs.main()

            self.assertEqual(run(corpus(flips=True)), 1)
            self.assertFalse(out.exists())
            with self.assertRaises(ValueError):
                run(rows, '--without', 'absent')
            self.assertEqual(run(rows, '--without', 's7'), 0)
            data = [struct.unpack(f'<{2 * WIDTH + 1}f', Path(f'{out}{s}').read_bytes()) for s in ('', '.minus', '.shadow', '.open')]
            full, minus, shadow, opened = data
            self.assertEqual(minus, (*full[:WIDTH], *(-a for a in full[WIDTH:-1]), full[-1]))
            self.assertEqual(shadow, (*full[:WIDTH], *[0] * WIDTH, full[-1]))
            self.assertEqual(opened, (*[0] * WIDTH, *full[WIDTH:-1], 1))
            with self.assertRaises(ValueError):  # never overwrites
                run(rows)
            # The withheld session leaves no trace.
            before = out.read_bytes()
            for s in ('', '.minus', '.shadow', '.open'):
                Path(f'{out}{s}').unlink()
            changed = [dict(r, first=[9.] * WIDTH, detour=False, step=None) if r['session'] == 's7' else r for r in rows]
            self.assertEqual(run(changed, '--without', 's7'), 0)
            self.assertEqual(out.read_bytes(), before)

    def test_inputs(self):
        good = dict(session='a', ids=[1, 2])
        self.assertEqual(hs.load_tapes([json.dumps(good), '']), {'a': [1, 2]})
        for lines in ([], [good, good], [dict(good, session=1)], [dict(good, ids=[])], [dict(good, ids=[1, True])],
                      [dict(good, ids=[-1])]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                hs.load_tapes(map(json.dumps, lines))
        for data in (bytes(31), bytes(28) + struct.pack('<f', float('nan'))):
            with self.assertRaises(ValueError):
                hs.unpack(base64.b64encode(data))


if __name__ == '__main__':
    unittest.main()
