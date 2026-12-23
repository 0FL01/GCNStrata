"""The arms of tools/nemo_oracle/second_pass.py on a synthetic engine. CPU only.

The RAM namespaces themselves are checked natively, on the real cache: nemo_ram_cache.cpp."""

import hashlib
import math
from array import array
from unittest.mock import patch

from serve.nemo.chat import EngineError
from serve.nemo.engine import Cancelled, common_prefix
from tests.test_nemo_serve import Fixture, byte_ids
from tools.nemo_oracle import second_pass

THINK, CLOSE, CALL, ARGS, EOS = 34, 35, 9, 32, 2
STOCK = (0, 2)
DOT = byte_ids('.')[0]
CHANCE = {2: .1, 1: .5, 0: .25}  # of [/THINK] where a '.' was drawn, by the row before it
NATS = {2: 1., 1: 1.5, 0: 2.}


class Lab:
    """Every row remembers the passes that computed it, as KV does, and prefill refuses a reused
    row that the present arm would have computed otherwise. RAM on, for stock rows only. The last
    six P ends are checkpoints; under G the one at its position outlives them."""
    ctx, loop, ram_enabled, visual = 4096, None, True, ()

    def __init__(self, shipped=False):
        self.identity = {'profile': 't2', 'decode_plan': 'mi50'}
        self.shipped, self.mirror = shipped, False
        self.ids, self.made, self.points = array('i'), [], []
        self.arm, self.pin, self.least, self.score = STOCK, 0, -1, 0
        self.store = []  # parked (arm, ids, made)
        self.new, self.log, self.computed, self.damage = 0, [], [], b''

    def _reset_prompt(self):
        self.mirror = False

    def rewind(self, common):
        if common < len(self.ids):
            self.points = [p for p in self.points if p <= common]
            common = self.points[-1] if self.points else 0
            self.ids, self.made = self.ids[:common], self.made[:common]

    def prefill(self, ids, check):
        assert not self.mirror or len(self.ids) == self.mirror, 'stale mirror'
        check()
        ids = array('i', ids)
        common = common_prefix(self.ids, ids)
        active = common if common == len(self.ids) else max((p for p in self.points if p <= common), default=0)
        if active != len(self.ids) and self.arm == STOCK:
            self.store.append((self.arm, self.ids, self.made))
        donors = [(x, made) for arm, x, made in self.store if arm == self.arm and x == ids[:len(x)]]
        x, made = max(donors, key=lambda donor: len(donor[0]), default=(array('i'), []))
        if len(x) > active:
            self.ids, self.made, self.points = x, list(made), [len(x)]
        else:
            self.rewind(active)
        self.ram_stats = {'source': 2 if len(x) > active else int(active > 0)}
        self.new = len(self.ids)
        age, (start, passes) = 0, self.arm
        for pos, i in enumerate(ids):
            age = 1 if i == THINK else age + 1 if age and i not in (CLOSE, CALL, EOS) else 0
            made = passes if start and pos >= start and age > 64 else 2
            if pos < self.new:
                assert self.made[pos] == made, 'a row of another arm was reused'
            else:
                self.made.append(made)
        self.ids, self.mirror = ids, len(ids)
        if self.points[-1:] != [len(ids)]:
            if len(self.points) == 6:
                del self.points[int(self.points[0] == self.pin)]
            self.points.append(len(ids))
        self.computed.append(len(ids) - self.new)
        return self.new

    def nats(self, pos):
        """Of the ID at pos. Whatever another arm did to a row stays in the state behind it."""
        return NATS[next((x for x in reversed(self.made[:pos]) if x != 2), 2)]

    def hazard(self):
        opened = closed = saved = closes = 0
        cuts, rows, done = [], 0, []
        for pos in range(max(1, self.new), len(self.ids)):
            i, p = self.ids[pos], CHANCE[self.made[pos - 1]] if self.ids[pos] == DOT else 0
            if opened and i not in (CLOSE, CALL, EOS, THINK):
                rows, closes, closed = rows + 1, closes + p, closed + (1 - closed) * p
                saved += closed
                cuts += [pos, pos] if p else []
            elif opened:
                done.append(f'{opened} {rows} {int(saved + .5)} {round(closes * 1e6)} 0 900000 {rows} '
                            f'{round(closed * 1e6)} ' + ' '.join(map(str, (cuts + [0] * 4)[:4])))
                opened = 0
            if i == THINK:
                opened, closed, saved, closes, cuts, rows = pos, 0, 0, 0, [], 0
        return ' | '.join([f'HAZARD {len(done)} {len(done)} 0 0 0 0 1500', *done])

    def _round_trip(self, line, timeout):
        self.log.append(line.decode().strip())
        name, *values = line.decode().split()
        if self.shipped:
            return 'ERR invalid command or context\n'
        if name in 'DJ':
            parts = line + self.ids.tobytes() + (bytes(self.made) + repr(self.arm).encode() if name == 'D' else b'')
            return hashlib.sha256(parts + self.damage).hexdigest() + '\n'
        if name == 'R':
            self.ids, self.made, self.points, self.store, self.arm = array('i'), [], [], [], STOCK
            return 'OK\n'
        values = list(map(int, values))
        if name == 'G':
            self.rewind(min([len(self.ids)] + [f for f in (self.arm[0], values[0]) if f]))
            if self.arm[0] or values[0]:
                self.pin = values[0]
            self.arm = tuple(values)
            return f'OK {len(self.ids)}\n'
        if name == 'H':
            answer = self.hazard() if self.least >= 0 else 'HAZARD 0 0 0 0 0 0 0'
            self.least, = values
            return answer + '\n'
        assert name == 'W'
        since = max(self.score, self.new)
        rows = [self.nats(pos) for pos in range(since, len(self.ids))] if self.score else []
        self.score, = values
        if not rows:
            return 'SCORE -1 0 0 0 0 0 0\n'
        return f'SCORE {since} {len(rows)} {rows.count(1.)} {round(rows[0] * 1000)} 0 {round(sum(rows) * 1000)} 500\n'


class ArmTests(Fixture):
    # An old long thought, so that an arm that touched the prior state would show.
    prompt = [1, 3, *byte_ids('task'), 4, THINK, *byte_ids('old' * 60), CLOSE, EOS, 3, *byte_ids('go'), 4]
    body = 'x' * 99 + '.' + 'x' * 20 + '.' + 'x' * 30
    reply = [THINK, *byte_ids(body), CLOSE, CALL, *byte_ids('f'), ARGS, *byte_ids('{}'), EOS]
    rows = len(body) + 2

    def setUp(self):
        super().setUp()
        self.engine = Lab()

    def assert_stock(self):
        self.assertEqual((self.engine.arm, self.engine.pin, self.engine.least, self.engine.score), (STOCK, 0, -1, 0))


class CompareTests(ArmTests):
    def compare(self, reply=None, **kw):
        with patch('builtins.print') as output:
            result = second_pass.compare(self.engine, self.tok, self.prompt, reply or self.reply, **kw)
        output.assert_not_called()
        return result

    def test_arms(self):
        seen, size = self.compare(), len(self.prompt)
        self.assertEqual({k: v for k, v in seen.items() if k != 'arms'},
                         dict(status='read', thought=151, complete=True, steered=88, prompt=size, read=size + 4 * self.rows))
        for name, ended, closes, saved, gap in (('t2', .19, .2, 8, 0), ('t1', .75, 1., 34, 44), ('stock', .4375, .5, 19, 88)):
            with self.subTest(arm=name):
                self.assertEqual(seen['arms'][name], dict(
                    ended=ended, closes=closes, loose=0, saved=saved, last=.9, where=[101, 101, 122, 122],
                    nats=153. + gap, gap=gap, head_ms=2.))
        # The prompt is read once. Every arm then reads the thought alone, without the action.
        self.assertEqual(self.engine.computed, [size] + [self.rows] * 4)
        self.assertEqual([x for x in self.engine.log if x.startswith(f'G {size}')], [f'G {size} {n}' for n in (2, 1, 0, 2)])

    def test_it_leaves_stock_behind(self):
        self.compare()
        self.assert_stock()
        self.assertEqual(self.engine.ids, array('i', self.prompt))
        self.assertEqual({arm for arm, _, _ in self.engine.store} - {STOCK}, set())
        self.assertNotIn('R', self.engine.log)
        self.engine.prefill(self.prompt + self.reply, lambda: None)
        self.assertEqual(set(self.engine.made), {2})

    def test_a_stock_branch_of_the_same_thought_is_not_borrowed(self):
        # As after replay(): stock RAM already holds every ID that the arms read.
        whole = self.prompt + self.reply[:self.rows]
        self.engine.prefill(whole, lambda: None)
        self.engine.prefill([1, 1001], lambda: None)
        self.engine.computed.clear()
        self.assertEqual(self.compare()['status'], 'read')
        self.assertEqual(self.engine.computed[1:], [self.rows] * 4)
        # It is still there for stock, and still stock's.
        self.assertEqual(self.engine.prefill(whole, lambda: None), len(whole))
        self.assertEqual((self.engine.ram_stats['source'], set(self.engine.made)), (2, {2}))

    def test_cancel(self):
        for allowed in range(5):
            calls = iter(range(allowed))

            def check():
                if next(calls, None) is None:
                    raise Cancelled()

            with self.subTest(allowed=allowed), self.assertRaises(Cancelled):
                self.compare(check=check)
            self.assert_stock()

    def test_unstable(self):
        hazard, readings = self.engine.hazard, []

        def drifting():
            readings.append(hazard())
            return readings[-1].replace(' 900000 ', ' 900001 ') if len(readings) == 4 else readings[-1]

        with patch.object(self.engine, 'hazard', drifting):
            seen = self.compare()
        self.assertEqual((seen['status'], [x['last'] for x in seen['t2']]), ('unstable', [.9, .900001]))
        self.assertNotIn('arms', seen)
        self.assert_stock()

    def test_not_restored_drops_everything(self):
        hazard = self.engine.hazard

        def damaging():
            self.engine.damage = b'x'
            return hazard()

        with patch.object(self.engine, 'hazard', damaging):
            seen = self.compare()
        self.assertEqual(seen['status'], 'not restored')
        self.assertNotIn('arms', seen)
        self.assertEqual((len(self.engine.ids), self.engine.store, self.engine.log[-1]), (0, [], 'R'))
        self.assert_stock()

    def test_interrupted_thought(self):
        seen = self.compare(self.reply[:self.rows - 1])
        self.assertEqual((seen['status'], seen['complete'], seen['thought'], seen['steered']), ('read', False, 151, 88))
        self.assertEqual([seen['arms'][x]['ended'] for x in ('t2', 't1', 'stock')], [.19, .75, .4375])
        for arm in seen['arms'].values():
            self.assertEqual((arm['last'], arm['nats'], arm['gap'], arm['head_ms']), (.9, None, None, 1.5))
        self.assertEqual({x for x in self.engine.log if x.startswith('W')}, {'W 0'})

    def test_two_arms_and_a_thought_without_an_offer(self):
        seen = self.compare([THINK, *byte_ids('x' * 70), EOS], arms=('t2', 't1'))
        self.assertEqual(list(seen['arms']), ['t2', 't1'])
        for arm in seen['arms'].values():
            self.assertEqual((arm['ended'], arm['saved'], arm['where']), (0, 0, []))
        self.assertEqual(seen['arms']['t1']['gap'], .5 * seen['steered'])

    def test_only_the_first_thought(self):
        for second in (THINK, CLOSE, CALL, EOS):
            seen = self.compare([*byte_ids('hm'), THINK, *byte_ids('x' * 80), second, *self.reply])
            self.assertEqual((seen['thought'], seen['steered'], seen['complete']), (80, 17, True))

    def test_refusals_ask_nothing(self):
        size, other = len(self.prompt), 'not the serving configuration'
        for change, kw, reason in (
                ({'ram_enabled': False}, {}, other), ({'loop': 'broad'}, {}, other),
                ({'identity': {'profile': 't1', 'decode_plan': 'mi50'}}, {}, other), ({'identity': {'profile': 't2'}}, {}, other),
                ({'visual': (1,)}, {}, 'images'), ({'ctx': size + self.rows}, {}, 'context'),
                ({'visual': ()}, {'max_read': size + 4 * self.rows - 1}, 'budget'),
                ({'visual': ()}, {'reply': [THINK, *byte_ids('x' * 63), CLOSE]}, 'too short to be steered'),
                ({'visual': ()}, {'reply': [THINK, *byte_ids('x' * 63)]}, 'too short to be steered'),
                ({'visual': ()}, {'reply': byte_ids('done')}, 'no thought')):
            with self.subTest(reason=reason, change=change), patch.multiple(self.engine, **change):
                seen = self.compare(**kw)
                self.assertEqual((seen['status'], seen['reason']), ('skipped', reason))
        self.assertEqual((self.engine.log, self.engine.computed), ([], []))
        for arms in ((), ('t1',), ('t2', 't2'), ('t2', 'other')):
            with self.assertRaises(ValueError):
                self.compare(arms=arms)

    def test_shipped_engine_is_refused_before_reading(self):
        self.engine = Lab(shipped=True)
        self.assertEqual(self.compare()['reason'], 'no lab commands')
        self.assertEqual((len(self.engine.log), self.engine.computed), (1, []))

    def test_another_thought_is_an_error(self):
        hazard = self.engine.hazard
        with patch.object(self.engine, 'hazard', lambda: hazard().replace(f'| {len(self.prompt)} ', '| 7 ')):
            with self.assertRaises(EngineError):
                self.compare()
        self.assert_stock()

    def test_base_reads_the_prompt_unsteered_too(self):
        seen, size = self.compare(arms=('t2', 'base')), len(self.prompt)
        self.assertEqual((seen['status'], seen['read']), ('read', 2 * size + 3 * self.rows))
        self.assertEqual((seen['arms']['base']['ended'], seen['arms']['base']['gap']), (.4375, 153))
        self.assertEqual(self.engine.computed, [size, self.rows, self.rows, size, self.rows])
        self.assertEqual(len(self.engine.ids), 0)  # nothing unsteered is left
        self.assert_stock()


def chance(nats):
    return float(f'{math.exp(-nats):.3g}')


class ActionTests(ArmTests):
    thought = 'x' * 80 + ' zap ' + 'x' * 20
    call = [CALL, *byte_ids('f'), ARGS, *byte_ids('{"c":"zap <<"}'), EOS]
    reply = [THINK, *byte_ids(thought), CLOSE, *call]

    def action(self, reply=None, word=b'zap', **kw):
        with patch('builtins.print') as output:
            result = second_pass.action(self.engine, self.tok, self.prompt, reply or self.reply, word, **kw)
        output.assert_not_called()
        self.assertNotIn('zap', repr(result))
        return result

    def reading(self, each):
        """What the synthetic engine says at one cut if every ID costs this much."""
        return dict(word=chance(3 * each), first=each == 1, close=chance(each), opening=9. * each)

    def test_where_the_word_was_chosen(self):
        seen, size = self.action(), len(self.prompt)
        self.assertEqual({k: v for k, v in seen.items() if k != 'arms'}, dict(
            status='read', thought=105, steered=42, prompt=size, read=size + 4 * (106 + 3 * 13), place='calls',
            before=10, ids=3, said_at=83, steered_before=18, mentions=1, prior=dict(thoughts=0, calls=0, text=0)))
        for name, each in (('t2', 1.), ('t1', 1.5), ('stock', 2.)):
            with self.subTest(arm=name):
                self.assertEqual(seen['arms'][name], dict(
                    start=self.reading(1.), unsaid=self.reading(each), said=chance(3 * each), end=self.reading(each),
                    head_ms=3.5))
        # The thought is read once per arm; the cuts add only the action up to the word.
        self.assertEqual(self.engine.computed, [size] + [1, 10, 3, 81, 10, 3, 3, 21, 10, 3] * 4)
        self.assertEqual((self.engine.ids, self.engine.store), (array('i', self.prompt), []))
        self.assert_stock()

    def test_base(self):
        seen = self.action(arms=('t2', 't1', 'stock', 'base'))
        self.assertEqual(seen['status'], 'read')
        self.assertEqual(seen['arms']['base'], dict(start=self.reading(2.), unsaid=self.reading(2.), said=chance(6.),
                                                    end=self.reading(2.), head_ms=3.5))
        self.assertEqual(sum(self.engine.computed), seen['read'])
        self.assertEqual(len(self.engine.ids), 0)
        self.assert_stock()

    def test_never_written_before_the_call(self):
        seen = self.action([THINK, *byte_ids('x' * 80), CLOSE, *self.call])
        self.assertEqual((seen['said_at'], seen['steered_before'], seen['mentions']), (None, None, 0))
        self.assertEqual([sorted(x) for x in seen['arms'].values()], [['end', 'head_ms', 'start']] * 3)
        self.assertEqual(seen['arms']['t1']['end'], self.reading(1.5))

    def test_first_mention_after_the_thought(self):
        seen = self.action([THINK, *byte_ids('x' * 80), CLOSE, *byte_ids('try zap'), *self.call])
        self.assertEqual((seen['place'], seen['before'], seen['ids']), ('text', 5, 3))
        # A thought that a call ends by itself, and a tool in the place of a program.
        seen = self.action([THINK, *byte_ids('x' * 80), CALL, *byte_ids('zap'), ARGS, *byte_ids('{}'), EOS])
        self.assertEqual((seen['place'], seen['before'], seen['arms']['t2']['end']['opening']), ('calls', 1, 0))

    def test_mentions(self):
        ids = [THINK, *byte_ids('a zap'), CLOSE, CALL, *byte_ids('zap'), ARGS, *byte_ids('"\\nzap, zapper my-zap'), EOS,
               3, *byte_ids('/bin/zap'), 4, *byte_ids('za'), 4, *byte_ids('p')]
        found = second_pass.mentions(self.tok, array('i', ids), b'zap')
        self.assertEqual([writer for writer, _, _ in found], ['thoughts', 'calls', 'calls', 'text'])
        self.assertTrue(all(ids[a:b] == byte_ids('zap') for _, a, b in found))
        self.assertEqual(second_pass.mentions(self.tok, [1257, 1000 + ord(' ')], b'ab'), [('text', 0, 1)])

    def test_prior_mentions_by_writer(self):
        self.prompt = [1, 17, *byte_ids('no'), 18, 3, *byte_ids('go'), 4, THINK, *byte_ids('zap or zap'), CLOSE,
                       CALL, *byte_ids('f'), ARGS, *byte_ids('{"c":"zap"}'), EOS, 7, *byte_ids('zap: not found'), 8]
        self.assertEqual(self.action()['prior'], dict(thoughts=2, calls=1, text=1))

    def test_arms_that_differ_before_they_can(self):
        with patch.object(self.engine, 'nats', lambda pos: NATS[self.engine.arm[1]]):
            seen = self.action()
        self.assertEqual(seen['status'], 'unstable')
        self.assertNotIn('arms', seen)
        self.assert_stock()

    def early(self, ahead):
        """The first mention has this many IDs of its thought ahead, [THINK] and a space included."""
        return [THINK, *byte_ids('x' * (ahead - 2) + ' zap ' + 'x' * 80 + ' zap'), CLOSE, *self.call]

    def test_a_mention_before_any_steered_row_is_no_verdict(self):
        # (IDs ahead, steered IDs among them, nats of the first mention). At 64 its own first ID is steered.
        for ahead, steered, said in ((32, 0, lambda each: 3.), (64, 0, lambda each: 1 + 2 * each),
                                     (65, 1, lambda each: 3 * each)):
            with self.subTest(ahead=ahead):
                seen = self.action(self.early(ahead))
                self.assertEqual((seen['status'], seen['said_at'], seen['steered_before'], seen['mentions']),
                                 ('read', ahead + 1, steered, 2))
                for name, each in (('t2', 1.), ('t1', 1.5), ('stock', 2.)):
                    arm = seen['arms'][name]
                    self.assertEqual(arm['unsaid'], self.reading(each if steered else 1.))
                    self.assertEqual((arm['said'], arm['end']), (chance(said(each)), self.reading(each)))

    def test_arms_that_differ_at_an_early_mention(self):
        first = len(self.prompt) + 32
        with patch.object(self.engine, 'nats', lambda pos: NATS[self.engine.arm[1]] if pos >= first else 1.):
            self.assertEqual(self.action(self.early(32))['status'], 'unstable')
        self.assert_stock()

    def test_rare_choices_stay_apart(self):
        with patch.dict(NATS, {2: 4., 1: 5.}):
            arms = self.action(arms=('t2', 't1'))['arms']
        self.assertEqual((arms['t2']['said'], arms['t1']['said']), (6.14e-06, 3.06e-07))

    def test_cancel(self):
        for allowed in range(0, 41, 4):
            calls = iter(range(allowed))

            def check():
                if next(calls, None) is None:
                    raise Cancelled()

            with self.subTest(allowed=allowed), self.assertRaises(Cancelled):
                self.action(check=check)
            self.assert_stock()

    def test_refusals_ask_nothing(self):
        thought = [THINK, *byte_ids('x' * 80), CLOSE]
        for reply, kw, reason in (
                ([*thought, *byte_ids('done'), EOS], {}, 'not in the action'),
                ([THINK, *byte_ids('zap' + 'x' * 80)], {}, 'not in the action'),
                ([*thought, THINK, *byte_ids('y'), CLOSE, *self.call], {}, 'more than one thought'),
                (self.call, {}, 'no thought'), ([THINK, *byte_ids('x' * 63), CLOSE, *self.call], {}, 'too short to be steered'),
                (self.reply, {'max_read': len(self.prompt) + 4 * 145 - 1}, 'budget')):
            with self.subTest(reason=reason):
                seen = self.action(reply, **kw)
                self.assertEqual((seen['status'], seen['reason']), ('skipped', reason))
        for word in ('zap', b'', b' '):
            with self.assertRaises(ValueError):
                self.action(word=word)
        self.assertEqual((self.engine.log, self.engine.computed), ([], []))
